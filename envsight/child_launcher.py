"""EnvSight — bounded Linux child-session launcher.

Prepare a private Unix-domain socket before constructing the final child
command, then launch a fixed helper without a shell and authenticate its
post-exec connection using Linux kernel peer credentials.

The existing launch_child() API remains a non-elevating convenience wrapper.

Security boundaries:

- This module does not authorize privilege transitions or invoke sudo.
- A prepared endpoint is single-use and has a bounded startup deadline.
- The complete helper argv is available before any process is launched.
- Executable paths and fixed arguments are validated.
- No command is constructed from discovery findings.
- No shell, password prompt, or interactive authentication is used.
- The launched child must connect from its exact expected PID.
- A claimed identity message never proves effective root.
- Failed launches terminate the child process group.
- Socket and temporary-directory cleanup is mandatory.
- A prepared endpoint cannot be launched again after an attempt.
- Privileged execution requires a separate, reviewed integration.

The future sudo integration must inspect the exact final command after
endpoint preparation and before launching it. It must independently verify
the effective identity and provenance of the resulting child.

This module provides transport and process lifecycle management only.
"""

from __future__ import annotations

import math
import os
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import time

from dataclasses import dataclass
from enum import Enum

from .privileged_session import (
    PrivilegedSession,
    SessionIdentityError,
)


_SESSION_SOCKET_ARGUMENT = "--envsight-session-socket"
_SESSION_SOCKET_NAME = "peer.sock"

_CHILD_ENVIRONMENT = {
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
    "LANG": "C",
    "LC_ALL": "C",
}


class ChildLaunchError(Exception):
    """The child could not be started or authenticated safely."""


class PreparedSessionState(str, Enum):
    """Lifecycle of one prepared child-session endpoint."""

    PREPARED = "prepared"
    LAUNCHING = "launching"
    TRANSFERRED = "transferred"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class ChildLaunchConfig:
    """An exact, pre-reviewed executable and fixed arguments.

    The final socket argument is appended during preparation.

    This configuration is not an authorization grant. Never populate it
    from untrusted discovery output, environment variables, or arbitrary
    CLI input.
    """

    executable: str
    arguments: tuple[str, ...] = ()
    startup_timeout_seconds: float = 5.0
    session_timeout_seconds: float = 5.0
    max_messages: int = 128

    def __post_init__(self) -> None:
        if (
            not isinstance(self.executable, str)
            or not self.executable.startswith("/")
            or "\x00" in self.executable
            or os.path.normpath(self.executable) != self.executable
        ):
            raise ValueError(
                "A fixed absolute executable path is required."
            )

        if (
            type(self.arguments) is not tuple
            or any(
                not isinstance(argument, str)
                or "\x00" in argument
                for argument in self.arguments
            )
        ):
            raise ValueError(
                "Fixed arguments must be a tuple of safe strings."
            )

        for value, name in (
            (
                self.startup_timeout_seconds,
                "startup timeout",
            ),
            (
                self.session_timeout_seconds,
                "session timeout",
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 < value <= 30
            ):
                raise ValueError(
                    f"Invalid {name}."
                )

        if (
            type(self.max_messages) is not int
            or not 1 <= self.max_messages <= 128
        ):
            raise ValueError(
                "Invalid message budget."
            )


class LaunchedChild:
    """Own a verified peer session and its child process group.

    Ownership of the private session directory transfers from the
    prepared endpoint only after successful peer authentication.

    Closing this object terminates the isolated process group,
    closes the authenticated socket, and removes the endpoint.
    """

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        session: PrivilegedSession,
        directory: str,
    ) -> None:
        self._process = process
        self.session = session
        self._directory = directory
        self._closed = False

    @property
    def pid(self) -> int:
        """Return the launched process identifier."""

        return self._process.pid

    @property
    def closed(self) -> bool:
        """Whether the launched child has been closed."""

        return self._closed

    def close(self) -> None:
        """Release all owned resources, safely and idempotently."""

        if self._closed:
            return

        self._closed = True

        try:
            self.session.close()
        finally:
            try:
                _stop_process_group(self._process)
            finally:
                shutil.rmtree(
                    self._directory,
                    ignore_errors=True,
                )

    def __enter__(self) -> "LaunchedChild":
        if self._closed:
            raise ChildLaunchError(
                "Child session is already closed."
            )

        return self

    def __exit__(
        self,
        exc_type: object,
        exc: object,
        tb: object,
    ) -> None:
        self.close()


def _stop_process_group(
    process: subprocess.Popen[bytes],
) -> None:
    """Terminate the isolated process group and reap its leader.

    The process is always started with start_new_session=True.

    Cleanup attempts to terminate the group even if its original
    leader has already exited, so surviving descendants are not
    silently left running.
    """

    try:
        os.killpg(
            process.pid,
            signal.SIGKILL,
        )
    except ProcessLookupError:
        pass
    except OSError:
        if process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass

    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass

        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


class PreparedChildSession:
    """Own a private, single-use child-session endpoint.

    Preparation creates and binds the socket but does not start a
    process.

    The final command is exposed through exact_command, allowing a
    separate authorization component to inspect its complete argv.

    launch() starts only the configured non-elevating helper. It is
    not a general-purpose sudo launcher.

    A launch attempt consumes the prepared endpoint regardless of
    success or failure. A successful launch transfers directory and
    socket-session ownership to LaunchedChild.

    The preparation deadline also limits how long an endpoint can
    remain unused before launch.
    """

    def __init__(
        self,
        config: ChildLaunchConfig,
    ) -> None:
        if not isinstance(config, ChildLaunchConfig):
            raise TypeError(
                "A ChildLaunchConfig is required."
            )

        self._config = config
        self._state = PreparedSessionState.CLOSED
        self._directory: str | None = None
        self._listener: socket.socket | None = None
        self._endpoint: str | None = None
        self._prepared_at: float | None = None

        directory: str | None = None
        listener: socket.socket | None = None

        try:
            directory = tempfile.mkdtemp(
                prefix="envsight-session-"
            )

            os.chmod(directory, 0o700)

            endpoint = os.path.join(
                directory,
                _SESSION_SOCKET_NAME,
            )

            # Linux AF_UNIX pathname addresses have a small fixed
            # maximum size. Reject an unusable endpoint early.
            if len(os.fsencode(endpoint)) > 107:
                raise ChildLaunchError(
                    "Session socket path exceeds the supported limit."
                )

            listener = socket.socket(
                socket.AF_UNIX,
                socket.SOCK_STREAM,
            )

            listener.bind(endpoint)

            os.chmod(
                endpoint,
                stat.S_IRUSR | stat.S_IWUSR,
            )

            listener.listen(1)

            self._directory = directory
            self._listener = listener
            self._endpoint = endpoint
            self._prepared_at = time.monotonic()
            self._state = PreparedSessionState.PREPARED

        except (OSError, ValueError, ChildLaunchError) as exc:
            if listener is not None:
                listener.close()

            if directory is not None:
                shutil.rmtree(
                    directory,
                    ignore_errors=True,
                )

            raise ChildLaunchError(
                "Could not prepare a private child-session endpoint."
            ) from exc

    @property
    def state(self) -> PreparedSessionState:
        """Return the current preparation lifecycle state."""

        return self._state

    @property
    def endpoint(self) -> str:
        """Return the prepared socket path while it is available."""

        if (
            self._state != PreparedSessionState.PREPARED
            or self._endpoint is None
        ):
            raise ChildLaunchError(
                "Prepared session endpoint is unavailable."
            )

        return self._endpoint

    @property
    def exact_command(self) -> tuple[str, ...]:
        """Return the final helper argv without executing it.

        This is the exact command a future authorization integration
        must bind to its policy decision.

        No sudo arguments are included in this command vector.
        """

        return (
            self._config.executable,
            *self._config.arguments,
            _SESSION_SOCKET_ARGUMENT,
            self.endpoint,
        )

    @property
    def closed(self) -> bool:
        """Whether the prepared endpoint has been consumed or closed."""

        return self._state in (
            PreparedSessionState.TRANSFERRED,
            PreparedSessionState.CLOSED,
        )

    def launch(self) -> LaunchedChild:
        """Launch the configured helper and authenticate its socket peer.

        The expected peer PID is the exact PID returned by Popen.

        This method never adds sudo or changes process credentials.
        """

        if self._state != PreparedSessionState.PREPARED:
            raise ChildLaunchError(
                "Prepared endpoint is not available for launch."
            )

        if (
            self._directory is None
            or self._listener is None
            or self._prepared_at is None
        ):
            self.close()
            raise ChildLaunchError(
                "Prepared endpoint is incomplete."
            )

        # An unused endpoint must not remain valid indefinitely.
        deadline = (
            self._prepared_at
            + self._config.startup_timeout_seconds
        )

        if time.monotonic() >= deadline:
            self.close()
            raise ChildLaunchError(
                "Prepared endpoint expired before launch."
            )

        # The final argv is computed before changing lifecycle state.
        command = self.exact_command

        self._state = PreparedSessionState.LAUNCHING

        process: subprocess.Popen[bytes] | None = None
        connection: socket.socket | None = None
        session: PrivilegedSession | None = None
        transferred = False

        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                shell=False,
                close_fds=True,
                start_new_session=True,
                cwd="/",
                env=dict(_CHILD_ENVIRONMENT),
            )

            while True:
                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    raise ChildLaunchError(
                        "Child connection deadline exceeded."
                    )

                if process.poll() is not None:
                    raise ChildLaunchError(
                        "Child exited before authentication."
                    )

                self._listener.settimeout(
                    min(remaining, 0.1)
                )

                try:
                    connection, _ = self._listener.accept()
                    break
                except socket.timeout:
                    continue

            session = PrivilegedSession(
                connection,
                expected_peer_pid=process.pid,
                timeout_seconds=(
                    self._config.session_timeout_seconds
                ),
                max_messages=self._config.max_messages,
            )

            session.verify_peer()

            # The authenticated session now owns this connection.
            connection = None

            launched = LaunchedChild(
                process,
                session,
                self._directory,
            )

            transferred = True

            return launched

        except (
            OSError,
            ValueError,
            SessionIdentityError,
            ChildLaunchError,
        ) as exc:
            raise ChildLaunchError(
                "Could not establish an authenticated child session."
            ) from exc

        finally:
            if self._listener is not None:
                self._listener.close()
                self._listener = None

            if connection is not None:
                connection.close()

            if not transferred:
                if session is not None:
                    session.close()

                if process is not None:
                    _stop_process_group(process)

                if self._directory is not None:
                    shutil.rmtree(
                        self._directory,
                        ignore_errors=True,
                    )

                self._state = PreparedSessionState.CLOSED

            else:
                self._state = PreparedSessionState.TRANSFERRED

            self._directory = None
            self._endpoint = None

    def close(self) -> None:
        """Discard an unused endpoint without launching a process."""

        if self._state == PreparedSessionState.LAUNCHING:
            raise ChildLaunchError(
                "Cannot close an endpoint during launch."
            )

        if self._state in (
            PreparedSessionState.TRANSFERRED,
            PreparedSessionState.CLOSED,
        ):
            return

        self._state = PreparedSessionState.CLOSED

        if self._listener is not None:
            try:
                self._listener.close()
            finally:
                self._listener = None

        if self._directory is not None:
            shutil.rmtree(
                self._directory,
                ignore_errors=True,
            )

        self._directory = None
        self._endpoint = None

    def __enter__(self) -> "PreparedChildSession":
        if self._state != PreparedSessionState.PREPARED:
            raise ChildLaunchError(
                "Prepared endpoint is not available."
            )

        return self

    def __exit__(
        self,
        exc_type: object,
        exc: object,
        tb: object,
    ) -> None:
        self.close()


def prepare_child_session(
    config: ChildLaunchConfig,
) -> PreparedChildSession:
    """Prepare a private endpoint without launching the helper.

    The caller must close the preparation if it does not launch.

    This function does not check sudo policy, grant authorization,
    or perform any privilege transition.
    """

    return PreparedChildSession(config)


def launch_child(
    config: ChildLaunchConfig,
) -> LaunchedChild:
    """Launch a fixed non-elevating helper using a prepared endpoint.

    This compatibility wrapper preserves the existing public API.

    The helper must accept --envsight-session-socket PATH as its final
    two arguments and connect after exec.

    The returned peer identity does not attest effective UID.
    """

    with prepare_child_session(config) as prepared:
        return prepared.launch()
