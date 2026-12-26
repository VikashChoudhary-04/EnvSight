"""EnvSight — bounded Linux child-session launcher.

Prepare a private Unix-domain socket before constructing the final
child command, then launch a fixed helper without a shell and
authenticate its post-exec connection using Linux kernel credentials.

The existing launch_child() API remains non-elevating.

An additional controlled handoff permits a separately authorized
launcher to start an externally managed process and authenticate the
resulting helper through a caller-supplied identity verifier.

Security boundaries:

- This module never authorizes privilege transitions or invokes sudo.
- Prepared endpoints are single-use and have bounded startup deadlines.
- The complete helper argv is available before launching any process.
- Executable paths and fixed arguments are validated.
- No commands are constructed from discovery findings.
- The ordinary launcher requires the exact Popen child PID.
- External handoff requires an explicit, verified helper PID.
- Kernel socket credentials must match that verified PID.
- The external verifier is responsible for effective-UID and
  process-provenance checks before accepting the helper.
- A claimed identity message never proves effective root.
- Failed launches terminate the owned process group.
- Socket and temporary-directory cleanup is mandatory.
- Ownership transfers only after successful authentication.
- A prepared endpoint cannot be reused after any launch attempt.
- This transport API is not an authorization or execution grant.

The future sudo executor must independently verify the exact
authorized command, root identity, helper provenance, and session
lifecycle before using the external handoff.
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

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from .privileged_session import (
    PrivilegedSession,
    SessionIdentityError,
    inspect_linux_peer,
)


_SESSION_SOCKET_ARGUMENT = "--envsight-session-socket"
_SESSION_SOCKET_NAME = "peer.sock"

_CHILD_ENVIRONMENT = {
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
    "LANG": "C",
    "LC_ALL": "C",
}

# The process factory receives the exact prepared helper command.
# It must return the subprocess whose isolated process group it owns.
ProcessFactory = Callable[
    [tuple[str, ...]],
    subprocess.Popen[bytes],
]

# The verifier receives the connected socket and launched process.
# It must return the independently verified helper PID.
#
# The future privileged executor must verify effective UID zero,
# helper ancestry, and the launch relationship before returning.
PeerPidVerifier = Callable[
    [socket.socket, subprocess.Popen[bytes]],
    int,
]


class ChildLaunchError(Exception):
    """A child could not be started or authenticated safely."""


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

    This configuration is not an authorization grant. Never populate
    it from untrusted discovery output, environment variables, or
    arbitrary CLI input.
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
    """Own an authenticated session and its launched process group.

    Ownership of the private session directory transfers from the
    prepared endpoint only after successful peer authentication.

    The process attribute identifies the process-group leader.
    For an external launch, it may be a sudo process rather than
    the authenticated helper itself.

    Closing this object terminates the owned process group, closes
    the authenticated socket, and removes the endpoint directory.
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
        """Return the process-group leader PID."""

        return self._process.pid

    @property
    def peer_pid(self) -> int:
        """Return the authenticated socket peer PID."""

        peer = self.session.peer_identity

        if peer is None:
            raise ChildLaunchError(
                "No authenticated helper identity is available."
            )

        return peer.pid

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
    """Terminate an isolated process group and reap its leader.

    Every process supplied to this launcher must have been started
    with start_new_session=True, making its PID the process-group ID.

    An external launcher must not return an unrelated process.
    This function cannot independently prove group ownership.

    Cleanup attempts to terminate the group even when the original
    leader has already exited.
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

    Preparation creates and binds a socket without launching a process.

    exact_command exposes the complete helper argv so an external
    authorization component can inspect it before execution.

    launch() retains the original non-elevating behavior.

    launch_with_verified_process() supports an external launcher but
    requires a verifier to establish the exact helper PID.

    Both launch paths consume the prepared endpoint on the first
    attempt, regardless of success or failure.

    The preparation deadline limits how long an unused endpoint
    remains available.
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
        """Return the prepared socket path while available."""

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
        """Return the final helper argv without executing it."""

        return (
            self._config.executable,
            *self._config.arguments,
            _SESSION_SOCKET_ARGUMENT,
            self.endpoint,
        )

    @property
    def closed(self) -> bool:
        """Whether the endpoint has been consumed or closed."""

        return self._state in (
            PreparedSessionState.TRANSFERRED,
            PreparedSessionState.CLOSED,
        )

    def _startup_deadline(self) -> float:
        """Validate the prepared endpoint and its remaining lifetime."""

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

        deadline = (
            self._prepared_at
            + self._config.startup_timeout_seconds
        )

        if time.monotonic() >= deadline:
            self.close()
            raise ChildLaunchError(
                "Prepared endpoint expired before launch."
            )

        return deadline

    def _launch_with_factory(
        self,
        process_factory: ProcessFactory,
        peer_pid_verifier: PeerPidVerifier,
    ) -> LaunchedChild:
        """Consume the endpoint through one authenticated launch.

        The process factory receives the exact prepared helper argv.

        The verifier receives the connected socket and process-group
        leader and must return the independently verified helper PID.

        The verifier must reject inconsistent credentials, identity,
        effective UID, or provenance before returning for a
        privileged launch.

        This transport function cannot establish whether the
        external process factory used the inspected sudo command.
        That responsibility remains with the authorized executor.
        """

        deadline = self._startup_deadline()
        command = self.exact_command

        self._state = PreparedSessionState.LAUNCHING

        process: subprocess.Popen[bytes] | None = None
        connection: socket.socket | None = None
        session: PrivilegedSession | None = None
        transferred = False

        try:
            process = process_factory(command)

            if not isinstance(process, subprocess.Popen):
                raise ChildLaunchError(
                    "Process factory did not return a subprocess."
                )

            if (
                type(process.pid) is not int
                or process.pid <= 1
            ):
                raise ChildLaunchError(
                    "Launched process has an invalid PID."
                )

            # An external launcher must return the isolated
            # process-group leader it created. Reject a process
            # whose group is visibly different before proceeding.
            if os.getpgid(process.pid) != process.pid:
                raise ChildLaunchError(
                    "Launched process is not its process-group leader."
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

                if self._listener is None:
                    raise ChildLaunchError(
                        "Prepared listener is unavailable."
                    )

                self._listener.settimeout(
                    min(remaining, 0.1)
                )

                try:
                    connection, _ = self._listener.accept()
                    break
                except socket.timeout:
                    continue

            # Verify the kernel credentials before allowing the
            # external verifier to inspect process identity.
            peer = inspect_linux_peer(connection)

            expected_pid = peer_pid_verifier(
                connection,
                process,
            )

            if (
                type(expected_pid) is not int
                or expected_pid <= 1
                or expected_pid != peer.pid
            ):
                raise SessionIdentityError(
                    "External helper PID verification failed."
                )

            if time.monotonic() >= deadline:
                raise ChildLaunchError(
                    "Authentication deadline exceeded."
                )

            session = PrivilegedSession(
                connection,
                expected_peer_pid=expected_pid,
                timeout_seconds=(
                    self._config.session_timeout_seconds
                ),
                max_messages=self._config.max_messages,
            )

            verified_peer = session.verify_peer()

            if verified_peer != peer:
                raise SessionIdentityError(
                    "Socket peer identity changed during authentication."
                )

            # The authenticated session now owns the connection.
            connection = None

            if self._directory is None:
                raise ChildLaunchError(
                    "Prepared session directory is unavailable."
                )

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

    def launch(self) -> LaunchedChild:
        """Launch the ordinary non-elevating helper.

        Preserve exact PID authentication for the direct child.
        No sudo invocation or privilege transition occurs.
        """

        def start_process(
            command: tuple[str, ...],
        ) -> subprocess.Popen[bytes]:
            return subprocess.Popen(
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

        def verify_direct_child(
            connection: socket.socket,
            process: subprocess.Popen[bytes],
        ) -> int:
            peer = inspect_linux_peer(connection)

            if peer.pid != process.pid:
                raise SessionIdentityError(
                    "Socket peer PID differs from the direct child."
                )

            return process.pid

        return self._launch_with_factory(
            start_process,
            verify_direct_child,
        )

    def launch_with_verified_process(
        self,
        process_factory: ProcessFactory,
        peer_pid_verifier: PeerPidVerifier,
    ) -> LaunchedChild:
        """Launch through a separately reviewed process integration.

        The process factory must:

        - Use only a previously inspected exact command.
        - Start a new isolated process session.
        - Return the actual process-group leader.
        - Never use a shell or interactive password prompt.

        The peer verifier must:

        - Authenticate Linux socket peer credentials.
        - Verify the actual helper PID independently.
        - Establish required effective-UID and process provenance.
        - Reject ambiguous or mismatched identities.

        This method does not authorize sudo, establish root, or
        attest that the supplied callbacks implement these rules.

        Only a trusted, reviewed executor should call this API.
        """

        if not callable(process_factory):
            raise TypeError(
                "A callable process factory is required."
            )

        if not callable(peer_pid_verifier):
            raise TypeError(
                "A callable peer PID verifier is required."
            )

        return self._launch_with_factory(
            process_factory,
            peer_pid_verifier,
        )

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
    or perform a privilege transition.
    """

    return PreparedChildSession(config)


def launch_child(
    config: ChildLaunchConfig,
) -> LaunchedChild:
    """Launch a fixed non-elevating helper through a prepared endpoint.

    Preserve the existing public API.

    The helper must accept --envsight-session-socket PATH as its
    final two arguments and connect after exec.

    The returned peer identity does not attest effective UID.
    """

    with prepare_child_session(config) as prepared:
        return prepared.launch()
