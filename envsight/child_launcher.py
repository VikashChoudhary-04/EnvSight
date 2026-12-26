"""EnvSight — bounded Linux child-session launcher.

Prepare a private Unix-domain socket before constructing the final
child command, then launch a fixed helper without a shell and
authenticate its post-exec connection using Linux kernel credentials.

The existing launch_child() API remains non-elevating.

A controlled external handoff permits a separately authorized
launcher to start a process and authenticate the resulting helper
through a caller-supplied identity verifier.

Security boundaries:

- This module never authorizes privilege transitions or invokes sudo.
- Prepared endpoints are single-use and have bounded startup deadlines.
- The complete helper argv is available before launching any process.
- Executable paths and fixed arguments are validated.
- No commands are constructed from discovery findings.
- The ordinary launcher requires the exact Popen child PID.
- External handoff requires an explicitly verified helper PID.
- Kernel socket credentials must match the verified PID.
- The external verifier is responsible for effective-UID and
  process-provenance checks before accepting a privileged helper.
- A claimed identity message never proves effective root.
- Group-wide termination requires verified process-group ownership.
- Unverified process groups must never receive group-wide signals.
- Failed launches attempt to terminate and reap their direct child.
- Socket and temporary-directory cleanup is mandatory.
- Ownership transfers only after successful authentication.
- A prepared endpoint cannot be reused after any launch attempt.
- This transport API is not an authorization or execution grant.

Important limitation:

Checking a PID and process-group ID is not a race-free process
identity guarantee. A future privileged launcher must use stronger
process identity and ownership evidence before permitting privileged
execution or relying on process-group cleanup.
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


ProcessFactory = Callable[
    [tuple[str, ...]],
    subprocess.Popen[bytes],
]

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

    This configuration is not an authorization grant.
    """

    executable: str
    arguments: tuple[str, ...] = ()
    startup_timeout_seconds: float = 5.0
    session_timeout_seconds: float = 5.0
    max_messages: int = 128

    def __post_init__(self) -> None:
        """Reject malformed executable, arguments, and resource limits."""

        if (
            type(self.executable) is not str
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
                type(argument) is not str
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


def _is_verified_group_leader(
    process: subprocess.Popen[bytes],
) -> bool:
    """Check whether a live subprocess leads its own process group.

    This is a defensive ownership check, not a race-free process
    identity attestation.

    A process that has already exited cannot establish current
    group ownership through this function.
    """

    if not isinstance(process, subprocess.Popen):
        return False

    if (
        type(process.pid) is not int
        or process.pid <= 1
    ):
        return False

    try:
        if process.poll() is not None:
            return False

        return os.getpgid(process.pid) == process.pid

    except (OSError, ValueError):
        return False


def _stop_process_group(
    process: subprocess.Popen[bytes],
    *,
    group_ownership_verified: bool = False,
) -> None:
    """Terminate and reap a launched process conservatively.

    Group-wide termination is permitted only when the caller
    previously established group leadership and a fresh check
    still confirms the process is its own group leader.

    Otherwise, terminate only the directly owned subprocess.

    This avoids issuing a group-wide signal to an unrelated
    process group when an external factory returns a process
    without the required isolation.

    Limitations:

    - A Popen handle alone does not provide race-free PID identity.
    - A group may contain descendants after its leader exits.
    - Without stronger identity handles, this function cannot
      guarantee termination of every descendant.
    - The privileged execution path must remain disabled until
      these lifecycle guarantees are independently reviewed.
    """

    if not isinstance(process, subprocess.Popen):
        return

    if (
        type(process.pid) is not int
        or process.pid <= 1
    ):
        return

    group_signal_sent = False

    # Never send a group-wide signal based solely on a PID.
    # Both the prior ownership decision and a fresh check
    # must authorize group termination.
    if (
        group_ownership_verified
        and _is_verified_group_leader(process)
    ):
        try:
            os.killpg(
                process.pid,
                signal.SIGKILL,
            )

            group_signal_sent = True

        except ProcessLookupError:
            pass

        except OSError:
            pass

    # If group ownership is not verified, signal only the
    # subprocess represented by the supplied Popen handle.
    if not group_signal_sent:
        try:
            if process.poll() is None:
                process.kill()

        except ProcessLookupError:
            pass

        except OSError:
            pass

    # Reap the process-group leader or directly owned child.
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

    except OSError:
        pass


class LaunchedChild:
    """Own an authenticated session and launched process.

    Ownership of the private session directory transfers only
    after successful peer authentication.

    The process attribute identifies the launched process-group
    leader. For external launches, that process may differ from
    the authenticated helper.

    Closing this object releases the authenticated connection,
    terminates the owned process, and removes session resources.
    """

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        session: PrivilegedSession,
        directory: str,
        *,
        group_ownership_verified: bool = False,
    ) -> None:
        self._process = process
        self.session = session
        self._directory = directory
        self._group_ownership_verified = (
            group_ownership_verified
        )
        self._closed = False

    @property
    def pid(self) -> int:
        """Return the launched process-group leader PID."""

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
        """Release owned resources safely and idempotently."""

        if self._closed:
            return

        self._closed = True

        try:
            self.session.close()

        finally:
            try:
                _stop_process_group(
                    self._process,
                    group_ownership_verified=(
                        self._group_ownership_verified
                    ),
                )

            finally:
                shutil.rmtree(
                    self._directory,
                    ignore_errors=True,
                )

    def __enter__(self) -> "LaunchedChild":
        """Enter the authenticated session context."""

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
        """Close the authenticated session on context exit."""

        self.close()


class PreparedChildSession:
    """Own a private, single-use child-session endpoint.

    Preparation creates and binds a socket without launching
    any process.

    exact_command exposes the complete helper argv before
    execution.

    launch() retains the existing non-elevating behavior.

    launch_with_verified_process() supports an external process
    factory and independently supplied peer PID verifier.

    Both launch paths consume the endpoint on their first
    actual launch attempt, regardless of success or failure.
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
        """Return the preparation lifecycle state."""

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
        """Return the exact final helper argv without executing it."""

        return (
            self._config.executable,
            *self._config.arguments,
            _SESSION_SOCKET_ARGUMENT,
            self.endpoint,
        )

    @property
    def closed(self) -> bool:
        """Whether the prepared endpoint is consumed or closed."""

        return self._state in (
            PreparedSessionState.TRANSFERRED,
            PreparedSessionState.CLOSED,
        )

    def _startup_deadline(self) -> float:
        """Validate endpoint state and remaining startup lifetime."""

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
        """Consume the endpoint through authenticated process handoff.

        The process factory receives the exact prepared helper argv.

        The peer verifier receives the connected socket and the
        launched process. It must independently establish the
        helper PID and any additional required identity evidence.

        The transport cannot prove that an external factory used
        an authorized sudo command. That remains the executor's
        responsibility.
        """

        deadline = self._startup_deadline()
        command = self.exact_command

        self._state = PreparedSessionState.LAUNCHING

        process: subprocess.Popen[bytes] | None = None
        connection: socket.socket | None = None
        session: PrivilegedSession | None = None

        transferred = False
        group_ownership_verified = False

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

            # The process must lead its own isolated group.
            # Reject a factory that returns a process running
            # inside the caller's process group.
            if not _is_verified_group_leader(process):
                raise ChildLaunchError(
                    "Launched process is not a verified "
                    "process-group leader."
                )

            group_ownership_verified = True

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

            # Inspect kernel-reported socket credentials before
            # invoking the external identity verifier.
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
                    "Socket peer identity changed "
                    "during authentication."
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
                group_ownership_verified=(
                    group_ownership_verified
                ),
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
                    _stop_process_group(
                        process,
                        group_ownership_verified=(
                            group_ownership_verified
                        ),
                    )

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

        The direct child's kernel PID must match the Popen PID.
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

        The process factory must use an exact approved command,
        start an isolated process session, and return its actual
        process-group leader.

        The peer verifier must authenticate the actual helper PID,
        effective UID, and provenance when used for privileged
        execution.

        This method does not authorize sudo or attest that its
        callbacks implement those security requirements.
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
        """Enter an unused prepared session."""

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
        """Close an unused endpoint when its context exits."""

        self.close()


def prepare_child_session(
    config: ChildLaunchConfig,
) -> PreparedChildSession:
    """Prepare a private endpoint without launching the helper.

    The caller must close the preparation if it does not launch.

    This function does not check sudo policy or grant permission
    to perform a privilege transition.
    """

    return PreparedChildSession(config)


def launch_child(
    config: ChildLaunchConfig,
) -> LaunchedChild:
    """Launch a fixed, non-elevating helper.

    Preserve the existing public API.

    The helper must accept --envsight-session-socket PATH as
    its final two arguments and connect after exec.

    The returned peer identity does not attest effective UID.
    """

    with prepare_child_session(config) as prepared:
        return prepared.launch()
