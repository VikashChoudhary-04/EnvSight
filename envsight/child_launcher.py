"""EnvSight — bounded, non-elevating Linux child-session launcher.

Launch a fixed, explicitly configured helper without a shell and authenticate
its *post-exec* connection over a fresh Unix-domain socket. This module does
not authorize privilege transitions, grant privileges, or attest effective UID.
A future integration must supply a reviewed helper and separately establish
its effective identity and collection provenance before trusting privileged data.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass

from .privileged_session import PrivilegedSession, SessionIdentityError


class ChildLaunchError(Exception):
    """The child could not be started or authenticated safely."""


@dataclass(frozen=True, slots=True)
class ChildLaunchConfig:
    """An exact, pre-reviewed executable and fixed arguments.

    This object is not an authorization grant. Never populate it from
    untrusted discovery output, environment variables, or arbitrary CLI input.
    """

    executable: str
    arguments: tuple[str, ...] = ()
    startup_timeout_seconds: float = 5.0
    session_timeout_seconds: float = 5.0
    max_messages: int = 128

    def __post_init__(self) -> None:
        if not isinstance(self.executable, str) or not self.executable.startswith("/"):
            raise ValueError("A fixed absolute executable path is required.")
        if "\x00" in self.executable or not os.path.normpath(self.executable) == self.executable:
            raise ValueError("Executable path is invalid or noncanonical.")
        if not isinstance(self.arguments, tuple) or any(
            not isinstance(arg, str) or "\x00" in arg for arg in self.arguments
        ):
            raise ValueError("Fixed arguments must be a tuple of safe strings.")
        if not isinstance(self.startup_timeout_seconds, (int, float)) or isinstance(self.startup_timeout_seconds, bool) or not 0 < self.startup_timeout_seconds <= 30:
            raise ValueError("Invalid startup deadline.")
        if not isinstance(self.session_timeout_seconds, (int, float)) or isinstance(self.session_timeout_seconds, bool) or not 0 < self.session_timeout_seconds <= 30:
            raise ValueError("Invalid session deadline.")
        if not isinstance(self.max_messages, int) or isinstance(self.max_messages, bool) or not 1 <= self.max_messages <= 128:
            raise ValueError("Invalid message budget.")


class LaunchedChild:
    """Own a verified peer session and the associated child process group."""

    def __init__(self, process: subprocess.Popen[bytes], session: PrivilegedSession, directory: str) -> None:
        self._process = process
        self.session = session
        self._directory = directory
        self._closed = False

    @property
    def pid(self) -> int:
        return self._process.pid

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.session.close()
        _stop_process_group(self._process)
        shutil.rmtree(self._directory, ignore_errors=True)

    def __enter__(self) -> "LaunchedChild":
        if self._closed:
            raise ChildLaunchError("Child session is already closed.")
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def _stop_process_group(process: subprocess.Popen[bytes]) -> None:
    """Kill the isolated group even when its original leader has exited."""
    try:
        os.killpg(process.pid, signal.SIGKILL)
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


def launch_child(config: ChildLaunchConfig) -> LaunchedChild:
    """Start a fixed helper and verify that the *launched PID* connects.

    The helper must accept ``--envsight-session-socket PATH`` as its final two
    arguments and connect to that socket *after exec*. No protocol messages
    are exchanged by this function. The parent never sends secrets or reads
    helper stdout/stderr. The helper must be reviewed separately.

    This is a non-elevating transport primitive, not a privilege-transition
    API. Its return value does not establish the child's effective UID.
    """
    if not isinstance(config, ChildLaunchConfig):
        raise TypeError("A ChildLaunchConfig is required.")
    directory = tempfile.mkdtemp(prefix="envsight-session-")
    listener: socket.socket | None = None
    connection: socket.socket | None = None
    process: subprocess.Popen[bytes] | None = None
    transferred = False
    try:
        os.chmod(directory, 0o700)
        endpoint = os.path.join(directory, "peer.sock")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(endpoint)
        os.chmod(endpoint, stat.S_IRUSR | stat.S_IWUSR)
        listener.listen(1)
        deadline = time.monotonic() + config.startup_timeout_seconds
        environment = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C", "LC_ALL": "C"}
        process = subprocess.Popen(
            [config.executable, *config.arguments, "--envsight-session-socket", endpoint],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            shell=False,
            close_fds=True,
            start_new_session=True,
            cwd="/",
            env=environment,
        )
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ChildLaunchError("Child connection deadline exceeded.")
            if process.poll() is not None:
                raise ChildLaunchError("Child exited before authentication.")
            listener.settimeout(min(remaining, 0.1))
            try:
                connection, _ = listener.accept()
                break
            except socket.timeout:
                continue
        session = PrivilegedSession(
            connection,
            expected_peer_pid=process.pid,
            timeout_seconds=config.session_timeout_seconds,
            max_messages=config.max_messages,
        )
        session.verify_peer()
        connection = None  # ownership transferred to session
        launched = LaunchedChild(process, session, directory)
        transferred = True
        return launched
    except (OSError, ValueError, SessionIdentityError, ChildLaunchError) as exc:
        raise ChildLaunchError("Could not establish an authenticated child session.") from exc
    finally:
        if listener is not None:
            listener.close()
        # Successful return transfers ownership of the process and directory.
        if connection is not None:
            connection.close()
        if not transferred:
            if process is not None:
                _stop_process_group(process)
            shutil.rmtree(directory, ignore_errors=True)
