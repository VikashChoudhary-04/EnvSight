
"""EnvSight — regression tests for external child-session handoff.

Exercise the single-use external process handoff without invoking sudo,
changing credentials, or performing privileged collection.

The tests use a fixed Python child that connects to the prepared
Unix-domain socket. Its process identity is verified using Linux
SO_PEERCRED.

Coverage includes:

- Exact prepared command preservation.
- Successful authenticated ownership transfer.
- Independent peer PID verification.
- Rejection of incorrect peer PIDs.
- Rejection of verifier failures.
- Rejection of invalid process factory results.
- Startup expiration and connection deadlines.
- Single-use lifecycle enforcement.
- Session and temporary-directory cleanup.
- Preservation of the non-elevating launcher API.

These tests do not establish the security of a future sudo executor.
That executor must separately verify authorization, effective UID,
helper provenance, and the exact executed command.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time

from pathlib import Path
from unittest.mock import patch

import pytest

from envsight.child_launcher import (
    ChildLaunchConfig,
    ChildLaunchError,
    PreparedSessionState,
    launch_child,
    prepare_child_session,
)
from envsight.privileged_session import (
    SessionIdentityError,
    SessionState,
    inspect_linux_peer,
)


pytestmark = pytest.mark.skipif(
    sys.platform != "linux"
    or not hasattr(socket, "SO_PEERCRED"),
    reason="Linux Unix-domain peer credentials are required.",
)


# The child connects to the exact socket supplied by the launcher.
# It does not interpret commands received over the connection.
#
# The process remains alive until its parent closes the session
# and terminates the isolated process group.
_CONNECTING_CHILD = """
import socket
import sys
import time

endpoint = sys.argv[-1]

with socket.socket(
    socket.AF_UNIX,
    socket.SOCK_STREAM,
) as connection:
    connection.connect(endpoint)
    time.sleep(10)
"""


# This child deliberately never connects.
# It is used to exercise bounded startup failure and cleanup.
_NONCONNECTING_CHILD = """
import time
time.sleep(10)
"""


def _python_executable() -> str:
    """Return a canonical absolute interpreter path."""

    return str(Path(sys.executable).resolve())


def _config(
    *,
    connecting: bool = True,
    startup_timeout_seconds: float = 3.0,
) -> ChildLaunchConfig:
    """Create a fixed, non-privileged test helper configuration."""

    script = (
        _CONNECTING_CHILD
        if connecting
        else _NONCONNECTING_CHILD
    )

    return ChildLaunchConfig(
        executable=_python_executable(),
        arguments=("-c", script),
        startup_timeout_seconds=startup_timeout_seconds,
        session_timeout_seconds=1.0,
        max_messages=8,
    )


def _start_process(
    command: tuple[str, ...],
) -> subprocess.Popen[bytes]:
    """Start the exact supplied command without a shell or sudo."""

    return subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
        close_fds=True,
        start_new_session=True,
        cwd="/",
        env={
            "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C",
            "LC_ALL": "C",
        },
    )


def _verify_direct_peer(
    connection: socket.socket,
    process: subprocess.Popen[bytes],
) -> int:
    """Authenticate the exact child PID using kernel credentials."""

    peer = inspect_linux_peer(connection)

    if peer.pid != process.pid:
        raise SessionIdentityError(
            "The connecting process is not the launched child."
        )

    return peer.pid


def test_successful_external_handoff() -> None:
    """A verified connection transfers ownership exactly once."""

    with prepare_child_session(_config()) as prepared:
        original_command = prepared.exact_command
        endpoint = prepared.endpoint
        directory = os.path.dirname(endpoint)

        assert prepared.state == PreparedSessionState.PREPARED
        assert os.path.exists(endpoint)

        observed_commands: list[tuple[str, ...]] = []

        def factory(
            command: tuple[str, ...],
        ) -> subprocess.Popen[bytes]:
            observed_commands.append(command)
            return _start_process(command)

        launched = prepared.launch_with_verified_process(
            factory,
            _verify_direct_peer,
        )

        try:
            assert observed_commands == [original_command]
            assert launched.pid == launched.peer_pid
            assert launched.pid > 1
            assert launched.session.peer_identity is not None
            assert launched.session.state == SessionState.PEER_VERIFIED

            assert prepared.state == PreparedSessionState.TRANSFERRED
            assert prepared.closed

            # The directory remains owned by the launched session.
            assert os.path.isdir(directory)

        finally:
            launched.close()

        assert launched.closed
        assert launched.session.state == SessionState.CLOSED
        assert not os.path.exists(directory)


def test_external_handoff_preserves_exact_arguments() -> None:
    """The process factory receives the finalized socket argument."""

    with prepare_child_session(_config()) as prepared:
        expected = prepared.exact_command

        assert expected[0] == _python_executable()
        assert expected[-2] == "--envsight-session-socket"
        assert expected[-1] == prepared.endpoint

        received: list[tuple[str, ...]] = []

        def factory(
            command: tuple[str, ...],
        ) -> subprocess.Popen[bytes]:
            received.append(command)
            return _start_process(command)

        with prepared.launch_with_verified_process(
            factory,
            _verify_direct_peer,
        ) as launched:
            assert received == [expected]
            assert launched.peer_pid == launched.pid


def test_incorrect_verified_pid_is_rejected() -> None:
    """A verifier cannot substitute another PID for the socket peer."""

    with prepare_child_session(_config()) as prepared:
        directory = os.path.dirname(prepared.endpoint)

        def incorrect_verifier(
            connection: socket.socket,
            process: subprocess.Popen[bytes],
        ) -> int:
            return inspect_linux_peer(connection).pid + 1

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                _start_process,
                incorrect_verifier,
            )

        assert prepared.state == PreparedSessionState.CLOSED
        assert prepared.closed
        assert not os.path.exists(directory)


def test_verifier_identity_failure_closes_endpoint() -> None:
    """A rejected kernel identity cannot transfer session ownership."""

    with prepare_child_session(_config()) as prepared:
        directory = os.path.dirname(prepared.endpoint)

        def reject_peer(
            connection: socket.socket,
            process: subprocess.Popen[bytes],
        ) -> int:
            raise SessionIdentityError(
                "Mocked provenance verification failure."
            )

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                _start_process,
                reject_peer,
            )

        assert prepared.state == PreparedSessionState.CLOSED
        assert not os.path.exists(directory)


def test_invalid_verifier_return_type_is_rejected() -> None:
    """Boolean PID values must not be accepted as integer identities."""

    with prepare_child_session(_config()) as prepared:
        directory = os.path.dirname(prepared.endpoint)

        def invalid_verifier(
            connection: socket.socket,
            process: subprocess.Popen[bytes],
        ) -> bool:
            return True

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                _start_process,
                invalid_verifier,
            )

        assert prepared.closed
        assert not os.path.exists(directory)


def test_process_factory_failure_cleans_endpoint() -> None:
    """A failed process launch must not leave a reusable socket."""

    with prepare_child_session(_config()) as prepared:
        directory = os.path.dirname(prepared.endpoint)

        def failing_factory(
            command: tuple[str, ...],
        ) -> subprocess.Popen[bytes]:
            raise OSError(
                "Mocked process creation failure."
            )

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                failing_factory,
                _verify_direct_peer,
            )

        assert prepared.state == PreparedSessionState.CLOSED
        assert not os.path.exists(directory)


def test_invalid_process_factory_result_is_rejected() -> None:
    """The process factory must return a real subprocess handle."""

    with prepare_child_session(_config()) as prepared:
        directory = os.path.dirname(prepared.endpoint)

        def invalid_factory(
            command: tuple[str, ...],
        ) -> None:
            return None

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                invalid_factory,
                _verify_direct_peer,
            )

        assert prepared.closed
        assert not os.path.exists(directory)


def test_expired_preparation_cannot_launch() -> None:
    """An expired endpoint cannot be used to start a child."""

    config = _config(
        startup_timeout_seconds=0.05,
    )

    with prepare_child_session(config) as prepared:
        directory = os.path.dirname(prepared.endpoint)

        time.sleep(0.08)

        with patch(
            "envsight.child_launcher.subprocess.Popen",
            side_effect=AssertionError(
                "Expired preparation must not launch a process."
            ),
        ):
            with pytest.raises(
                ChildLaunchError,
                match="expired",
            ):
                prepared.launch_with_verified_process(
                    _start_process,
                    _verify_direct_peer,
                )

        assert prepared.closed
        assert not os.path.exists(directory)


def test_nonconnecting_child_times_out() -> None:
    """A child that never connects cannot keep the endpoint alive."""

    config = _config(
        connecting=False,
        startup_timeout_seconds=0.3,
    )

    with prepare_child_session(config) as prepared:
        directory = os.path.dirname(prepared.endpoint)

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                _start_process,
                _verify_direct_peer,
            )

        assert prepared.state == PreparedSessionState.CLOSED
        assert not os.path.exists(directory)


def test_successful_handoff_cannot_be_reused() -> None:
    """A transferred endpoint cannot launch a second process."""

    with prepare_child_session(_config()) as prepared:
        with prepared.launch_with_verified_process(
            _start_process,
            _verify_direct_peer,
        ):
            with pytest.raises(ChildLaunchError):
                prepared.launch_with_verified_process(
                    _start_process,
                    _verify_direct_peer,
                )


def test_failed_handoff_cannot_be_reused() -> None:
    """A failed attempt permanently consumes the prepared endpoint."""

    with prepare_child_session(_config()) as prepared:

        def failing_factory(
            command: tuple[str, ...],
        ) -> subprocess.Popen[bytes]:
            raise OSError("Mocked launch failure.")

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                failing_factory,
                _verify_direct_peer,
            )

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                _start_process,
                _verify_direct_peer,
            )


def test_noncallable_factory_is_rejected() -> None:
    """A process factory must be callable."""

    with prepare_child_session(_config()) as prepared:
        with pytest.raises(TypeError):
            prepared.launch_with_verified_process(
                None,  # type: ignore[arg-type]
                _verify_direct_peer,
            )


def test_noncallable_verifier_is_rejected() -> None:
    """A peer PID verifier must be callable."""

    with prepare_child_session(_config()) as prepared:
        with pytest.raises(TypeError):
            prepared.launch_with_verified_process(
                _start_process,
                None,  # type: ignore[arg-type]
            )


def test_original_non_elevating_launcher_remains_available() -> None:
    """The existing launch_child API must continue to work."""

    config = _config()

    with launch_child(config) as launched:
        assert launched.pid > 1
        assert launched.peer_pid == launched.pid
        assert launched.session.state == SessionState.PEER_VERIFIED

    assert launched.closed
    assert launched.session.state == SessionState.CLOSED


def test_closing_unused_preparation_removes_endpoint() -> None:
    """Explicit close must discard an unused socket and directory."""

    prepared = prepare_child_session(_config())

    endpoint = prepared.endpoint
    directory = os.path.dirname(endpoint)

    assert os.path.exists(endpoint)

    prepared.close()
    prepared.close()

    assert prepared.closed
    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(directory)

    with pytest.raises(ChildLaunchError):
        prepared.launch_with_verified_process(
            _start_process,
            _verify_direct_peer,
        )


def test_handoff_does_not_invoke_sudo() -> None:
    """The handoff uses only the supplied non-privileged test factory."""

    with prepare_child_session(_config()) as prepared:
        command = prepared.exact_command

        assert command[0] == _python_executable()
        assert command[0] != "/usr/bin/sudo"
        assert "-u" not in command

        with prepared.launch_with_verified_process(
            _start_process,
            _verify_direct_peer,
        ) as launched:
            assert launched.peer_pid == launched.pid
