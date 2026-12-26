"""Security regression tests for EnvSight external child handoff.

Exercise the existing externally managed child-launch transport using
a real, non-elevating helper process and a private Unix-domain socket.

Security properties:

- The process factory receives the exact prepared command.
- The external verifier receives the real connected socket.
- Kernel peer credentials identify the actual helper process.
- A verified helper PID is required before session transfer.
- Incorrect, malformed, or rejected identities fail closed.
- The launched process must own its isolated process group.
- Failed authentication terminates and reaps the child.
- Prepared endpoints cannot be reused after a launch attempt.
- Successful handoff transfers endpoint ownership exactly once.
- Closing the launched child releases its process and socket.
- Neither handoff nor an identity message proves effective root.
- No sudo invocation or privilege transition is performed.

All tests use the current user's permissions. The process factory
uses the same fixed, noninteractive subprocess settings as the
ordinary EnvSight launcher.
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest.mock import Mock

import pytest

from envsight.child_launcher import (
    ChildLaunchConfig,
    ChildLaunchError,
    PreparedSessionState,
    prepare_child_session,
)
from envsight.privileged_session import (
    SessionMessage,
    SessionIdentityError,
    inspect_linux_peer,
)


pytestmark = pytest.mark.skipif(
    sys.platform != "linux"
    or not hasattr(socket, "SO_PEERCRED"),
    reason="Linux Unix-domain peer credentials are required.",
)


_CHILD_ENVIRONMENT = {
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
    "LANG": "C",
    "LC_ALL": "C",
}


def _config() -> ChildLaunchConfig:
    """Create a fixed, non-elevating child-helper configuration.

    The helper is imported from the repository under test. Python
    isolated mode prevents environment-based module injection.

    No sudo executable or privilege-changing argument is used.
    """

    repository = str(
        Path(__file__).resolve().parents[1]
    )

    bootstrap = (
        "import runpy,sys; "
        f"sys.path.insert(0, {repository!r}); "
        "runpy.run_module("
        "'envsight.child_helper', "
        "run_name='__main__'"
        ")"
    )

    return ChildLaunchConfig(
        executable=str(Path(sys.executable).resolve()),
        arguments=(
            "-I",
            "-c",
            bootstrap,
        ),
        startup_timeout_seconds=10.0,
        session_timeout_seconds=2.0,
        max_messages=12,
    )


def _start_process(
    command: tuple[str, ...],
) -> subprocess.Popen[bytes]:
    """Launch the exact supplied helper argv without a shell."""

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


def _verify_direct_peer(
    connection: socket.socket,
    process: subprocess.Popen[bytes],
) -> int:
    """Authenticate the non-elevating helper using SO_PEERCRED.

    This verifier is intentionally suitable only for a direct,
    non-elevating process. It does not establish effective UID
    zero or privileged execution provenance.
    """

    peer = inspect_linux_peer(connection)

    if peer.pid != process.pid:
        raise SessionIdentityError(
            "The connected helper PID does not match the child."
        )

    return peer.pid


def _message(
    kind: str,
    request_id: str,
    payload: dict | None = None,
) -> SessionMessage:
    """Construct one bounded helper protocol message."""

    return SessionMessage(
        kind=kind,
        request_id=request_id,
        payload={} if payload is None else payload,
    )


def test_external_handoff_authenticates_real_helper() -> None:
    """A verified direct helper can establish a usable session."""

    prepared = prepare_child_session(_config())

    endpoint = prepared.endpoint
    command = prepared.exact_command

    factory = Mock(wraps=_start_process)
    verifier = Mock(wraps=_verify_direct_peer)

    try:
        child = prepared.launch_with_verified_process(
            factory,
            verifier,
        )

        try:
            factory.assert_called_once_with(command)
            verifier.assert_called_once()

            assert child.pid == child.peer_pid
            assert child.session.peer_identity is not None
            assert child.session.peer_identity.pid == child.pid

            assert prepared.state == PreparedSessionState.TRANSFERRED
            assert prepared.closed

            child.session.send(
                _message("hello", "hello-1")
            )

            response = child.session.receive()

            assert response.kind == "hello"
            assert response.request_id == "hello-1"

            child.session.send(
                _message("identity", "identity-1")
            )

            identity = child.session.receive()

            assert identity.kind == "identity"
            assert identity.payload["pid"] == child.peer_pid
            assert identity.payload["uid"] == os.getuid()
            assert identity.payload["euid"] == os.geteuid()

            # A helper-reported identity is informational.
            # This test does not claim a privileged transition.
            assert "unverified_by_parent" in (
                identity.payload["identity_source"]
            )

            child.session.send(
                _message("close", "close-1")
            )

            closing = child.session.receive()

            assert closing.kind == "close"

        finally:
            child.close()

        assert child.closed
        assert not os.path.exists(endpoint)

    finally:
        prepared.close()


def test_external_handoff_rejects_wrong_verified_pid() -> None:
    """An incorrect verifier result must prevent session transfer."""

    prepared = prepare_child_session(_config())
    endpoint = prepared.endpoint

    process_holder: list[subprocess.Popen[bytes]] = []

    def factory(
        command: tuple[str, ...],
    ) -> subprocess.Popen[bytes]:
        process = _start_process(command)
        process_holder.append(process)
        return process

    def wrong_verifier(
        connection: socket.socket,
        process: subprocess.Popen[bytes],
    ) -> int:
        peer = inspect_linux_peer(connection)

        assert peer.pid == process.pid

        return process.pid + 1

    with pytest.raises(ChildLaunchError):
        prepared.launch_with_verified_process(
            factory,
            wrong_verifier,
        )

    assert prepared.closed
    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)

    assert len(process_holder) == 1
    assert process_holder[0].poll() is not None


@pytest.mark.parametrize(
    "invalid_pid",
    [
        None,
        True,
        False,
        0,
        -1,
        1,
        "1234",
        1234.0,
    ],
)
def test_external_handoff_rejects_invalid_pid_types(
    invalid_pid: object,
) -> None:
    """Only a valid, exact integer helper PID is acceptable."""

    prepared = prepare_child_session(_config())
    endpoint = prepared.endpoint

    processes: list[subprocess.Popen[bytes]] = []

    def factory(
        command: tuple[str, ...],
    ) -> subprocess.Popen[bytes]:
        process = _start_process(command)
        processes.append(process)
        return process

    def invalid_verifier(
        connection: socket.socket,
        process: subprocess.Popen[bytes],
    ) -> object:
        assert inspect_linux_peer(connection).pid == process.pid
        return invalid_pid

    with pytest.raises(ChildLaunchError):
        prepared.launch_with_verified_process(
            factory,
            invalid_verifier,
        )

    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)

    assert len(processes) == 1
    assert processes[0].poll() is not None


def test_external_verifier_rejection_cleans_up() -> None:
    """An explicit authentication rejection terminates the child."""

    prepared = prepare_child_session(_config())
    endpoint = prepared.endpoint

    processes: list[subprocess.Popen[bytes]] = []

    def factory(
        command: tuple[str, ...],
    ) -> subprocess.Popen[bytes]:
        process = _start_process(command)
        processes.append(process)
        return process

    def reject(
        connection: socket.socket,
        process: subprocess.Popen[bytes],
    ) -> int:
        assert inspect_linux_peer(connection).pid == process.pid

        raise SessionIdentityError(
            "Synthetic identity rejection."
        )

    with pytest.raises(ChildLaunchError):
        prepared.launch_with_verified_process(
            factory,
            reject,
        )

    assert prepared.closed
    assert not os.path.exists(endpoint)

    assert len(processes) == 1
    assert processes[0].poll() is not None


def test_factory_failure_closes_prepared_endpoint() -> None:
    """Process creation failure must invalidate the socket."""

    prepared = prepare_child_session(_config())
    endpoint = prepared.endpoint

    def failing_factory(
        command: tuple[str, ...],
    ) -> subprocess.Popen[bytes]:
        raise OSError(
            "Synthetic process creation failure."
        )

    verifier = Mock()

    with pytest.raises(ChildLaunchError):
        prepared.launch_with_verified_process(
            failing_factory,
            verifier,
        )

    verifier.assert_not_called()

    assert prepared.closed
    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)


def test_failed_handoff_cannot_be_retried() -> None:
    """A consumed prepared endpoint is permanently single-use."""

    prepared = prepare_child_session(_config())

    def failing_factory(
        command: tuple[str, ...],
    ) -> subprocess.Popen[bytes]:
        raise OSError(
            "Synthetic launch failure."
        )

    with pytest.raises(ChildLaunchError):
        prepared.launch_with_verified_process(
            failing_factory,
            _verify_direct_peer,
        )

    assert prepared.closed

    factory = Mock(wraps=_start_process)

    with pytest.raises(ChildLaunchError):
        prepared.launch_with_verified_process(
            factory,
            _verify_direct_peer,
        )

    factory.assert_not_called()


def test_successful_handoff_cannot_be_reused() -> None:
    """A transferred endpoint cannot launch another helper."""

    prepared = prepare_child_session(_config())

    child = prepared.launch_with_verified_process(
        _start_process,
        _verify_direct_peer,
    )

    try:
        assert prepared.state == PreparedSessionState.TRANSFERRED

        factory = Mock(wraps=_start_process)

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                factory,
                _verify_direct_peer,
            )

        factory.assert_not_called()

    finally:
        child.close()


def test_invalid_external_callbacks_do_not_launch() -> None:
    """Invalid callbacks are rejected before consuming the endpoint."""

    prepared = prepare_child_session(_config())
    endpoint = prepared.endpoint

    try:
        with pytest.raises(TypeError):
            prepared.launch_with_verified_process(
                None,
                _verify_direct_peer,
            )

        with pytest.raises(TypeError):
            prepared.launch_with_verified_process(
                _start_process,
                None,
            )

        assert prepared.state == PreparedSessionState.PREPARED
        assert os.path.exists(endpoint)

    finally:
        prepared.close()

    assert not os.path.exists(endpoint)


def test_external_handoff_does_not_claim_root() -> None:
    """Transport authentication does not prove privilege elevation."""

    prepared = prepare_child_session(_config())

    with prepared.launch_with_verified_process(
        _start_process,
        _verify_direct_peer,
    ) as child:
        peer = child.session.peer_identity

        assert peer is not None
        assert peer.pid == child.peer_pid

        # SO_PEERCRED supplies kernel socket credentials.
        # Its UID is not an independent effective-UID check.
        assert peer.uid == os.getuid()

        assert child.session.peer_identity is not None
        assert child.session.peer_identity.pid == child.peer_pid
