"""EnvSight — security regression tests for external child-session handoff.

Exercise the single-use external process handoff without invoking sudo,
changing credentials, or performing privileged collection.

The tests use fixed Python children and Linux Unix-domain sockets.

Coverage includes:

- Exact prepared command preservation.
- Successful authenticated ownership transfer.
- Independent kernel peer PID verification.
- Rejection of incorrect and malformed peer PIDs.
- Rejection of verifier failures.
- Rejection of invalid process factory results.
- Startup expiration and connection deadlines.
- Single-use lifecycle enforcement.
- Session and temporary-directory cleanup.
- Preservation of the non-elevating launcher API.
- Rejection of non-isolated process groups.
- Direct-child cleanup when group ownership is unverified.
- Group-wide cleanup only after ownership verification.
- Cleanup following failed peer authentication.
- Reaping of launched subprocesses.
- Prevention of unsafe group signals to the test runner.

These tests do not establish the security of a future sudo executor.
That executor must independently verify authorization, effective UID,
helper provenance, exact execution identity, and lifecycle ownership.

No test invokes sudo or attempts privilege escalation.
"""

from __future__ import annotations

import os
import signal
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
    _is_verified_group_leader,
    _stop_process_group,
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
# It remains alive until its parent closes the session and
# terminates the isolated process.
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
# It exercises bounded startup failure and cleanup.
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


def _start_nonisolated_process(
    command: tuple[str, ...],
) -> subprocess.Popen[bytes]:
    """Start a child without creating an isolated process group.

    This deliberately violates the external handoff contract.

    Tests using this helper must ensure that no group-wide signal
    is sent to the caller's process group.
    """

    return subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
        close_fds=True,
        start_new_session=False,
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
    """Authenticate the exact direct-child PID using kernel credentials.

    This verifier is appropriate only for the non-elevated test child.
    It does not prove effective UID zero or elevated provenance.
    """

    peer = inspect_linux_peer(connection)

    if peer.pid != process.pid:
        raise SessionIdentityError(
            "The connecting process is not the launched child."
        )

    return peer.pid


def _assert_removed(endpoint: str) -> None:
    """Assert removal of both the socket and its private directory."""

    assert not os.path.exists(endpoint)
    assert not os.path.exists(os.path.dirname(endpoint))


def _reap_test_process(
    process: subprocess.Popen[bytes],
) -> None:
    """Reap a directly owned test child without group-wide signaling.

    This fallback is used by tests that intentionally construct
    malformed launch conditions. It must never kill a process group.
    """

    try:
        if process.poll() is None:
            process.kill()

        process.wait(timeout=3)

    except ProcessLookupError:
        pass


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

            assert os.path.isdir(directory)
            assert os.path.exists(endpoint)

        finally:
            launched.close()

        assert launched.closed
        assert launched.session.state == SessionState.CLOSED
        assert launched._process.poll() is not None

        _assert_removed(endpoint)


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
        endpoint = prepared.endpoint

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

        _assert_removed(endpoint)


def test_verifier_identity_failure_closes_endpoint() -> None:
    """A rejected kernel identity cannot transfer ownership."""

    with prepare_child_session(_config()) as prepared:
        endpoint = prepared.endpoint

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

        _assert_removed(endpoint)


@pytest.mark.parametrize(
    "invalid_pid",
    [
        None,
        False,
        True,
        0,
        -1,
        1,
        "12345",
        3.14,
        (),
    ],
)
def test_invalid_verifier_return_type_is_rejected(
    invalid_pid: object,
) -> None:
    """Only an exact positive integer matching the peer PID is valid."""

    with prepare_child_session(_config()) as prepared:
        endpoint = prepared.endpoint

        def invalid_verifier(
            connection: socket.socket,
            process: subprocess.Popen[bytes],
        ) -> object:
            return invalid_pid

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                _start_process,
                invalid_verifier,
            )

        assert prepared.closed

        _assert_removed(endpoint)


def test_process_factory_failure_cleans_endpoint() -> None:
    """A failed process launch must not leave a reusable socket."""

    with prepare_child_session(_config()) as prepared:
        endpoint = prepared.endpoint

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

        _assert_removed(endpoint)


def test_invalid_process_factory_result_is_rejected() -> None:
    """The process factory must return a real subprocess handle."""

    with prepare_child_session(_config()) as prepared:
        endpoint = prepared.endpoint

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

        _assert_removed(endpoint)


def test_expired_preparation_cannot_launch() -> None:
    """An expired endpoint cannot start a child."""

    config = _config(
        startup_timeout_seconds=0.05,
    )

    with prepare_child_session(config) as prepared:
        endpoint = prepared.endpoint

        # Avoid a wall-clock delay by expiring the recorded
        # monotonic preparation time directly.
        assert prepared._prepared_at is not None
        prepared._prepared_at -= 10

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

        _assert_removed(endpoint)


def test_nonconnecting_child_times_out() -> None:
    """A child that never connects cannot keep the endpoint alive."""

    config = _config(
        connecting=False,
        startup_timeout_seconds=0.3,
    )

    with prepare_child_session(config) as prepared:
        endpoint = prepared.endpoint

        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                _start_process,
                _verify_direct_peer,
            )

        assert prepared.state == PreparedSessionState.CLOSED

        _assert_removed(endpoint)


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
    """A failed attempt permanently consumes the endpoint."""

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

    assert os.path.exists(endpoint)

    prepared.close()
    prepared.close()

    assert prepared.closed
    assert prepared.state == PreparedSessionState.CLOSED

    _assert_removed(endpoint)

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


def test_isolated_process_is_recognized_as_group_leader() -> None:
    """A live child started in a new session must lead its group."""

    process = _start_process(
        (
            _python_executable(),
            "-c",
            _NONCONNECTING_CHILD,
        )
    )

    try:
        assert _is_verified_group_leader(process)
        assert os.getpgid(process.pid) == process.pid

    finally:
        _stop_process_group(
            process,
            group_ownership_verified=True,
        )

    assert process.poll() is not None


def test_nonisolated_process_is_not_verified_group_leader() -> None:
    """A child sharing the caller's process group must be rejected."""

    process = _start_nonisolated_process(
        (
            _python_executable(),
            "-c",
            _NONCONNECTING_CHILD,
        )
    )

    try:
        assert os.getpgid(process.pid) != process.pid
        assert not _is_verified_group_leader(process)

    finally:
        _reap_test_process(process)

    assert process.poll() is not None


def test_unverified_group_cleanup_never_calls_killpg() -> None:
    """Unverified ownership must permit only direct-child cleanup."""

    process = _start_nonisolated_process(
        (
            _python_executable(),
            "-c",
            _NONCONNECTING_CHILD,
        )
    )

    try:
        with patch(
            "envsight.child_launcher.os.killpg",
            side_effect=AssertionError(
                "Unverified process group must not be signaled."
            ),
        ) as killpg:
            _stop_process_group(
                process,
                group_ownership_verified=False,
            )

        killpg.assert_not_called()

        assert process.poll() is not None

    finally:
        _reap_test_process(process)


def test_prior_group_verification_cannot_override_fresh_check() -> None:
    """A stale ownership claim must not authorize group signaling."""

    process = _start_nonisolated_process(
        (
            _python_executable(),
            "-c",
            _NONCONNECTING_CHILD,
        )
    )

    try:
        # Deliberately pass a stale/incorrect ownership assertion.
        # The cleanup function must independently check again.
        with patch(
            "envsight.child_launcher.os.killpg",
            side_effect=AssertionError(
                "Fresh ownership verification was bypassed."
            ),
        ) as killpg:
            _stop_process_group(
                process,
                group_ownership_verified=True,
            )

        killpg.assert_not_called()

        assert process.poll() is not None

    finally:
        _reap_test_process(process)


def test_verified_group_cleanup_uses_group_signal() -> None:
    """Verified ownership permits cleanup of an isolated group."""

    process = _start_process(
        (
            _python_executable(),
            "-c",
            _NONCONNECTING_CHILD,
        )
    )

    original_killpg = os.killpg

    try:
        assert _is_verified_group_leader(process)

        with patch(
            "envsight.child_launcher.os.killpg",
            wraps=original_killpg,
        ) as killpg:
            _stop_process_group(
                process,
                group_ownership_verified=True,
            )

        killpg.assert_called_once_with(
            process.pid,
            signal.SIGKILL,
        )

        assert process.poll() is not None

    finally:
        _reap_test_process(process)


def test_nonisolated_external_handoff_rejected_without_group_signal() -> None:
    """A non-isolated factory result must fail without unsafe killpg."""

    prepared = prepare_child_session(_config())

    endpoint = prepared.endpoint

    launched: list[subprocess.Popen[bytes]] = []

    def nonisolated_factory(
        command: tuple[str, ...],
    ) -> subprocess.Popen[bytes]:
        process = _start_nonisolated_process(command)
        launched.append(process)
        return process

    try:
        with patch(
            "envsight.child_launcher.os.killpg",
            side_effect=AssertionError(
                "Non-isolated handoff attempted group termination."
            ),
        ) as killpg:
            with pytest.raises(ChildLaunchError):
                prepared.launch_with_verified_process(
                    nonisolated_factory,
                    _verify_direct_peer,
                )

        killpg.assert_not_called()

        assert prepared.state == PreparedSessionState.CLOSED
        assert prepared.closed

        _assert_removed(endpoint)

        assert len(launched) == 1
        assert launched[0].poll() is not None

    finally:
        for process in launched:
            _reap_test_process(process)

        prepared.close()


def test_failed_authentication_reaps_isolated_child() -> None:
    """Rejected peer authentication must terminate the launched child."""

    prepared = prepare_child_session(_config())

    endpoint = prepared.endpoint

    launched: list[subprocess.Popen[bytes]] = []

    def recording_factory(
        command: tuple[str, ...],
    ) -> subprocess.Popen[bytes]:
        process = _start_process(command)
        launched.append(process)
        return process

    def rejecting_verifier(
        connection: socket.socket,
        process: subprocess.Popen[bytes],
    ) -> int:
        raise SessionIdentityError(
            "Synthetic authentication failure."
        )

    try:
        with pytest.raises(ChildLaunchError):
            prepared.launch_with_verified_process(
                recording_factory,
                rejecting_verifier,
            )

        assert prepared.state == PreparedSessionState.CLOSED

        _assert_removed(endpoint)

        assert len(launched) == 1
        assert launched[0].poll() is not None

    finally:
        for process in launched:
            _reap_test_process(process)

        prepared.close()


def test_successful_handoff_cleanup_reaps_child() -> None:
    """Transferred ownership must include subprocess reaping."""

    prepared = prepare_child_session(_config())

    endpoint = prepared.endpoint

    child = prepared.launch_with_verified_process(
        _start_process,
        _verify_direct_peer,
    )

    try:
        assert prepared.state == PreparedSessionState.TRANSFERRED
        assert not child.closed
        assert child._process.poll() is None

    finally:
        child.close()

    assert child.closed
    assert child._process.poll() is not None

    _assert_removed(endpoint)


def test_successful_handoff_close_is_idempotent() -> None:
    """Repeated closure must not reuse or signal an old process group."""

    prepared = prepare_child_session(_config())

    endpoint = prepared.endpoint

    child = prepared.launch_with_verified_process(
        _start_process,
        _verify_direct_peer,
    )

    child.close()

    assert child.closed
    assert child._process.poll() is not None

    with patch(
        "envsight.child_launcher.os.killpg",
        side_effect=AssertionError(
            "Repeated close must not signal a process group."
        ),
    ) as killpg:
        child.close()

    killpg.assert_not_called()

    _assert_removed(endpoint)


def test_exited_process_cannot_establish_fresh_group_ownership() -> None:
    """An exited leader cannot supply current group ownership evidence."""

    process = subprocess.Popen(
        (
            _python_executable(),
            "-c",
            "import sys; sys.exit(0)",
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    process.wait(timeout=3)

    assert not _is_verified_group_leader(process)

    with patch(
        "envsight.child_launcher.os.killpg",
        side_effect=AssertionError(
            "An exited leader must not trigger group signaling."
        ),
    ) as killpg:
        _stop_process_group(
            process,
            group_ownership_verified=True,
        )

    killpg.assert_not_called()

    assert process.poll() is not None


def test_peer_credentials_do_not_prove_effective_root() -> None:
    """A kernel socket UID is not an effective-UID attestation."""

    with prepare_child_session(_config()) as prepared:
        with prepared.launch_with_verified_process(
            _start_process,
            _verify_direct_peer,
        ) as launched:
            peer = launched.session.peer_identity

            assert peer is not None
            assert peer.pid == launched.peer_pid
            assert peer.uid == os.getuid()
            assert peer.gid == os.getgid()

            # SO_PEERCRED reports the peer's real UID.
            # It does not independently attest effective UID.
            assert not hasattr(peer, "euid")
