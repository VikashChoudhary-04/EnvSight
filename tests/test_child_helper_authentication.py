"""EnvSight child-helper authentication regression tests.

Verify the helper's parent and Unix-socket peer authentication behavior.

Security coverage:

- Ordinary sessions require the immediate parent as socket owner.
- Explicit parent PIDs are strictly validated.
- A reviewed launcher may identify a socket owner across an
  intermediate process hierarchy.
- Kernel peer credentials must match the expected socket owner.
- Changed peer credentials terminate the session.
- Changed immediate-parent identity terminates ordinary sessions.
- Invalid socket paths fail closed.
- Protocol failures fail closed.
- Authentication failures never dispatch collection requests.
- No test executes sudo or changes process credentials.

An explicit socket-owner PID is not proof of helper provenance,
effective UID, or successful privilege acquisition.
"""

from __future__ import annotations

import os
import socket
from unittest.mock import MagicMock, patch

import pytest

from envsight.child_helper import (
    _valid_parent_pid,
    main,
    serve,
)
from envsight.privileged_session import (
    PeerIdentity,
    SessionMessage,
    SessionProtocolError,
)


pytestmark = pytest.mark.skipif(
    not hasattr(socket, "SO_PEERCRED"),
    reason="Linux SO_PEERCRED is required.",
)


_PARENT_PID = 4200
_SOCKET_OWNER_PID = 4300
_HELPER_PARENT_PID = 4400
_SOCKET_PATH = "/tmp/envsight-test-session.sock"


def _peer(pid: int) -> PeerIdentity:
    """Construct representative kernel peer credentials."""

    return PeerIdentity(
        pid=pid,
        uid=os.getuid(),
        gid=os.getgid(),
    )


def _close_request() -> SessionMessage:
    """Create a valid request that terminates the helper session."""

    return SessionMessage(
        kind="close",
        request_id="test-close",
        payload={},
    )


def _mock_socket() -> MagicMock:
    """Create a socket context-manager mock."""

    sock = MagicMock(spec=socket.socket)
    sock.__enter__.return_value = sock
    sock.__exit__.return_value = False
    return sock


@pytest.mark.parametrize(
    "value,expected",
    [
        (2, True),
        (1234, True),
        (1, False),
        (0, False),
        (-1, False),
        (True, False),
        (False, False),
        ("1234", False),
        (None, False),
        (1.5, False),
    ],
)
def test_expected_parent_pid_validation(
    value: object,
    expected: bool,
) -> None:
    """Only positive integer PIDs greater than one are accepted."""

    assert _valid_parent_pid(value) is expected


@pytest.mark.parametrize(
    "socket_path",
    [
        "",
        "relative.sock",
        "../relative.sock",
        "/tmp/invalid\x00socket",
        "/" + "x" * 200,
        None,
        123,
    ],
)
def test_invalid_socket_paths_fail_closed(
    socket_path: object,
) -> None:
    """Invalid socket endpoints must be rejected before connection."""

    with patch(
        "envsight.child_helper.socket.socket"
    ) as socket_factory:
        result = serve(
            socket_path,  # type: ignore[arg-type]
        )

    assert result == 1
    socket_factory.assert_not_called()


@pytest.mark.parametrize(
    "parent_pid",
    [
        0,
        1,
        -1,
        True,
        False,
        "4200",
        3.14,
    ],
)
def test_invalid_explicit_parent_pid_fails_closed(
    parent_pid: object,
) -> None:
    """Invalid explicit parent identities cannot open sessions."""

    with patch(
        "envsight.child_helper.socket.socket"
    ) as socket_factory:
        result = serve(
            _SOCKET_PATH,
            expected_parent_pid=parent_pid,  # type: ignore[arg-type]
        )

    assert result == 1
    socket_factory.assert_not_called()


def test_ordinary_session_accepts_immediate_parent() -> None:
    """A direct child accepts its actual parent as the socket owner."""

    sock = _mock_socket()
    peer = _peer(_PARENT_PID)

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=_PARENT_PID,
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer",
            return_value=peer,
        ) as inspect,
        patch(
            "envsight.child_helper._receive",
            return_value=_close_request(),
        ),
        patch(
            "envsight.child_helper._send"
        ) as send,
    ):
        result = serve(_SOCKET_PATH)

    assert result == 0
    assert inspect.call_count == 2
    send.assert_called_once()

    response = send.call_args.args[1]
    assert response.kind == "close"


def test_ordinary_session_rejects_unexpected_socket_owner() -> None:
    """An ordinary child cannot accept a different socket-owner PID."""

    sock = _mock_socket()

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=_PARENT_PID,
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer",
            return_value=_peer(_SOCKET_OWNER_PID),
        ),
        patch(
            "envsight.child_helper._receive"
        ) as receive,
    ):
        result = serve(_SOCKET_PATH)

    assert result == 1
    receive.assert_not_called()


def test_explicit_socket_owner_across_intermediate_parent() -> None:
    """An explicit socket owner may differ from the immediate parent.

    This tests socket-owner authentication only. It does not establish
    that the helper was launched by sudo or acquired root privileges.
    """

    sock = _mock_socket()
    peer = _peer(_SOCKET_OWNER_PID)

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=_HELPER_PARENT_PID,
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer",
            return_value=peer,
        ),
        patch(
            "envsight.child_helper._receive",
            return_value=_close_request(),
        ),
        patch(
            "envsight.child_helper._send"
        ) as send,
    ):
        result = serve(
            _SOCKET_PATH,
            expected_parent_pid=_SOCKET_OWNER_PID,
        )

    assert result == 0
    send.assert_called_once()


def test_explicit_socket_owner_mismatch_is_rejected() -> None:
    """An explicit PID cannot override actual kernel peer credentials."""

    sock = _mock_socket()

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=_HELPER_PARENT_PID,
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer",
            return_value=_peer(_HELPER_PARENT_PID),
        ),
        patch(
            "envsight.child_helper._receive"
        ) as receive,
    ):
        result = serve(
            _SOCKET_PATH,
            expected_parent_pid=_SOCKET_OWNER_PID,
        )

    assert result == 1
    receive.assert_not_called()


def test_changed_kernel_peer_identity_terminates_session() -> None:
    """The helper must reject a changed kernel socket identity."""

    sock = _mock_socket()

    original = _peer(_SOCKET_OWNER_PID)
    changed = _peer(_SOCKET_OWNER_PID + 1)

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=_HELPER_PARENT_PID,
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer",
            side_effect=[original, changed],
        ),
        patch(
            "envsight.child_helper._receive"
        ) as receive,
    ):
        result = serve(
            _SOCKET_PATH,
            expected_parent_pid=_SOCKET_OWNER_PID,
        )

    assert result == 1
    receive.assert_not_called()


def test_changed_immediate_parent_terminates_ordinary_session() -> None:
    """Ordinary sessions retain their immediate-parent continuity check."""

    sock = _mock_socket()

    with (
        patch(
            "envsight.child_helper.os.getppid",
            side_effect=[
                _PARENT_PID,
                _PARENT_PID + 1,
            ],
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer",
            return_value=_peer(_PARENT_PID),
        ),
        patch(
            "envsight.child_helper._receive"
        ) as receive,
    ):
        result = serve(_SOCKET_PATH)

    assert result == 1
    receive.assert_not_called()


def test_orphaned_helper_fails_closed() -> None:
    """A helper with no valid initial parent must not connect."""

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=1,
        ),
        patch(
            "envsight.child_helper.socket.socket"
        ) as socket_factory,
    ):
        result = serve(
            _SOCKET_PATH,
            expected_parent_pid=_SOCKET_OWNER_PID,
        )

    assert result == 1
    socket_factory.assert_not_called()


def test_protocol_error_terminates_session() -> None:
    """Malformed protocol traffic cannot keep a session active."""

    sock = _mock_socket()

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=_PARENT_PID,
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer",
            return_value=_peer(_PARENT_PID),
        ),
        patch(
            "envsight.child_helper._receive",
            side_effect=SessionProtocolError(
                "Invalid protocol message."
            ),
        ),
        patch(
            "envsight.child_helper._send"
        ) as send,
    ):
        result = serve(_SOCKET_PATH)

    assert result == 1
    send.assert_not_called()


def test_socket_connection_failure_terminates_session() -> None:
    """An unavailable socket must fail without further operations."""

    sock = _mock_socket()
    sock.connect.side_effect = ConnectionRefusedError()

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=_PARENT_PID,
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer"
        ) as inspect,
    ):
        result = serve(_SOCKET_PATH)

    assert result == 1
    inspect.assert_not_called()


def test_main_passes_explicit_parent_pid() -> None:
    """The CLI must preserve the explicitly supplied PID."""

    with patch(
        "envsight.child_helper.serve",
        return_value=0,
    ) as serve_mock:
        result = main(
            [
                "--envsight-session-socket",
                _SOCKET_PATH,
                "--envsight-parent-pid",
                str(_SOCKET_OWNER_PID),
            ]
        )

    assert result == 0
    serve_mock.assert_called_once_with(
        _SOCKET_PATH,
        expected_parent_pid=_SOCKET_OWNER_PID,
    )


def test_main_defaults_to_immediate_parent_authentication() -> None:
    """Without an explicit PID, the original behavior is preserved."""

    with patch(
        "envsight.child_helper.serve",
        return_value=0,
    ) as serve_mock:
        result = main(
            [
                "--envsight-session-socket",
                _SOCKET_PATH,
            ]
        )

    assert result == 0
    serve_mock.assert_called_once_with(
        _SOCKET_PATH,
        expected_parent_pid=None,
    )


def test_explicit_parent_authentication_is_not_root_attestation() -> None:
    """Socket-owner authentication must not be confused with root proof."""

    sock = _mock_socket()

    with (
        patch(
            "envsight.child_helper.os.getppid",
            return_value=_HELPER_PARENT_PID,
        ),
        patch(
            "envsight.child_helper.socket.socket",
            return_value=sock,
        ),
        patch(
            "envsight.child_helper.inspect_linux_peer",
            return_value=_peer(_SOCKET_OWNER_PID),
        ),
        patch(
            "envsight.child_helper._receive",
            return_value=_close_request(),
        ),
        patch(
            "envsight.child_helper._send",
        ),
    ):
        result = serve(
            _SOCKET_PATH,
            expected_parent_pid=_SOCKET_OWNER_PID,
        )

    assert result == 0

    # Successful socket-owner authentication is not evidence that
    # effective UID zero was established.
    assert not hasattr(sock, "root_transition_verified")
