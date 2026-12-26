"""Regression and integration tests for EnvSight's child-session launcher.

The real helper runs with the test process's existing permissions.
No privilege transition, external network request, or credential
prompt occurs.

Coverage includes:

- Configuration and resource-limit validation.
- Non-elevating compatibility launcher behavior.
- Preparation without process execution.
- Exact final-command construction.
- Private Unix-domain socket permissions.
- Prepared endpoint cleanup and context management.
- Single-use launch enforcement.
- Prepared endpoint expiration.
- Failed launch cleanup.
- Successful resource ownership transfer.
- Linux kernel peer PID and UID authentication.
- Process-group cleanup.
- Real helper identity and read-only collection protocol.

No test invokes sudo or attempts privilege escalation.
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

from envsight.child_launcher import (
    ChildLaunchConfig,
    ChildLaunchError,
    PreparedChildSession,
    PreparedSessionState,
    _stop_process_group,
    launch_child,
    prepare_child_session,
)
from envsight.privileged_session import SessionMessage, SessionState


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"),
    reason="The launcher authenticates Linux Unix-domain socket peers.",
)


CONNECT_HELPER = """
import socket
import sys
import time

assert sys.argv[-2] == '--envsight-session-socket'

sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
sock.connect(sys.argv[-1])

time.sleep(10)
"""

EXIT_HELPER = "import sys; sys.exit(0)"
SLEEP_HELPER = "import time; time.sleep(10)"


def config_for(
    script: str,
    *,
    startup: float = 5.0,
    messages: int = 8,
) -> ChildLaunchConfig:
    """Construct a fixed, non-elevating Python helper configuration."""

    return ChildLaunchConfig(
        executable=sys.executable,
        arguments=("-c", script),
        startup_timeout_seconds=startup,
        session_timeout_seconds=0.5,
        max_messages=messages,
    )


def real_helper_config() -> ChildLaunchConfig:
    """Run the checked-out helper under the existing interpreter identity.

    The launcher clears PYTHONPATH and sets cwd='/'. An explicit
    test-controlled repository path avoids relying on editable
    installation.
    """

    repository_root = str(
        Path(__file__).resolve().parents[1]
    )

    bootstrap = (
        "import runpy, sys; "
        f"sys.path.insert(0, {repository_root!r}); "
        "runpy.run_module("
        "'envsight.child_helper', run_name='__main__')"
    )

    return ChildLaunchConfig(
        executable=sys.executable,
        arguments=("-c", bootstrap),
        startup_timeout_seconds=5.0,
        session_timeout_seconds=3.0,
        max_messages=16,
    )


def exchange(
    child,
    kind: str,
    request_id: str,
    payload: dict,
) -> SessionMessage:
    """Exchange one request/response pair over the authenticated socket."""

    child.session.send(
        SessionMessage(
            kind=kind,
            request_id=request_id,
            payload=payload,
        )
    )

    response = child.session.receive()

    assert response.request_id == request_id

    return response


@pytest.mark.parametrize(
    "path",
    [
        "python",
        "relative/python",
        "",
        "/tmp/../bin/python",
        "/bin/python\x00evil",
    ],
)
def test_rejects_unsafe_executable_paths(path: str) -> None:
    """Reject noncanonical or unsafe executable paths."""

    with pytest.raises(ValueError):
        ChildLaunchConfig(executable=path)


@pytest.mark.parametrize(
    "arguments",
    [
        ["-c"],
        ("ok", "bad\x00argument"),
        (42,),
    ],
)
def test_rejects_invalid_arguments(arguments: object) -> None:
    """Reject mutable or malformed fixed arguments."""

    with pytest.raises(ValueError):
        ChildLaunchConfig(
            executable="/usr/bin/python3",
            arguments=arguments,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("startup_timeout_seconds", 0),
        ("startup_timeout_seconds", 31),
        ("startup_timeout_seconds", True),
        ("startup_timeout_seconds", float("nan")),
        ("startup_timeout_seconds", float("inf")),
        ("session_timeout_seconds", 0),
        ("session_timeout_seconds", 31),
        ("session_timeout_seconds", float("nan")),
        ("session_timeout_seconds", float("-inf")),
        ("max_messages", 0),
        ("max_messages", 129),
        ("max_messages", True),
    ],
)
def test_rejects_invalid_resource_limits(
    field: str,
    value: object,
) -> None:
    """Reject invalid deadlines and message budgets."""

    with pytest.raises(ValueError):
        ChildLaunchConfig(
            executable="/usr/bin/python3",
            **{field: value},
        )


def test_rejects_non_config_input() -> None:
    """Both launcher entry points require a structured configuration."""

    with pytest.raises(TypeError):
        launch_child("/usr/bin/python3")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        prepare_child_session(
            "/usr/bin/python3"  # type: ignore[arg-type]
        )


def test_preparation_does_not_launch_process() -> None:
    """Preparing a session must never execute the configured helper."""

    config = config_for(CONNECT_HELPER)

    with patch(
        "envsight.child_launcher.subprocess.Popen",
    ) as popen:
        with prepare_child_session(config) as prepared:
            assert isinstance(prepared, PreparedChildSession)
            assert prepared.state == PreparedSessionState.PREPARED
            assert not prepared.closed
            assert os.path.exists(prepared.endpoint)

            popen.assert_not_called()

        popen.assert_not_called()


def test_prepared_exact_command_includes_socket_path() -> None:
    """The final argv must be available before process execution."""

    config = config_for(CONNECT_HELPER)

    with prepare_child_session(config) as prepared:
        endpoint = prepared.endpoint
        command = prepared.exact_command

        assert isinstance(command, tuple)

        assert command == (
            config.executable,
            *config.arguments,
            "--envsight-session-socket",
            endpoint,
        )

        assert command[-1] == endpoint
        assert os.path.exists(endpoint)


def test_prepared_endpoint_is_private() -> None:
    """The session directory and socket must have restrictive modes."""

    with prepare_child_session(
        config_for(CONNECT_HELPER)
    ) as prepared:
        endpoint = prepared.endpoint
        directory = os.path.dirname(endpoint)

        directory_metadata = os.lstat(directory)
        socket_metadata = os.lstat(endpoint)

        assert stat.S_ISDIR(directory_metadata.st_mode)
        assert stat.S_ISSOCK(socket_metadata.st_mode)

        assert stat.S_IMODE(directory_metadata.st_mode) == 0o700
        assert stat.S_IMODE(socket_metadata.st_mode) == 0o600

        assert directory_metadata.st_uid == os.getuid()
        assert socket_metadata.st_uid == os.getuid()


def test_close_unused_preparation_removes_resources() -> None:
    """Closing an unused preparation must remove its socket and directory."""

    prepared = prepare_child_session(
        config_for(CONNECT_HELPER)
    )

    endpoint = prepared.endpoint
    directory = os.path.dirname(endpoint)

    assert os.path.exists(endpoint)
    assert os.path.isdir(directory)

    prepared.close()
    prepared.close()

    assert prepared.closed
    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)
    assert not os.path.exists(directory)

    with pytest.raises(ChildLaunchError):
        _ = prepared.endpoint

    with pytest.raises(ChildLaunchError):
        _ = prepared.exact_command

    with pytest.raises(ChildLaunchError):
        prepared.launch()


def test_prepared_context_closes_without_launch() -> None:
    """Context exit must discard an unused preparation."""

    with prepare_child_session(
        config_for(CONNECT_HELPER)
    ) as prepared:
        endpoint = prepared.endpoint
        directory = os.path.dirname(endpoint)

        assert prepared.state == PreparedSessionState.PREPARED

    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)
    assert not os.path.exists(directory)


def test_closed_preparation_cannot_reenter_context() -> None:
    """Closed preparations must not be reused."""

    prepared = prepare_child_session(
        config_for(CONNECT_HELPER)
    )

    prepared.close()

    with pytest.raises(ChildLaunchError):
        prepared.__enter__()


def test_expired_preparation_cannot_launch() -> None:
    """A preparation past its startup deadline must fail closed."""

    config = config_for(
        CONNECT_HELPER,
        startup=0.1,
    )

    prepared = prepare_child_session(config)

    endpoint = prepared.endpoint
    directory = os.path.dirname(endpoint)

    # Set the recorded preparation time into the past rather than
    # relying on a slow wall-clock sleep in the CI environment.
    assert prepared._prepared_at is not None

    prepared._prepared_at -= 10

    with patch(
        "envsight.child_launcher.subprocess.Popen",
    ) as popen:
        with pytest.raises(ChildLaunchError):
            prepared.launch()

        popen.assert_not_called()

    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)
    assert not os.path.exists(directory)


def test_prepared_launch_authenticates_child() -> None:
    """Launching a prepared endpoint must authenticate the exact child PID."""

    config = config_for(CONNECT_HELPER)

    prepared = prepare_child_session(config)

    endpoint = prepared.endpoint
    directory = os.path.dirname(endpoint)

    expected_command = prepared.exact_command

    with prepared.launch() as child:
        assert child.pid > 0
        assert not child.closed

        assert prepared.state == PreparedSessionState.TRANSFERRED
        assert prepared.closed

        assert child.session.state == SessionState.PEER_VERIFIED

        peer = child.session.peer_identity

        assert peer is not None
        assert peer.pid == child.pid
        assert peer.uid == os.getuid()
        assert peer.gid == os.getgid()

        assert child._directory == directory
        assert os.path.exists(endpoint)

        assert expected_command == (
            config.executable,
            *config.arguments,
            "--envsight-session-socket",
            endpoint,
        )

    assert child.closed
    assert child.session.state == SessionState.CLOSED
    assert not os.path.exists(endpoint)
    assert not os.path.exists(directory)


def test_prepared_launch_is_single_use() -> None:
    """A transferred preparation must not launch a second child."""

    prepared = prepare_child_session(
        config_for(CONNECT_HELPER)
    )

    with prepared.launch() as child:
        assert child.pid > 0

        with pytest.raises(ChildLaunchError):
            prepared.launch()

        with pytest.raises(ChildLaunchError):
            _ = prepared.exact_command

    assert prepared.state == PreparedSessionState.TRANSFERRED


def test_prepared_launch_failure_removes_resources() -> None:
    """An early child exit must consume and clean the preparation."""

    prepared = prepare_child_session(
        config_for(EXIT_HELPER)
    )

    endpoint = prepared.endpoint
    directory = os.path.dirname(endpoint)

    with pytest.raises(ChildLaunchError):
        prepared.launch()

    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)
    assert not os.path.exists(directory)

    with pytest.raises(ChildLaunchError):
        prepared.launch()


def test_prepared_launch_timeout_removes_resources() -> None:
    """A child that never connects must not leave session resources."""

    prepared = prepare_child_session(
        config_for(
            SLEEP_HELPER,
            startup=0.15,
        )
    )

    endpoint = prepared.endpoint
    directory = os.path.dirname(endpoint)

    with pytest.raises(ChildLaunchError):
        prepared.launch()

    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)
    assert not os.path.exists(directory)


def test_prepared_launch_missing_executable_cleans_up() -> None:
    """A failed process creation must close and consume the preparation."""

    prepared = prepare_child_session(
        ChildLaunchConfig(
            executable="/definitely/not/an/envsight/helper"
        )
    )

    endpoint = prepared.endpoint
    directory = os.path.dirname(endpoint)

    with pytest.raises(ChildLaunchError):
        prepared.launch()

    assert prepared.state == PreparedSessionState.CLOSED
    assert not os.path.exists(endpoint)
    assert not os.path.exists(directory)


def test_authenticates_actual_child_pid_and_existing_uid() -> None:
    """The compatibility launcher must authenticate its real child."""

    with launch_child(config_for(CONNECT_HELPER)) as child:
        assert child.pid > 0
        assert not child.closed
        assert child.session.state == SessionState.PEER_VERIFIED

        peer = child.session.peer_identity

        assert peer is not None
        assert peer.pid == child.pid
        assert peer.uid == os.getuid()
        assert peer.gid == os.getgid()
        assert peer.verification_method == "linux_so_peercred"

    assert child.closed
    assert child.session.state == SessionState.CLOSED
    assert child._process.poll() is not None
    assert not os.path.exists(child._directory)


def test_close_is_idempotent_and_context_reentry_is_rejected() -> None:
    """Closing a launched child twice must be harmless."""

    child = launch_child(config_for(CONNECT_HELPER))

    child.close()
    child.close()

    assert child.closed

    with pytest.raises(ChildLaunchError):
        child.__enter__()


def test_child_exit_before_connect_fails_closed() -> None:
    """A helper that exits before connecting cannot be authenticated."""

    with pytest.raises(ChildLaunchError):
        launch_child(config_for(EXIT_HELPER))


def test_child_that_never_connects_times_out() -> None:
    """A helper that never connects must hit the startup deadline."""

    start = time.monotonic()

    with pytest.raises(ChildLaunchError):
        launch_child(
            config_for(
                SLEEP_HELPER,
                startup=0.15,
            )
        )

    assert time.monotonic() - start < 4


def test_missing_executable_fails_closed() -> None:
    """A missing executable must not produce a child session."""

    with pytest.raises(ChildLaunchError):
        launch_child(
            ChildLaunchConfig(
                executable="/definitely/not/an/envsight/helper"
            )
        )


def test_authenticated_child_does_not_gain_privileges() -> None:
    """Socket peer credentials do not establish effective UID."""

    with launch_child(config_for(CONNECT_HELPER)) as child:
        peer = child.session.peer_identity

        assert peer is not None
        assert peer.uid == os.getuid()
        assert peer.gid == os.getgid()

        # SO_PEERCRED does not attest the effective UID.
        assert not hasattr(peer, "euid")


def test_message_budget_is_propagated_to_session() -> None:
    """The configured message budget must be enforced."""

    with launch_child(
        config_for(
            CONNECT_HELPER,
            messages=1,
        )
    ) as child:
        child.session.send(
            SessionMessage(
                kind="hello",
                request_id="one",
                payload={},
            )
        )

        assert child.session.messages_exchanged == 1

        with pytest.raises(Exception):
            child.session.send(
                SessionMessage(
                    kind="hello",
                    request_id="two",
                    payload={},
                )
            )

        assert child.session.state == SessionState.CLOSED


def test_process_group_stop_is_idempotent_for_exited_process() -> None:
    """An already exited process must remain safely reaped."""

    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            EXIT_HELPER,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    proc.wait(timeout=3)

    _stop_process_group(proc)

    assert proc.poll() is not None


def test_real_helper_handshake_identity_and_read_only_collection() -> None:
    """Authenticate the real helper and inspect only its own procfs status."""

    with launch_child(real_helper_config()) as child:
        peer = child.session.peer_identity

        assert peer is not None
        assert peer.pid == child.pid
        assert peer.uid == os.getuid()
        assert peer.gid == os.getgid()

        hello = exchange(
            child,
            "hello",
            "hello-1",
            {},
        )

        assert hello.kind == "hello"
        assert hello.payload["protocol_version"] == 1
        assert hello.payload["operations"] == [
            "process_security_status"
        ]

        identity = exchange(
            child,
            "identity",
            "identity-1",
            {},
        )

        assert identity.kind == "identity"
        assert identity.payload["pid"] == child.pid
        assert identity.payload["uid"] == os.getuid()
        assert identity.payload["euid"] == os.geteuid()
        assert identity.payload["gid"] == os.getgid()
        assert identity.payload["egid"] == os.getegid()

        assert (
            identity.payload["identity_source"]
            == "child_os_process_apis_unverified_by_parent"
        )

        collected = exchange(
            child,
            "collection_request",
            "collection-1",
            {
                "operation": "process_security_status",
            },
        )

        assert collected.kind == "collection_result"
        assert collected.payload["operation"] == (
            "process_security_status"
        )
        assert collected.payload["source"] == "/proc/self/status"
        assert collected.payload["collector_pid"] == child.pid

        fields = collected.payload["fields"]

        assert fields["Pid"] == str(child.pid)
        assert "CapEff" in fields
        assert "NoNewPrivs" in fields
        assert "Seccomp" in fields

        closed = exchange(
            child,
            "close",
            "close-1",
            {},
        )

        assert closed.kind == "close"
        assert closed.payload == {}

    assert child.closed
    assert child.session.state == SessionState.CLOSED
    assert child._process.poll() is not None
    assert not os.path.exists(child._directory)


def test_real_helper_rejects_unapproved_collection_without_executing_it() -> None:
    """An unsupported operation must return a bounded error response."""

    with launch_child(real_helper_config()) as child:
        response = exchange(
            child,
            "collection_request",
            "denied-1",
            {
                "operation": "arbitrary_command",
            },
        )

        assert response.kind == "error"
        assert response.payload == {
            "code": "operation_not_allowed"
        }

        # A rejected request must not prevent a later allowed inspection.
        allowed = exchange(
            child,
            "collection_request",
            "allowed-1",
            {
                "operation": "process_security_status",
            },
        )

        assert allowed.kind == "collection_result"
        assert allowed.payload["collector_pid"] == child.pid

        assert exchange(
            child,
            "close",
            "close-2",
            {},
        ).kind == "close"


def test_real_helper_rejects_malformed_collection_payload() -> None:
    """Extra payload keys must not expand the helper's fixed interface."""

    with launch_child(real_helper_config()) as child:
        response = exchange(
            child,
            "collection_request",
            "malformed-1",
            {
                "operation": "process_security_status",
                "path": "/etc/shadow",
            },
        )

        assert response.kind == "error"
        assert response.payload == {
            "code": "operation_not_allowed"
        }

        assert exchange(
            child,
            "close",
            "close-3",
            {},
        ).kind == "close"
