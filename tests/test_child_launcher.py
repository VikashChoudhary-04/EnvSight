"""Regression and integration tests for the non-elevating child launcher.

The real helper runs with the test process's existing permissions. No
privilege transition, external network request, or credential prompt occurs.
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import time

import pytest

from envsight.child_launcher import (
    ChildLaunchConfig,
    ChildLaunchError,
    _stop_process_group,
    launch_child,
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


def config_for(script: str, *, startup: float = 5.0, messages: int = 8) -> ChildLaunchConfig:
    return ChildLaunchConfig(
        executable=sys.executable,
        arguments=("-c", script),
        startup_timeout_seconds=startup,
        session_timeout_seconds=0.5,
        max_messages=messages,
    )


def real_helper_config() -> ChildLaunchConfig:
    """Run the checked-out helper under the existing interpreter identity.

    The launcher intentionally clears PYTHONPATH and sets cwd='/'. An explicit
    test-controlled repository path avoids relying on editable installation.
    """
    repository_root = str(Path(__file__).resolve().parents[1])
    bootstrap = (
        "import runpy, sys; "
        f"sys.path.insert(0, {repository_root!r}); "
        "runpy.run_module('envsight.child_helper', run_name='__main__')"
    )
    return ChildLaunchConfig(
        executable=sys.executable,
        arguments=("-c", bootstrap),
        startup_timeout_seconds=5.0,
        session_timeout_seconds=3.0,
        max_messages=16,
    )


def exchange(child, kind: str, request_id: str, payload: dict) -> SessionMessage:
    """Exchange one request/response pair over the authenticated socket."""
    child.session.send(SessionMessage(kind=kind, request_id=request_id, payload=payload))
    response = child.session.receive()
    assert response.request_id == request_id
    return response


@pytest.mark.parametrize("path", ["python", "relative/python", "", "/tmp/../bin/python", "/bin/python\x00evil"])
def test_rejects_unsafe_executable_paths(path: str) -> None:
    with pytest.raises(ValueError):
        ChildLaunchConfig(executable=path)


@pytest.mark.parametrize("arguments", [["-c"], ("ok", "bad\x00argument"), (42,)])
def test_rejects_invalid_arguments(arguments: object) -> None:
    with pytest.raises(ValueError):
        ChildLaunchConfig(executable="/usr/bin/python3", arguments=arguments)


@pytest.mark.parametrize("field,value", [
    ("startup_timeout_seconds", 0),
    ("startup_timeout_seconds", 31),
    ("startup_timeout_seconds", True),
    ("session_timeout_seconds", 0),
    ("session_timeout_seconds", 31),
    ("max_messages", 0),
    ("max_messages", 129),
    ("max_messages", True),
])
def test_rejects_invalid_resource_limits(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        ChildLaunchConfig(executable="/usr/bin/python3", **{field: value})


def test_rejects_non_config_input() -> None:
    with pytest.raises(TypeError):
        launch_child("/usr/bin/python3")  # type: ignore[arg-type]


def test_authenticates_actual_child_pid_and_existing_uid() -> None:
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
    child = launch_child(config_for(CONNECT_HELPER))
    child.close()
    child.close()
    assert child.closed
    with pytest.raises(ChildLaunchError):
        child.__enter__()


def test_child_exit_before_connect_fails_closed() -> None:
    with pytest.raises(ChildLaunchError):
        launch_child(config_for(EXIT_HELPER))


def test_child_that_never_connects_times_out() -> None:
    start = time.monotonic()
    with pytest.raises(ChildLaunchError):
        launch_child(config_for(SLEEP_HELPER, startup=0.15))
    assert time.monotonic() - start < 4


def test_missing_executable_fails_closed() -> None:
    with pytest.raises(ChildLaunchError):
        launch_child(ChildLaunchConfig(executable="/definitely/not/an/envsight/helper"))


def test_authenticated_child_does_not_gain_privileges() -> None:
    with launch_child(config_for(CONNECT_HELPER)) as child:
        peer = child.session.peer_identity
        assert peer is not None
        assert peer.uid == os.getuid()
        assert peer.gid == os.getgid()
        # SO_PEERCRED intentionally does not attest the effective UID.
        assert not hasattr(peer, "euid")


def test_message_budget_is_propagated_to_session() -> None:
    with launch_child(config_for(CONNECT_HELPER, messages=1)) as child:
        child.session.send(SessionMessage(kind="hello", request_id="one", payload={}))
        assert child.session.messages_exchanged == 1
        with pytest.raises(Exception):
            child.session.send(SessionMessage(kind="hello", request_id="two", payload={}))
        assert child.session.state == SessionState.CLOSED


def test_process_group_stop_is_idempotent_for_exited_process() -> None:
    import subprocess
    proc = subprocess.Popen(
        [sys.executable, "-c", EXIT_HELPER],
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

        hello = exchange(child, "hello", "hello-1", {})
        assert hello.kind == "hello"
        assert hello.payload["protocol_version"] == 1
        assert hello.payload["operations"] == ["process_security_status"]

        identity = exchange(child, "identity", "identity-1", {})
        assert identity.kind == "identity"
        assert identity.payload["pid"] == child.pid
        assert identity.payload["uid"] == os.getuid()
        assert identity.payload["euid"] == os.geteuid()
        assert identity.payload["gid"] == os.getgid()
        assert identity.payload["egid"] == os.getegid()
        assert identity.payload["identity_source"] == "child_os_process_apis_unverified_by_parent"

        collected = exchange(
            child, "collection_request", "collection-1",
            {"operation": "process_security_status"},
        )
        assert collected.kind == "collection_result"
        assert collected.payload["operation"] == "process_security_status"
        assert collected.payload["source"] == "/proc/self/status"
        assert collected.payload["collector_pid"] == child.pid
        fields = collected.payload["fields"]
        assert fields["Pid"] == str(child.pid)
        assert "CapEff" in fields
        assert "NoNewPrivs" in fields
        assert "Seccomp" in fields

        closed = exchange(child, "close", "close-1", {})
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
            child, "collection_request", "denied-1",
            {"operation": "arbitrary_command"},
        )
        assert response.kind == "error"
        assert response.payload == {"code": "operation_not_allowed"}
        # A rejected request must not prevent a later allowed inspection.
        allowed = exchange(
            child, "collection_request", "allowed-1",
            {"operation": "process_security_status"},
        )
        assert allowed.kind == "collection_result"
        assert allowed.payload["collector_pid"] == child.pid
        assert exchange(child, "close", "close-2", {}).kind == "close"


def test_real_helper_rejects_malformed_collection_payload() -> None:
    """Extra payload keys must not expand the helper's fixed interface."""
    with launch_child(real_helper_config()) as child:
        response = exchange(
            child, "collection_request", "malformed-1",
            {"operation": "process_security_status", "path": "/etc/shadow"},
        )
        assert response.kind == "error"
        assert response.payload == {"code": "operation_not_allowed"}
        assert exchange(child, "close", "close-3", {}).kind == "close"
