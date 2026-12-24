"""Security regression tests for the fixed, non-elevating EnvSight child helper.

Tests use only existing process permissions, loopback Unix sockets, and
mocked procfs readers. They never invoke a privilege transition.
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import struct
import sys
from unittest.mock import patch

import pytest

from envsight import child_helper as helper
from envsight.child_launcher import ChildLaunchConfig, launch_child
from envsight.privileged_session import SessionMessage, SessionProtocolError


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(socket, "SO_PEERCRED"),
    reason="Child helper requires Linux kernel Unix-socket peer credentials.",
)


def message(kind: str, payload: dict | None = None, request_id: str = "test") -> SessionMessage:
    return SessionMessage(kind=kind, request_id=request_id, payload={} if payload is None else payload)


@pytest.mark.parametrize("kind,expected", [
    ("hello", "hello"), ("identity", "identity"), ("close", "close")
])
def test_valid_control_messages(kind: str, expected: str) -> None:
    response, should_close = helper._handle(message(kind))
    assert response.kind == expected
    assert response.request_id == "test"
    assert should_close is (kind == "close")


def test_hello_advertises_only_fixed_operation() -> None:
    response, _ = helper._handle(message("hello"))
    assert response.payload["protocol_version"] == 1
    assert response.payload["operations"] == ["process_security_status"]


def test_identity_reports_current_kernel_process_apis_without_attestation() -> None:
    response, _ = helper._handle(message("identity"))
    assert response.payload["pid"] == os.getpid()
    assert response.payload["uid"] == os.getuid()
    assert response.payload["euid"] == os.geteuid()
    assert response.payload["gid"] == os.getgid()
    assert response.payload["egid"] == os.getegid()
    assert response.payload["groups"] == sorted(os.getgroups())
    assert "unverified_by_parent" in response.payload["identity_source"]


@pytest.mark.parametrize("kind,payload", [
    ("hello", {"unexpected": 1}),
    ("identity", {"unexpected": 1}),
    ("close", {"unexpected": 1}),
    ("error", {}),
    ("collection_result", {}),
])
def test_rejects_unexpected_message_shapes(kind: str, payload: dict) -> None:
    response, should_close = helper._handle(message(kind, payload))
    assert response.kind == "error"
    assert response.payload["code"] == "invalid_request"
    assert not should_close


@pytest.mark.parametrize("payload", [
    {}, {"operation": ""}, {"operation": "read_file"},
    {"operation": "process_security_status", "path": "/etc/shadow"},
    {"operation": 1}, {"operation": None},
    {"operation": "process_security_status;id"},
])
def test_rejects_non_allowlisted_collection_requests(payload: dict) -> None:
    response, should_close = helper._handle(message("collection_request", payload))
    assert response.kind == "error"
    assert response.payload["code"] == "operation_not_allowed"
    assert not should_close


def test_valid_collection_dispatches_only_fixed_reader() -> None:
    expected = {"operation": "process_security_status", "fields": {"Pid": "1"}, "source": "/proc/self/status", "collector_pid": 1}
    with patch.object(helper, "_collect_process_security_status", return_value=expected) as reader:
        response, should_close = helper._handle(message("collection_request", {"operation": "process_security_status"}))
    reader.assert_called_once_with()
    assert response.kind == "collection_result"
    assert response.payload == expected
    assert not should_close


@pytest.mark.parametrize("error", [OSError("denied"), UnicodeError("bad"), helper.ChildHelperError("bad")])
def test_collection_failure_returns_generic_error(error: Exception) -> None:
    with patch.object(helper, "_collect_process_security_status", side_effect=error):
        response, should_close = helper._handle(message("collection_request", {"operation": "process_security_status"}))
    assert response.kind == "error"
    assert response.payload == {"code": "collection_unavailable"}
    assert not should_close


def test_procfs_collection_reads_self_status_only() -> None:
    result = helper._collect_process_security_status()
    assert result["operation"] == "process_security_status"
    assert result["source"] == "/proc/self/status"
    assert result["collector_pid"] == os.getpid()
    assert result["fields"]["Pid"] == str(os.getpid())
    assert {"Uid", "Gid", "CapEff", "NoNewPrivs", "Seccomp"} <= result["fields"].keys()
    assert set(result["fields"]) <= helper._FIELDS


def test_procfs_reader_rejects_oversized_content() -> None:
    with patch.object(helper.os, "open", return_value=123), patch.object(helper.os, "read", return_value=b"x" * (helper._MAX_FILE_BYTES + 1)), patch.object(helper.os, "close"):
        with pytest.raises(helper.ChildHelperError, match="limit"):
            helper._collect_process_security_status()


def test_procfs_reader_rejects_pid_mismatch() -> None:
    content = b"Pid:\t999999\nUid:\t1\nGid:\t1\nCapEff:\t0\nNoNewPrivs:\t0\nSeccomp:\t0\n"
    with patch.object(helper.os, "open", return_value=123), patch.object(helper.os, "read", return_value=content), patch.object(helper.os, "close"):
        with pytest.raises(helper.ChildHelperError, match="PID mismatch"):
            helper._collect_process_security_status()


def test_procfs_reader_rejects_duplicate_field() -> None:
    content = f"Pid: {os.getpid()}\nPid: {os.getpid()}\nUid: 1\nGid: 1\nCapEff: 0\nNoNewPrivs: 0\nSeccomp: 0\n".encode()
    with patch.object(helper.os, "open", return_value=123), patch.object(helper.os, "read", return_value=content), patch.object(helper.os, "close"):
        with pytest.raises(helper.ChildHelperError, match="Malformed"):
            helper._collect_process_security_status()


def test_procfs_reader_rejects_missing_required_field() -> None:
    content = f"Pid: {os.getpid()}\nUid: 1\nGid: 1\nNoNewPrivs: 0\nSeccomp: 0\n".encode()
    with patch.object(helper.os, "open", return_value=123), patch.object(helper.os, "read", return_value=content), patch.object(helper.os, "close"):
        with pytest.raises(helper.ChildHelperError, match="missing"):
            helper._collect_process_security_status()


def test_procfs_reader_rejects_non_ascii() -> None:
    with patch.object(helper.os, "open", return_value=123), patch.object(helper.os, "read", return_value=b"\xff"), patch.object(helper.os, "close"):
        with pytest.raises(UnicodeError):
            helper._collect_process_security_status()


def test_procfs_reader_closes_descriptor_after_read_failure() -> None:
    with patch.object(helper.os, "open", return_value=123), patch.object(helper.os, "read", side_effect=OSError("denied")), patch.object(helper.os, "close") as close:
        with pytest.raises(OSError):
            helper._collect_process_security_status()
    close.assert_called_once_with(123)


@pytest.mark.parametrize("socket_path", ["", "relative.sock", "/tmp/bad\x00sock", "/" + "a" * 108])
def test_serve_rejects_unsafe_socket_paths(socket_path: str) -> None:
    assert helper.serve(socket_path) == 1


def test_serve_rejects_missing_socket() -> None:
    assert helper.serve("/tmp/envsight-test-definitely-not-existing-93001.sock") == 1


def test_frame_roundtrip_over_unix_socket() -> None:
    left, right = socket.socketpair()
    try:
        outgoing = message("hello", request_id="frame-1")
        helper._send(left, outgoing)
        incoming = helper._receive(right)
        assert incoming == outgoing
    finally:
        left.close()
        right.close()


def test_frame_rejects_invalid_size() -> None:
    left, right = socket.socketpair()
    try:
        left.sendall(struct.pack("!I", helper.MAX_MESSAGE_BYTES + 1))
        with pytest.raises(helper.ChildHelperError, match="size"):
            helper._receive(right)
    finally:
        left.close()
        right.close()


def test_frame_rejects_disconnect() -> None:
    left, right = socket.socketpair()
    left.close()
    try:
        with pytest.raises(helper.ChildHelperError, match="disconnected"):
            helper._receive(right)
    finally:
        right.close()


def test_frame_rejects_noncanonical_message() -> None:
    left, right = socket.socketpair()
    try:
        payload = b'{"kind":"hello","request_id":"x","payload":{},"version":1}'
        left.sendall(struct.pack("!I", len(payload)) + payload)
        with pytest.raises(SessionProtocolError, match="Noncanonical"):
            helper._receive(right)
    finally:
        left.close()
        right.close()


def test_actual_child_helper_roundtrip_and_clean_shutdown() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    bootstrap = (
        "import runpy,sys; "
        f"sys.path.insert(0, {repo_root!r}); "
        "runpy.run_module('envsight.child_helper', run_name='__main__')"
    )
    config = ChildLaunchConfig(
        executable=sys.executable,
        arguments=("-I", "-c", bootstrap),
        startup_timeout_seconds=5,
        session_timeout_seconds=2,
        max_messages=12,
    )
    with launch_child(config) as child:
        assert child.session.peer_identity is not None
        assert child.session.peer_identity.pid == child.pid
        child.session.send(message("hello", request_id="hello-1"))
        hello = child.session.receive()
        assert hello.kind == "hello"
        assert hello.request_id == "hello-1"
        child.session.send(message("identity", request_id="identity-1"))
        identity = child.session.receive()
        assert identity.kind == "identity"
        assert identity.payload["pid"] == child.pid
        assert identity.payload["uid"] == os.getuid()
        assert identity.payload["euid"] == os.geteuid()
        child.session.send(message("collection_request", {"operation": "process_security_status"}, "collect-1"))
        collection = child.session.receive()
        assert collection.kind == "collection_result"
        assert collection.payload["collector_pid"] == child.pid
        assert collection.payload["fields"]["Pid"] == str(child.pid)
        child.session.send(message("close", request_id="close-1"))
        closed = child.session.receive()
        assert closed.kind == "close"
    assert child.closed
    assert not os.path.exists(child._directory)
