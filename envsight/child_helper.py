"""EnvSight — fixed, non-interactive child-side session helper.

This helper NEVER elevates privileges. It connects to the parent-created Unix
socket after exec, checks the kernel peer PID, and serves only fixed, bounded,
read-only inspections. Identity messages are informational, not attestation:
the parent must independently verify effective credentials and provenance.
"""

from __future__ import annotations

import argparse
import os
import socket
import struct
import sys
import time
from typing import Any

from .privileged_session import (
    MAX_MESSAGE_BYTES,
    MAX_SESSION_MESSAGES,
    SessionMessage,
    SessionProtocolError,
    _decode_message,
    _encode_message,
    inspect_linux_peer,
)

_TIMEOUT = 5.0
_MAX_REQUESTS = 32
_MAX_FILE_BYTES = 16_384
_FIELDS = frozenset({"Name", "State", "Pid", "PPid", "Uid", "Gid", "Groups", "NoNewPrivs", "Seccomp", "Seccomp_filters", "CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"})
_OPERATIONS = frozenset({"process_security_status"})


class ChildHelperError(Exception):
    """The helper cannot safely continue its authenticated session."""


def _read_exact(sock: socket.socket, size: int, deadline: float) -> bytes:
    data = bytearray()
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ChildHelperError("Receive deadline exceeded.")
        sock.settimeout(remaining)
        part = sock.recv(size - len(data))
        if not part:
            raise ChildHelperError("Session peer disconnected.")
        data.extend(part)
    return bytes(data)


def _receive(sock: socket.socket) -> SessionMessage:
    deadline = time.monotonic() + _TIMEOUT
    header = _read_exact(sock, 4, deadline)
    (size,) = struct.unpack("!I", header)
    if not 0 < size <= MAX_MESSAGE_BYTES:
        raise ChildHelperError("Invalid message size.")
    return _decode_message(_read_exact(sock, size, deadline))


def _send(sock: socket.socket, message: SessionMessage) -> None:
    encoded = _encode_message(message)
    frame = struct.pack("!I", len(encoded)) + encoded
    deadline = time.monotonic() + _TIMEOUT
    offset = 0
    while offset < len(frame):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ChildHelperError("Send deadline exceeded.")
        sock.settimeout(remaining)
        count = sock.send(frame[offset:])
        if count <= 0:
            raise ChildHelperError("Session peer disconnected.")
        offset += count


def _identity() -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "gid": os.getgid(),
        "egid": os.getegid(),
        "groups": sorted(os.getgroups()),
        "identity_source": "child_os_process_apis_unverified_by_parent",
    }


def _collect_process_security_status() -> dict[str, Any]:
    """Read a single fixed procfs file and return only reviewed fields."""
    fd = os.open("/proc/self/status", os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        raw = os.read(fd, _MAX_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > _MAX_FILE_BYTES:
        raise ChildHelperError("Process status exceeds the inspection limit.")
    text = raw.decode("ascii", errors="strict")
    result: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        name, value = line.split(":", 1)
        if name in _FIELDS:
            if name in result or len(value) > 256:
                raise ChildHelperError("Malformed process status field.")
            result[name] = value.strip()
    if not {"Pid", "Uid", "Gid", "CapEff", "NoNewPrivs", "Seccomp"}.issubset(result):
        raise ChildHelperError("Required process status fields are missing.")
    if result["Pid"] != str(os.getpid()):
        raise ChildHelperError("Process status PID mismatch.")
    return {"operation": "process_security_status", "fields": result, "source": "/proc/self/status", "collector_pid": os.getpid()}


def _handle(message: SessionMessage) -> tuple[SessionMessage, bool]:
    if message.kind == "hello" and message.payload == {}:
        return SessionMessage("hello", message.request_id, {"protocol_version": 1, "operations": sorted(_OPERATIONS)}), False
    if message.kind == "identity" and message.payload == {}:
        return SessionMessage("identity", message.request_id, _identity()), False
    if message.kind == "collection_request":
        if (set(message.payload) != {"operation"}
                or not isinstance(message.payload.get("operation"), str)
                or message.payload["operation"] not in _OPERATIONS):
            return SessionMessage("error", message.request_id, {"code": "operation_not_allowed"}), False
        try:
            result = _collect_process_security_status()
        except (OSError, UnicodeError, ChildHelperError):
            return SessionMessage("error", message.request_id, {"code": "collection_unavailable"}), False
        return SessionMessage("collection_result", message.request_id, result), False
    if message.kind == "close" and message.payload == {}:
        return SessionMessage("close", message.request_id, {}), True
    return SessionMessage("error", message.request_id, {"code": "invalid_request"}), False


def serve(socket_path: str) -> int:
    """Connect post-exec to the immediate parent; serve a bounded request set."""
    if not isinstance(socket_path, str) or not socket_path.startswith("/") or "\x00" in socket_path or len(socket_path.encode()) > 107:
        return 1
    parent_pid = os.getppid()
    if parent_pid <= 1 or not hasattr(socket, "SO_PEERCRED"):
        return 1
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(_TIMEOUT)
            sock.connect(socket_path)
            peer = inspect_linux_peer(sock)
            if peer.pid != parent_pid:
                return 1
            for _ in range(_MAX_REQUESTS):
                if os.getppid() != parent_pid or inspect_linux_peer(sock) != peer:
                    return 1
                request = _receive(sock)
                response, close = _handle(request)
                _send(sock, response)
                if close:
                    return 0
            return 1
    except (OSError, ValueError, SessionProtocolError, ChildHelperError):
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="envsight-child-helper")
    parser.add_argument("--envsight-session-socket", required=True)
    args = parser.parse_args(argv)
    return serve(args.envsight_session_socket)


if __name__ == "__main__":
    sys.exit(main())
