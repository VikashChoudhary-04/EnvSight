"""EnvSight — bounded Linux privileged-session protocol foundation.

This module does not elevate privileges or launch commands. It provides a
strict, standard-library-only transport for a future explicitly authorized
child-session launcher. A claimed identity in a message is never accepted as
proof of privilege; Linux kernel peer credentials are required.

A peer credential check proves the socket peer's process identity at the
instant of inspection. It does not, by itself, prove that a subsequent
collector ran in that process. Future collection must remain bound to the
same authenticated session and independently attest execution provenance.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 65_536
MAX_SESSION_MESSAGES = 128
DEFAULT_TIMEOUT_SECONDS = 5.0
_ALLOWED_MESSAGE_TYPES = frozenset({
    "hello", "identity", "collection_request", "collection_result", "error", "close"
})


class SessionError(Exception):
    """Base class for protocol or session failures."""


class SessionProtocolError(SessionError):
    """A message violates the session protocol."""


class SessionIdentityError(SessionError):
    """The session peer's kernel identity cannot be trusted."""


class SessionClosedError(SessionError):
    """An operation was requested after session closure."""


class SessionState(str, Enum):
    NEW = "new"
    PEER_VERIFIED = "peer_verified"
    CLOSED = "closed"


@dataclass(frozen=True, slots=True)
class PeerIdentity:
    """Kernel-reported credentials for the connected Unix socket peer.

    Linux SO_PEERCRED returns PID, real UID and real GID. It does NOT report
    effective UID. Accordingly this object must not be treated as proof of
    effective root identity or of privilege used for a collection operation.
    """

    pid: int
    uid: int
    gid: int
    verification_method: str = "linux_so_peercred"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.pid, int) or isinstance(self.pid, bool)
            or self.pid <= 0
            or not isinstance(self.uid, int) or isinstance(self.uid, bool)
            or self.uid < 0
            or not isinstance(self.gid, int) or isinstance(self.gid, bool)
            or self.gid < 0
        ):
            raise ValueError("Invalid kernel peer credentials.")


@dataclass(frozen=True, slots=True)
class SessionMessage:
    """One validated, bounded protocol message."""

    kind: str
    request_id: str
    payload: Mapping[str, Any]
    version: int = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        if self.version != PROTOCOL_VERSION or isinstance(self.version, bool):
            raise SessionProtocolError("Unsupported protocol version.")
        if self.kind not in _ALLOWED_MESSAGE_TYPES:
            raise SessionProtocolError("Unsupported message type.")
        if (
            not isinstance(self.request_id, str)
            or not 1 <= len(self.request_id) <= 128
            or not self.request_id.isascii()
            or not all(char.isalnum() or char in "-_" for char in self.request_id)
        ):
            raise SessionProtocolError("Invalid request identifier.")
        if not isinstance(self.payload, dict):
            raise SessionProtocolError("Message payload must be a JSON object.")
        # Enforce JSON-compatible, finite, non-recursive data at the boundary.
        _encode_message(self)


def _encode_message(message: SessionMessage) -> bytes:
    try:
        encoded = json.dumps(
            {"version": message.version, "kind": message.kind,
             "request_id": message.request_id, "payload": message.payload},
            allow_nan=False, ensure_ascii=True, separators=(",", ":"),
            sort_keys=True,
        ).encode("ascii")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise SessionProtocolError("Message contains invalid JSON data.") from exc
    if len(encoded) > MAX_MESSAGE_BYTES:
        raise SessionProtocolError("Message exceeds the size limit.")
    return encoded


def _decode_message(data: bytes) -> SessionMessage:
    if not data or len(data) > MAX_MESSAGE_BYTES:
        raise SessionProtocolError("Invalid message length.")
    try:
        obj = json.loads(data.decode("utf-8"), parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise SessionProtocolError("Invalid JSON message.") from exc
    if not isinstance(obj, dict) or set(obj) != {"version", "kind", "request_id", "payload"}:
        raise SessionProtocolError("Unexpected message fields.")
    message = SessionMessage(
        version=obj["version"], kind=obj["kind"],
        request_id=obj["request_id"], payload=obj["payload"],
    )
    if _encode_message(message) != data:
        # Require canonical encoding to avoid multiple wire representations.
        raise SessionProtocolError("Noncanonical message encoding.")
    return message


def inspect_linux_peer(sock: socket.socket) -> PeerIdentity:
    """Read kernel-issued peer credentials; fail closed on other platforms."""
    if not hasattr(socket, "SO_PEERCRED") or sock.family != socket.AF_UNIX:
        raise SessionIdentityError("Linux Unix-socket peer credentials are required.")
    try:
        raw = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        pid, uid, gid = struct.unpack("3i", raw)
        return PeerIdentity(pid=pid, uid=uid, gid=gid)
    except (OSError, ValueError, struct.error) as exc:
        raise SessionIdentityError("Could not verify kernel peer credentials.") from exc


class PrivilegedSession:
    """Bounded protocol transport for a previously established Unix socket.

    The caller owns the authorization and child-launch decision. This class
    does not spawn a process, authenticate an authorization grant, or perform
    privileged reads. The caller must supply the exact expected child PID.
    A new session must be created for each launched child; reconnecting or
    replacing the socket after verification is unsupported.
    """

    def __init__(
        self,
        sock: socket.socket,
        *,
        expected_peer_pid: int,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_messages: int = MAX_SESSION_MESSAGES,
    ) -> None:
        if not isinstance(sock, socket.socket) or sock.family != socket.AF_UNIX:
            raise ValueError("A Unix-domain socket is required.")
        if (not isinstance(expected_peer_pid, int) or isinstance(expected_peer_pid, bool)
                or expected_peer_pid <= 0):
            raise ValueError("An exact expected peer PID is required.")
        if (not isinstance(timeout_seconds, (int, float))
                or isinstance(timeout_seconds, bool)
                or not 0 < timeout_seconds <= 30):
            raise ValueError("Invalid session timeout.")
        if (not isinstance(max_messages, int) or isinstance(max_messages, bool)
                or not 1 <= max_messages <= MAX_SESSION_MESSAGES):
            raise ValueError("Invalid message budget.")
        self._sock = sock
        self._expected_peer_pid = expected_peer_pid
        self._timeout = float(timeout_seconds)
        self._max_messages = max_messages
        self._messages = 0
        self._state = SessionState.NEW
        self._peer: PeerIdentity | None = None
        self._lock = threading.RLock()

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def peer_identity(self) -> PeerIdentity | None:
        return self._peer

    @property
    def messages_exchanged(self) -> int:
        return self._messages

    def verify_peer(self) -> PeerIdentity:
        """Match kernel-reported peer PID against the launched child PID."""
        with self._lock:
            self._ensure_open()
            peer = inspect_linux_peer(self._sock)
            if peer.pid != self._expected_peer_pid:
                self.close()
                raise SessionIdentityError("Socket peer PID differs from the expected child.")
            if self._peer is not None and peer != self._peer:
                self.close()
                raise SessionIdentityError("Socket peer identity changed.")
            self._peer = peer
            self._state = SessionState.PEER_VERIFIED
            return peer

    def send(self, message: SessionMessage) -> None:
        with self._lock:
            self._check_ready()
            encoded = _encode_message(message)
            self._reserve_message()
            deadline = time.monotonic() + self._timeout
            try:
                self._write_all(struct.pack("!I", len(encoded)) + encoded, deadline)
            except (OSError, TimeoutError, SessionError) as exc:
                self.close()
                raise SessionProtocolError("Failed to send bounded message.") from exc

    def receive(self) -> SessionMessage:
        with self._lock:
            self._check_ready()
            self._reserve_message()
            deadline = time.monotonic() + self._timeout
            try:
                header = self._read_exact(4, deadline)
                (size,) = struct.unpack("!I", header)
                if not 0 < size <= MAX_MESSAGE_BYTES:
                    raise SessionProtocolError("Invalid incoming frame length.")
                return _decode_message(self._read_exact(size, deadline))
            except (OSError, TimeoutError, SessionError) as exc:
                self.close()
                raise SessionProtocolError("Failed to receive valid bounded message.") from exc

    def _write_all(self, data: bytes, deadline: float) -> None:
        view = memoryview(data)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Session send deadline exceeded.")
            self._sock.settimeout(remaining)
            count = self._sock.send(view)
            if count <= 0:
                raise SessionProtocolError("Peer closed during send.")
            view = view[count:]

    def _read_exact(self, count: int, deadline: float) -> bytes:
        chunks = bytearray()
        while len(chunks) < count:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Session receive deadline exceeded.")
            self._sock.settimeout(remaining)
            chunk = self._sock.recv(count - len(chunks))
            if not chunk:
                raise SessionProtocolError("Peer closed during receive.")
            chunks.extend(chunk)
        return bytes(chunks)

    def _reserve_message(self) -> None:
        if self._messages >= self._max_messages:
            self.close()
            raise SessionProtocolError("Session message budget exhausted.")
        self._messages += 1

    def _ensure_open(self) -> None:
        if self._state == SessionState.CLOSED:
            raise SessionClosedError("Session is closed.")

    def _check_ready(self) -> None:
        self._ensure_open()
        if self._state != SessionState.PEER_VERIFIED:
            raise SessionIdentityError("Verify the kernel peer before exchanging messages.")
        self.verify_peer()

    def close(self) -> None:
        with self._lock:
            if self._state != SessionState.CLOSED:
                self._state = SessionState.CLOSED
                try:
                    self._sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self._sock.close()
                except OSError:
                    pass

    def __enter__(self) -> "PrivilegedSession":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
