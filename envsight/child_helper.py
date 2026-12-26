"""EnvSight — fixed, authenticated Linux child-side session helper.

Connect to a parent-created Unix-domain socket after exec and serve
a bounded set of predefined, read-only inspection requests.

Security boundaries:

- This helper never invokes sudo or changes its own credentials.
- The session socket peer is authenticated with Linux SO_PEERCRED.
- Ordinary sessions require the socket peer to be the immediate parent.
- An explicitly supplied parent PID supports a separately reviewed
  process hierarchy where sudo may introduce an intermediate process.
- An explicit parent PID is not, by itself, authorization or proof of
  the helper's provenance.
- The parent must independently authenticate the helper's actual PID.
- The parent must independently verify effective UID and execution
  provenance before trusting privileged collection results.
- No arbitrary commands, filesystem paths, or operations are accepted.
- Protocol messages are bounded and use the existing strict codec.
- Identity messages remain informational, not security attestations.
- Failure closes the connection without attempting recovery or elevation.

The future privileged launcher must bind the expected parent PID to the
exact command inspected by sudo policy and must independently validate
the resulting helper process. This module alone cannot establish that
the helper originated from the authorized sudo invocation.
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
    PROTOCOL_VERSION,
    SessionMessage,
    SessionProtocolError,
    _decode_message,
    _encode_message,
    inspect_linux_peer,
)


_TIMEOUT = 5.0
_MAX_REQUESTS = 32
_MAX_FILE_BYTES = 16_384

_FIELDS = frozenset(
    {
        "Name",
        "State",
        "Pid",
        "PPid",
        "Uid",
        "Gid",
        "Groups",
        "NoNewPrivs",
        "Seccomp",
        "Seccomp_filters",
        "CapInh",
        "CapPrm",
        "CapEff",
        "CapBnd",
        "CapAmb",
    }
)

_OPERATIONS = frozenset(
    {
        "process_security_status",
    }
)


class ChildHelperError(Exception):
    """The helper cannot safely continue its authenticated session."""


def _read_exact(
    sock: socket.socket,
    size: int,
    deadline: float,
) -> bytes:
    """Read an exact number of bytes within a fixed deadline."""

    data = bytearray()

    while len(data) < size:
        remaining = deadline - time.monotonic()

        if remaining <= 0:
            raise ChildHelperError(
                "Receive deadline exceeded."
            )

        sock.settimeout(remaining)

        part = sock.recv(size - len(data))

        if not part:
            raise ChildHelperError(
                "Session peer disconnected."
            )

        data.extend(part)

    return bytes(data)


def _receive(sock: socket.socket) -> SessionMessage:
    """Receive one bounded, strictly decoded protocol message."""

    deadline = time.monotonic() + _TIMEOUT

    header = _read_exact(
        sock,
        4,
        deadline,
    )

    (size,) = struct.unpack("!I", header)

    if not 0 < size <= MAX_MESSAGE_BYTES:
        raise ChildHelperError(
            "Invalid message size."
        )

    return _decode_message(
        _read_exact(
            sock,
            size,
            deadline,
        )
    )


def _send(
    sock: socket.socket,
    message: SessionMessage,
) -> None:
    """Send one bounded protocol message within a fixed deadline."""

    encoded = _encode_message(message)

    frame = (
        struct.pack("!I", len(encoded))
        + encoded
    )

    deadline = time.monotonic() + _TIMEOUT
    offset = 0

    while offset < len(frame):
        remaining = deadline - time.monotonic()

        if remaining <= 0:
            raise ChildHelperError(
                "Send deadline exceeded."
            )

        sock.settimeout(remaining)

        count = sock.send(frame[offset:])

        if count <= 0:
            raise ChildHelperError(
                "Session peer disconnected."
            )

        offset += count


def _identity() -> dict[str, Any]:
    """Report local process identity without claiming attestation."""

    return {
        "pid": os.getpid(),
        "uid": os.getuid(),
        "euid": os.geteuid(),
        "gid": os.getgid(),
        "egid": os.getegid(),
        "groups": sorted(os.getgroups()),
        "identity_source": (
            "child_os_process_apis_unverified_by_parent"
        ),
    }


def _collect_process_security_status() -> dict[str, Any]:
    """Read fixed, reviewed fields from the helper's procfs status."""

    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )

    fd = os.open(
        "/proc/self/status",
        flags,
    )

    try:
        raw = os.read(
            fd,
            _MAX_FILE_BYTES + 1,
        )
    finally:
        os.close(fd)

    if not raw or len(raw) > _MAX_FILE_BYTES:
        raise ChildHelperError(
            "Process status is empty or exceeds the inspection limit."
        )

    text = raw.decode(
        "ascii",
        errors="strict",
    )

    result: dict[str, str] = {}

    for line in text.splitlines():
        if ":" not in line:
            continue

        name, value = line.split(":", 1)

        if name not in _FIELDS:
            continue

        if name in result or len(value) > 256:
            raise ChildHelperError(
                "Malformed process status field."
            )

        result[name] = value.strip()

    required_fields = {
        "Pid",
        "Uid",
        "Gid",
        "CapEff",
        "NoNewPrivs",
        "Seccomp",
    }

    if not required_fields.issubset(result):
        raise ChildHelperError(
            "Required process status fields are missing."
        )

    if result["Pid"] != str(os.getpid()):
        raise ChildHelperError(
            "Process status PID mismatch."
        )

    return {
        "operation": "process_security_status",
        "fields": result,
        "source": "/proc/self/status",
        "collector_pid": os.getpid(),
    }


def _handle(
    message: SessionMessage,
) -> tuple[SessionMessage, bool]:
    """Handle only predefined, bounded protocol operations."""

    if message.kind == "hello" and message.payload == {}:
        return (
            SessionMessage(
                "hello",
                message.request_id,
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "operations": sorted(_OPERATIONS),
                },
            ),
            False,
        )

    if message.kind == "identity" and message.payload == {}:
        return (
            SessionMessage(
                "identity",
                message.request_id,
                _identity(),
            ),
            False,
        )

    if message.kind == "collection_request":
        operation = message.payload.get("operation")

        if (
            set(message.payload) != {"operation"}
            or not isinstance(operation, str)
            or operation not in _OPERATIONS
        ):
            return (
                SessionMessage(
                    "error",
                    message.request_id,
                    {"code": "operation_not_allowed"},
                ),
                False,
            )

        try:
            result = _collect_process_security_status()

        except (
            OSError,
            UnicodeError,
            ChildHelperError,
        ):
            return (
                SessionMessage(
                    "error",
                    message.request_id,
                    {"code": "collection_unavailable"},
                ),
                False,
            )

        return (
            SessionMessage(
                "collection_result",
                message.request_id,
                result,
            ),
            False,
        )

    if message.kind == "close" and message.payload == {}:
        return (
            SessionMessage(
                "close",
                message.request_id,
                {},
            ),
            True,
        )

    return (
        SessionMessage(
            "error",
            message.request_id,
            {"code": "invalid_request"},
        ),
        False,
    )


def _valid_parent_pid(value: int | None) -> bool:
    """Validate a supplied expected parent PID without coercion."""

    return (
        type(value) is int
        and value > 1
    )


def serve(
    socket_path: str,
    *,
    expected_parent_pid: int | None = None,
) -> int:
    """Serve a session authenticated against the expected socket owner.

    By default, the expected socket owner must be the immediate parent.

    An explicit expected_parent_pid permits a future reviewed launcher
    to authenticate its socket ownership across a sudo process hierarchy.

    The explicit PID must be part of the exact authorized command.
    It must never be inferred from untrusted discovery evidence.

    Checking the socket owner does not establish the helper's origin,
    effective UID, or authorization. Those checks belong to the parent.
    """

    if (
        not isinstance(socket_path, str)
        or not socket_path.startswith("/")
        or "\x00" in socket_path
        or len(os.fsencode(socket_path)) > 107
    ):
        return 1

    if expected_parent_pid is not None and not _valid_parent_pid(
        expected_parent_pid
    ):
        return 1

    if not hasattr(socket, "SO_PEERCRED"):
        return 1

    initial_parent_pid = os.getppid()

    if initial_parent_pid <= 1:
        return 1

    expected_socket_peer_pid = (
        initial_parent_pid
        if expected_parent_pid is None
        else expected_parent_pid
    )

    try:
        with socket.socket(
            socket.AF_UNIX,
            socket.SOCK_STREAM,
        ) as sock:
            sock.settimeout(_TIMEOUT)
            sock.connect(socket_path)

            peer = inspect_linux_peer(sock)

            # Kernel-issued socket credentials must identify the
            # explicitly expected socket owner.
            if peer.pid != expected_socket_peer_pid:
                return 1

            for _ in range(_MAX_REQUESTS):
                # Preserve the existing strict immediate-parent
                # relationship for ordinary non-elevating sessions.
                if expected_parent_pid is None:
                    if os.getppid() != initial_parent_pid:
                        return 1

                # An explicit parent PID may differ from the helper's
                # immediate parent when sudo uses a monitor process.
                # Socket peer identity must nevertheless remain fixed.
                if inspect_linux_peer(sock) != peer:
                    return 1

                request = _receive(sock)

                response, should_close = _handle(request)

                _send(sock, response)

                if should_close:
                    return 0

            return 1

    except (
        OSError,
        ValueError,
        SessionProtocolError,
        ChildHelperError,
    ):
        return 1


def main(argv: list[str] | None = None) -> int:
    """Parse fixed helper arguments and begin the bounded session."""

    parser = argparse.ArgumentParser(
        prog="envsight-child-helper",
    )

    parser.add_argument(
        "--envsight-session-socket",
        required=True,
    )

    parser.add_argument(
        "--envsight-parent-pid",
        type=int,
        default=None,
        help=(
            "Expected PID of the parent-owned session socket. "
            "For reviewed launch integrations only."
        ),
    )

    args = parser.parse_args(argv)

    return serve(
        args.envsight_session_socket,
        expected_parent_pid=args.envsight_parent_pid,
    )


if __name__ == "__main__":
    sys.exit(main())
