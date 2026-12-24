"""Independent, bounded Linux identity checks for an authenticated child.

This module does not elevate privileges or certify a collection result. It
cross-checks an authenticated Unix-socket peer against kernel procfs records.
Checks are point-in-time: a future collection coordinator must verify before
and after each request and bind results to the same live session.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .privileged_session import PrivilegedSession, SessionIdentityError

_MAX_STATUS_BYTES = 65536
_MAX_STAT_BYTES = 8192
_DECIMAL = re.compile(r"[0-9]+\Z")


class ChildIdentityError(Exception):
    """The child's kernel identity could not be independently established."""


@dataclass(frozen=True, slots=True)
class VerifiedChildIdentity:
    """Point-in-time kernel identity, not authorization or collection proof."""

    pid: int
    uid: int
    euid: int
    suid: int
    fsuid: int
    gid: int
    egid: int
    sgid: int
    fsgid: int
    start_time_ticks: int
    verification_method: str = "linux_peercred_procfs_status_stat"

    @property
    def effective_root(self) -> bool:
        return self.euid == 0


def _read_proc_file(pid: int, name: str, limit: int) -> bytes:
    path = f"/proc/{pid}/{name}"
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        data = os.read(fd, limit + 1)
    finally:
        os.close(fd)
    if not data or len(data) > limit:
        raise ChildIdentityError("Kernel process record is empty or oversized.")
    return data


def _parse_stat_start_time(data: bytes, pid: int) -> int:
    """Parse field 22 after the parenthesized comm, which may contain spaces."""
    try:
        text = data.decode("ascii")
        prefix = f"{pid} ("
        if not text.startswith(prefix):
            raise ValueError("PID mismatch")
        close = text.rfind(") ")
        if close < len(prefix):
            raise ValueError("Missing comm terminator")
        fields = text[close + 2 :].split()
        # fields[0] is stat field 3 (state); field 22 is index 19.
        value = fields[19]
        if not _DECIMAL.fullmatch(value):
            raise ValueError("Invalid start time")
        return int(value)
    except (UnicodeError, IndexError, ValueError) as exc:
        raise ChildIdentityError("Malformed kernel process stat record.") from exc


def _parse_status(data: bytes, pid: int) -> tuple[int, ...]:
    try:
        text = data.decode("ascii")
        values: dict[str, str] = {}
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            if key in {"Pid", "Uid", "Gid"}:
                if key in values:
                    raise ValueError("Duplicate identity field")
                values[key] = value.strip()
        if values.get("Pid") != str(pid):
            raise ValueError("PID mismatch")
        result: list[int] = []
        for key in ("Uid", "Gid"):
            parts = values[key].split()
            if len(parts) != 4 or any(not _DECIMAL.fullmatch(p) for p in parts):
                raise ValueError("Malformed credentials")
            result.extend(int(p) for p in parts)
        return tuple(result)
    except (UnicodeError, KeyError, ValueError) as exc:
        raise ChildIdentityError("Malformed kernel process status record.") from exc


def verify_child_identity(session: PrivilegedSession, *, expected_pid: int) -> VerifiedChildIdentity:
    """Cross-check a connected child against Linux kernel identity records.

    The same socket must already be authenticated by PrivilegedSession. The
    process start-time is sampled around status to detect common PID reuse and
    exit races. A live peer recheck closes the verification window. A future
    coordinator must repeat these checks around actual collection requests.
    """
    if not isinstance(session, PrivilegedSession):
        raise TypeError("An authenticated PrivilegedSession is required.")
    if type(expected_pid) is not int or expected_pid <= 0:
        raise ValueError("An exact positive child PID is required.")
    try:
        first_peer = session.verify_peer()
        if first_peer.pid != expected_pid:
            raise ChildIdentityError("Authenticated peer PID mismatch.")
        first_start = _parse_stat_start_time(
            _read_proc_file(expected_pid, "stat", _MAX_STAT_BYTES), expected_pid
        )
        credentials = _parse_status(
            _read_proc_file(expected_pid, "status", _MAX_STATUS_BYTES), expected_pid
        )
        second_start = _parse_stat_start_time(
            _read_proc_file(expected_pid, "stat", _MAX_STAT_BYTES), expected_pid
        )
        second_peer = session.verify_peer()
        if first_peer != second_peer or first_start != second_start:
            raise ChildIdentityError("Child identity changed during verification.")
        uid, euid, suid, fsuid, gid, egid, sgid, fsgid = credentials
        if first_peer.uid != uid or first_peer.gid != gid:
            raise ChildIdentityError("Kernel peer and procfs credentials disagree.")
        return VerifiedChildIdentity(
            pid=expected_pid, uid=uid, euid=euid, suid=suid, fsuid=fsuid,
            gid=gid, egid=egid, sgid=sgid, fsgid=fsgid,
            start_time_ticks=first_start,
        )
    except (OSError, SessionIdentityError) as exc:
        raise ChildIdentityError("Could not independently verify child identity.") from exc


def identity_still_matches(session: PrivilegedSession, identity: VerifiedChildIdentity) -> bool:
    """Return False on any identity change, missing process, or read failure."""
    if not isinstance(identity, VerifiedChildIdentity):
        return False
    try:
        return verify_child_identity(session, expected_pid=identity.pid) == identity
    except (ChildIdentityError, SessionIdentityError, OSError, ValueError):
        return False
