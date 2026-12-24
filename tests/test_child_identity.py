"""Regression tests for Linux child identity verification.

All credentials are either those of the current test process or synthetic
procfs records. No privilege transition or privileged read is attempted.
"""

from __future__ import annotations

import os
import socket
from dataclasses import replace
from unittest.mock import Mock

import pytest

from envsight import child_identity as ci
from envsight.privileged_session import PrivilegedSession, SessionClosedError


def _stat(pid: int, start: int = 12345, comm: str = "worker with spaces") -> bytes:
    # Fields 3 through 22: state, 18 filler fields, starttime.
    return f"{pid} ({comm}) S " .encode() + b"0 " * 18 + str(start).encode() + b"\n"


def _status(pid: int, uid: int | None = None, gid: int | None = None,
            *, euid: int | None = None, egid: int | None = None) -> bytes:
    uid = os.getuid() if uid is None else uid
    gid = os.getgid() if gid is None else gid
    euid = uid if euid is None else euid
    egid = gid if egid is None else egid
    return (f"Name:\tworker\nPid:\t{pid}\nUid:\t{uid}\t{euid}\t{uid}\t{euid}\n"
            f"Gid:\t{gid}\t{egid}\t{gid}\t{egid}\n").encode()


@pytest.fixture
def session():
    if not hasattr(socket, "SO_PEERCRED"):
        pytest.skip("Linux SO_PEERCRED is required")
    parent, other = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    transport = PrivilegedSession(parent, expected_peer_pid=os.getpid())
    transport.verify_peer()
    try:
        yield transport
    finally:
        transport.close()
        other.close()


@pytest.fixture
def fake_proc(monkeypatch):
    pid = os.getpid()
    records = {"stat": _stat(pid), "status": _status(pid)}
    calls = []

    def read(requested_pid, name, limit):
        calls.append((requested_pid, name, limit))
        assert requested_pid == pid
        return records[name]

    monkeypatch.setattr(ci, "_read_proc_file", read)
    return records, calls


def test_valid_kernel_identity(session, fake_proc):
    identity = ci.verify_child_identity(session, expected_pid=os.getpid())
    assert identity.pid == os.getpid()
    assert identity.uid == os.getuid()
    assert identity.euid == os.geteuid()
    assert identity.gid == os.getgid()
    assert identity.egid == os.getegid()
    assert identity.start_time_ticks == 12345
    assert identity.verification_method == "linux_peercred_procfs_status_stat"
    assert [name for _, name, _ in fake_proc[1]] == ["stat", "status", "stat"]
    assert ci.identity_still_matches(session, identity)


def test_effective_root_property_is_only_a_value():
    identity = ci.VerifiedChildIdentity(10, 1000, 0, 1000, 0, 1000, 1000, 1000, 1000, 1)
    assert identity.effective_root
    assert not replace(identity, euid=1000).effective_root


@pytest.mark.parametrize("pid", [0, -1, True, 1.5, "1", None])
def test_invalid_expected_pid(session, pid):
    with pytest.raises(ValueError):
        ci.verify_child_identity(session, expected_pid=pid)


def test_invalid_session_type():
    with pytest.raises(TypeError):
        ci.verify_child_identity(object(), expected_pid=os.getpid())


def test_wrong_expected_pid(session):
    with pytest.raises(ci.ChildIdentityError, match="PID mismatch"):
        ci.verify_child_identity(session, expected_pid=os.getpid() + 1)


@pytest.mark.parametrize("data", [b"", b"garbage", b"99 (worker) S 0\n", b"1 (worker) S 0\n", b"\xff"])
def test_malformed_stat_rejected(data):
    with pytest.raises(ci.ChildIdentityError):
        ci._parse_stat_start_time(data, os.getpid())


def test_stat_comm_can_contain_parentheses():
    assert ci._parse_stat_start_time(_stat(123, 77, "x ) y ( z"), 123) == 77


@pytest.mark.parametrize("data", [
    b"", b"Pid:\t9\n", b"Pid:\t7\nUid:\t0 0 0 0\nGid:\t0 0 0 0\n",
    b"Pid:\t9\nUid:\t0 0 0\nGid:\t0 0 0 0\n",
    b"Pid:\t9\nUid:\t0 -1 0 0\nGid:\t0 0 0 0\n",
    b"Pid:\t9\nUid:\t0 0 0 0\nGid:\t0 0 0 0\nGid:\t0 0 0 0\n",
    b"Pid:\t9\nUid:\t0 0 0 0\nGid:\t0 0 0 0\n\xff",
])
def test_malformed_status_rejected(data):
    with pytest.raises(ci.ChildIdentityError):
        ci._parse_status(data, 9)


def test_status_preserves_four_uid_and_gid_values():
    assert ci._parse_status(_status(42, 100, 200, euid=0, egid=5), 42) == (
        100, 0, 100, 0, 200, 5, 200, 5
    )


def test_peer_and_procfs_uid_disagreement(session, fake_proc):
    fake_proc[0]["status"] = _status(os.getpid(), uid=os.getuid() + 1)
    with pytest.raises(ci.ChildIdentityError, match="disagree"):
        ci.verify_child_identity(session, expected_pid=os.getpid())


def test_peer_and_procfs_gid_disagreement(session, fake_proc):
    fake_proc[0]["status"] = _status(os.getpid(), gid=os.getgid() + 1)
    with pytest.raises(ci.ChildIdentityError, match="disagree"):
        ci.verify_child_identity(session, expected_pid=os.getpid())


def test_procfs_status_pid_disagreement(session, fake_proc):
    fake_proc[0]["status"] = _status(os.getpid() + 1)
    with pytest.raises(ci.ChildIdentityError):
        ci.verify_child_identity(session, expected_pid=os.getpid())


def test_process_start_time_change(session, monkeypatch):
    pid = os.getpid()
    count = 0

    def read(requested_pid, name, limit):
        nonlocal count
        if name == "status":
            return _status(pid)
        count += 1
        return _stat(pid, start=count)

    monkeypatch.setattr(ci, "_read_proc_file", read)
    with pytest.raises(ci.ChildIdentityError, match="changed"):
        ci.verify_child_identity(session, expected_pid=pid)


def test_missing_procfs_record(session, monkeypatch):
    def missing(*args):
        raise FileNotFoundError("process exited")

    monkeypatch.setattr(ci, "_read_proc_file", missing)
    with pytest.raises(ci.ChildIdentityError, match="Could not independently"):
        ci.verify_child_identity(session, expected_pid=os.getpid())


def test_closed_session_fails_closed(session, fake_proc):
    identity = ci.verify_child_identity(session, expected_pid=os.getpid())
    session.close()
    with pytest.raises(ci.ChildIdentityError):
        ci.verify_child_identity(session, expected_pid=os.getpid())
    assert ci.identity_still_matches(session, identity) is False


def test_identity_changes_are_detected(session, fake_proc):
    identity = ci.verify_child_identity(session, expected_pid=os.getpid())
    assert not ci.identity_still_matches(session, replace(identity, start_time_ticks=1))
    assert not ci.identity_still_matches(session, replace(identity, euid=identity.euid + 1))
    assert not ci.identity_still_matches(session, None)
    assert not ci.identity_still_matches(session, object())


def test_procfs_limits_are_bounded(session, fake_proc):
    ci.verify_child_identity(session, expected_pid=os.getpid())
    assert fake_proc[1] == [
        (os.getpid(), "stat", 8192),
        (os.getpid(), "status", 65536),
        (os.getpid(), "stat", 8192),
    ]


def test_real_current_process_procfs_identity(session):
    if not os.path.isdir("/proc/self"):
        pytest.skip("Linux procfs required")
    identity = ci.verify_child_identity(session, expected_pid=os.getpid())
    assert identity.uid == os.getuid()
    assert identity.euid == os.geteuid()
    assert identity.gid == os.getgid()
    assert identity.egid == os.getegid()
    assert ci.identity_still_matches(session, identity)
