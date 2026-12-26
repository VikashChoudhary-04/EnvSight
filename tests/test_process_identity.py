"""Regression tests for independent Linux process identity verification.

Tests cover:
- Effective UID verification using the current process.
- Root-target mismatch without attempting privilege escalation.
- Strict PID and target UID validation.
- Parsing Linux procfs start times and UID fields.
- Malformed, incomplete, and oversized kernel observations.
- Process identity changes between observations.
- Unavailable procfs data.
- Fail-closed behavior when inspection cannot establish identity.

No test invokes sudo, changes credentials, or launches a privileged process.
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest

from envsight.process_identity import (
    ProcessIdentityError,
    ProcessIdentityState,
    _parse_start_time,
    _parse_status,
    _read_bounded_file,
    verify_process_effective_uid,
)


pytestmark = pytest.mark.skipif(
    sys.platform != "linux",
    reason="Process identity verification requires Linux procfs.",
)


def make_stat(
    pid: int,
    start_time: int,
    *,
    command: str = "python test",
) -> bytes:
    """Construct a minimal valid Linux procfs stat record."""

    # Fields after comm start with field 3 (state).
    # Field 22 (starttime) is index 19 in that suffix.
    fields = ["S"] + ["0"] * 18 + [str(start_time)]

    return (
        f"{pid} ({command}) "
        + " ".join(fields)
        + "\n"
    ).encode("ascii")


def make_status(
    pid: int,
    *,
    real: int = 1000,
    effective: int = 1000,
    saved: int = 1000,
    filesystem: int = 1000,
) -> bytes:
    """Construct a minimal procfs status identity record."""

    return (
        f"Name:\tpython\n"
        f"Pid:\t{pid}\n"
        f"Uid:\t{real}\t{effective}\t{saved}\t{filesystem}\n"
    ).encode("ascii")


def test_current_process_effective_uid_is_verified() -> None:
    """Kernel observations should match the running test process."""

    result = verify_process_effective_uid(
        os.getpid(),
        os.geteuid(),
    )

    assert result.state == ProcessIdentityState.VERIFIED
    assert result.verified
    assert result.pid == os.getpid()
    assert result.expected_euid == os.geteuid()
    assert result.real_uid == os.getuid()
    assert result.effective_uid == os.geteuid()
    assert result.saved_uid is not None
    assert result.filesystem_uid is not None
    assert result.process_start_time is not None
    assert result.process_start_time > 0
    assert result.source == "linux_procfs"


def test_wrong_effective_uid_is_rejected() -> None:
    """A different target UID must produce a mismatch."""

    incorrect_uid = os.geteuid() + 1

    result = verify_process_effective_uid(
        os.getpid(),
        incorrect_uid,
    )

    assert result.state == ProcessIdentityState.MISMATCH
    assert not result.verified
    assert result.effective_uid == os.geteuid()
    assert result.expected_euid == incorrect_uid


@pytest.mark.parametrize(
    "pid,expected_euid",
    [
        (0, 0),
        (-1, 0),
        (True, 0),
        ("123", 0),
        (1, -1),
        (1, True),
        (1, "root"),
        (None, 0),
    ],
)
def test_invalid_identity_arguments_are_rejected(
    pid: object,
    expected_euid: object,
) -> None:
    """Identity inputs must be strictly typed nonnegative integers."""

    with pytest.raises(ValueError):
        verify_process_effective_uid(
            pid,  # type: ignore[arg-type]
            expected_euid,  # type: ignore[arg-type]
        )


def test_parse_start_time_with_spaces_and_parentheses() -> None:
    """A process command containing parentheses must parse correctly."""

    pid = 4321

    data = make_stat(
        pid,
        987654,
        command="python (worker) test",
    )

    assert _parse_start_time(data, pid) == 987654


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"invalid",
        b"4321 python S 0 0",
        b"4321 (python) S 0",
        b"4321 (python) " + b" ".join([b"0"] * 20),
        make_stat(4321, 0),
        make_stat(4321, -1),
        make_stat(4322, 12345),
        b"\xff\xfe",
    ],
)
def test_parse_start_time_rejects_invalid_data(data: bytes) -> None:
    """Malformed or mismatched process stat records must fail."""

    with pytest.raises(ProcessIdentityError):
        _parse_start_time(data, 4321)


def test_parse_status_extracts_four_uid_values() -> None:
    """Procfs UID fields must preserve real/effective/saved/filesystem order."""

    assert _parse_status(
        make_status(
            4321,
            real=1000,
            effective=0,
            saved=0,
            filesystem=0,
        ),
        4321,
    ) == (1000, 0, 0, 0)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"Pid:\t4321\n",
        b"Uid:\t1000\t1000\t1000\t1000\n",
        b"Pid:\t4322\nUid:\t1000\t1000\t1000\t1000\n",
        b"Pid:\t4321\nUid:\t1000\t1000\t1000\n",
        b"Pid:\t4321\nUid:\t1000\troot\t1000\t1000\n",
        b"Pid:\t4321\nUid:\t-1\t1000\t1000\t1000\n",
        b"Pid:\t4321\nUid:\t1000\t1000\t1000\t1000\n"
        b"Uid:\t1000\t1000\t1000\t1000\n",
        b"Pid:\t4321\nPid:\t4321\n"
        b"Uid:\t1000\t1000\t1000\t1000\n",
        b"\xff\xfe",
    ],
)
def test_parse_status_rejects_invalid_data(data: bytes) -> None:
    """Missing, duplicate, or malformed identity fields must fail."""

    with pytest.raises(ProcessIdentityError):
        _parse_status(data, 4321)


def test_bounded_file_reader_rejects_empty_file(tmp_path) -> None:
    """An empty kernel observation cannot establish identity."""

    path = tmp_path / "empty"

    path.write_bytes(b"")

    with pytest.raises(ProcessIdentityError):
        _read_bounded_file(str(path), 1024)


def test_bounded_file_reader_rejects_oversized_file(tmp_path) -> None:
    """Procfs observations must respect the configured size limit."""

    path = tmp_path / "oversized"

    path.write_bytes(b"A" * 1025)

    with pytest.raises(ProcessIdentityError):
        _read_bounded_file(str(path), 1024)


def test_bounded_file_reader_accepts_exact_limit(tmp_path) -> None:
    """An observation at the maximum size is permitted."""

    path = tmp_path / "bounded"

    path.write_bytes(b"A" * 1024)

    assert _read_bounded_file(str(path), 1024) == b"A" * 1024


def test_bounded_file_reader_rejects_final_symlink(tmp_path) -> None:
    """The final procfs component must not be followed through a symlink."""

    target = tmp_path / "target"
    link = tmp_path / "link"

    target.write_bytes(b"safe")
    link.symlink_to(target)

    with pytest.raises(OSError):
        _read_bounded_file(str(link), 1024)


def test_identity_change_between_stat_reads_is_inconclusive() -> None:
    """A changed process start time must prevent verification."""

    pid = 4321

    observations = [
        make_stat(pid, 100),
        make_status(pid, effective=0),
        make_stat(pid, 200),
    ]

    with patch(
        "envsight.process_identity._read_bounded_file",
        side_effect=observations,
    ):
        result = verify_process_effective_uid(pid, 0)

    assert result.state == ProcessIdentityState.INCONCLUSIVE
    assert not result.verified
    assert result.effective_uid is None


def test_mocked_matching_root_identity_is_verified() -> None:
    """A consistent mocked kernel record can establish the target UID."""

    pid = 4321

    observations = [
        make_stat(pid, 100),
        make_status(
            pid,
            real=1000,
            effective=0,
            saved=0,
            filesystem=0,
        ),
        make_stat(pid, 100),
    ]

    with patch(
        "envsight.process_identity._read_bounded_file",
        side_effect=observations,
    ):
        result = verify_process_effective_uid(pid, 0)

    assert result.state == ProcessIdentityState.VERIFIED
    assert result.verified
    assert result.real_uid == 1000
    assert result.effective_uid == 0
    assert result.process_start_time == 100


def test_mocked_wrong_uid_is_mismatch() -> None:
    """Matching PID and start time cannot override an incorrect UID."""

    pid = 4321

    observations = [
        make_stat(pid, 100),
        make_status(pid, effective=1000),
        make_stat(pid, 100),
    ]

    with patch(
        "envsight.process_identity._read_bounded_file",
        side_effect=observations,
    ):
        result = verify_process_effective_uid(pid, 0)

    assert result.state == ProcessIdentityState.MISMATCH
    assert not result.verified
    assert result.effective_uid == 1000


def test_unavailable_process_information_is_inconclusive() -> None:
    """Missing procfs information must fail closed."""

    with patch(
        "envsight.process_identity._read_bounded_file",
        side_effect=FileNotFoundError,
    ):
        result = verify_process_effective_uid(4321, 0)

    assert result.state == ProcessIdentityState.INCONCLUSIVE
    assert not result.verified
    assert result.effective_uid is None


def test_malformed_process_information_is_inconclusive() -> None:
    """Malformed kernel observations must not establish root identity."""

    with patch(
        "envsight.process_identity._read_bounded_file",
        return_value=b"malformed",
    ):
        result = verify_process_effective_uid(4321, 0)

    assert result.state == ProcessIdentityState.INCONCLUSIVE
    assert not result.verified


def test_identity_result_is_not_a_persistent_privilege_grant() -> None:
    """The result describes one observation, not a reusable authorization."""

    result = verify_process_effective_uid(
        os.getpid(),
        os.geteuid(),
    )

    assert result.verified
    assert result.source == "linux_procfs"
    assert not hasattr(result, "authorization_token")
    assert not hasattr(result, "sudo_permission")
