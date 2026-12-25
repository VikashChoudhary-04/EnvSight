"""Regression tests for EnvSight's bounded inspection process-group cleanup.

These tests never launch processes or send real signals. The original group
leader may already have exited while descendants still hold output pipes.
"""

from __future__ import annotations

import errno
import signal
from typing import Any

import pytest

from envsight import executor


class SyntheticProcess:
    """Minimal Popen-like process; never represents a real operating-system PID."""

    def __init__(self, *, pid: int = 424242, return_code: int | None = None):
        self.pid = pid
        self.return_code = return_code
        self.kill_calls = 0

    def poll(self) -> int | None:
        return self.return_code

    def kill(self) -> None:
        self.kill_calls += 1


def test_exited_leader_still_terminates_original_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exited group leader must not prevent cleanup of remaining descendants."""
    process = SyntheticProcess(return_code=0)
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(executor.os, "killpg", lambda pid, sig: calls.append((pid, sig)))

    executor._terminate_process_group(process)  # type: ignore[arg-type]

    assert calls == [(process.pid, signal.SIGKILL)]
    assert process.kill_calls == 0


def test_running_leader_terminates_original_process_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normal running-process cleanup still uses group-wide termination."""
    process = SyntheticProcess(return_code=None)
    calls: list[tuple[int, int]] = []
    monkeypatch.setattr(executor.os, "killpg", lambda pid, sig: calls.append((pid, sig)))

    executor._terminate_process_group(process)  # type: ignore[arg-type]

    assert calls == [(process.pid, signal.SIGKILL)]
    assert process.kill_calls == 0


def test_missing_process_group_is_harmless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A group already reaped by the OS is not a cleanup failure."""
    process = SyntheticProcess(return_code=0)

    def missing_group(pid: int, sig: int) -> None:
        raise ProcessLookupError(errno.ESRCH, "No such process")

    monkeypatch.setattr(executor.os, "killpg", missing_group)

    executor._terminate_process_group(process)  # type: ignore[arg-type]

    assert process.kill_calls == 0


def test_group_permission_failure_attempts_direct_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Group signal failure triggers best-effort direct process cleanup."""
    process = SyntheticProcess(return_code=None)

    def denied(pid: int, sig: int) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(executor.os, "killpg", denied)

    executor._terminate_process_group(process)  # type: ignore[arg-type]

    assert process.kill_calls == 1


def test_failed_direct_kill_does_not_mask_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disappearing process during fallback does not raise unexpectedly."""
    process = SyntheticProcess(return_code=None)

    def denied(pid: int, sig: int) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    def already_gone() -> None:
        process.kill_calls += 1
        raise ProcessLookupError(errno.ESRCH, "No such process")

    monkeypatch.setattr(executor.os, "killpg", denied)
    monkeypatch.setattr(process, "kill", already_gone)

    executor._terminate_process_group(process)  # type: ignore[arg-type]

    assert process.kill_calls == 1
