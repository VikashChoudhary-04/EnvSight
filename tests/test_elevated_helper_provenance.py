"""Regression tests for elevated Linux helper provenance assessment.

All procfs observations and effective-UID checks are mocked.

These tests never execute sudo, launch a privileged process, or change
process credentials.

Security coverage:
- Successful helper-to-launcher ancestry correlation.
- Independent effective UID zero verification.
- Incorrect helper credentials.
- Missing or inconsistent process evidence.
- Reused launcher PIDs.
- Changed helper or launcher process identities.
- Cyclic, broken, and excessively deep ancestry.
- Invalid inputs and fail-closed behavior.
- No authorization or collection grant from provenance alone.
"""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest

from envsight.elevated_helper_provenance import (
    ElevatedHelperProvenanceResult,
    ProcessAncestryEntry,
    ProvenanceInspectionError,
    ProvenanceState,
    verify_elevated_helper_provenance,
)
from envsight.privileged_session import PeerIdentity
from envsight.process_identity import (
    ProcessIdentityResult,
    ProcessIdentityState,
)


LAUNCHER_PID = 100
MONITOR_PID = 200
HELPER_PID = 300

LAUNCHER_START = 1000
MONITOR_START = 2000
HELPER_START = 3000

PEER = PeerIdentity(
    pid=HELPER_PID,
    uid=0,
    gid=0,
)


def entry(
    pid: int,
    parent_pid: int,
    start_time: int,
) -> ProcessAncestryEntry:
    """Build one mocked kernel process ancestry observation."""

    return ProcessAncestryEntry(
        pid=pid,
        parent_pid=parent_pid,
        start_time=start_time,
    )


LAUNCHER = entry(
    LAUNCHER_PID,
    50,
    LAUNCHER_START,
)

MONITOR = entry(
    MONITOR_PID,
    LAUNCHER_PID,
    MONITOR_START,
)

HELPER = entry(
    HELPER_PID,
    MONITOR_PID,
    HELPER_START,
)


def identity(
    *,
    state: ProcessIdentityState = ProcessIdentityState.VERIFIED,
    effective_uid: int | None = 0,
    start_time: int | None = HELPER_START,
) -> ProcessIdentityResult:
    """Build a mocked independent procfs identity result."""

    return ProcessIdentityResult(
        pid=HELPER_PID,
        expected_euid=0,
        state=state,
        reason="Mocked independent process identity.",
        real_uid=0,
        effective_uid=effective_uid,
        saved_uid=0,
        filesystem_uid=0,
        process_start_time=start_time,
    )


def assess(
    *,
    peer: PeerIdentity = PEER,
    launcher_start_time: int = LAUNCHER_START,
    max_ancestry_depth: int = 32,
) -> ElevatedHelperProvenanceResult:
    """Run provenance assessment with the trusted launch parameters."""

    return verify_elevated_helper_provenance(
        peer,
        launcher_pid=LAUNCHER_PID,
        launcher_start_time=launcher_start_time,
        max_ancestry_depth=max_ancestry_depth,
    )


def mock_process_evidence(
    monkeypatch: pytest.MonkeyPatch,
    *,
    observations: dict[int, ProcessAncestryEntry] | None = None,
    identity_results: list[ProcessIdentityResult] | None = None,
) -> tuple[Mock, Mock]:
    """Install deterministic procfs and identity verification mocks."""

    records = (
        {
            LAUNCHER_PID: LAUNCHER,
            MONITOR_PID: MONITOR,
            HELPER_PID: HELPER,
        }
        if observations is None
        else observations
    )

    def read_stat(pid: int) -> ProcessAncestryEntry:
        if pid not in records:
            raise ProvenanceInspectionError(
                "Mocked process record is unavailable."
            )

        return records[pid]

    read_mock = Mock(side_effect=read_stat)

    verify_mock = Mock(
        side_effect=(
            identity_results
            if identity_results is not None
            else [identity(), identity()]
        )
    )

    monkeypatch.setattr(
        "envsight.elevated_helper_provenance._read_process_stat",
        read_mock,
    )

    monkeypatch.setattr(
        "envsight.elevated_helper_provenance.verify_process_effective_uid",
        verify_mock,
    )

    return read_mock, verify_mock


def test_valid_root_helper_ancestry_is_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The helper may be linked through an intermediate sudo monitor."""

    read_mock, verify_mock = mock_process_evidence(
        monkeypatch
    )

    result = assess()

    assert result.state == ProvenanceState.VERIFIED
    assert result.verified
    assert not result.root_transition_verified

    assert result.helper_pid == HELPER_PID
    assert result.launcher_pid == LAUNCHER_PID
    assert result.launcher_start_time == LAUNCHER_START

    assert result.identity is not None
    assert result.identity.verified
    assert result.identity.effective_uid == 0

    assert [item.pid for item in result.ancestry] == [
        HELPER_PID,
        MONITOR_PID,
        LAUNCHER_PID,
    ]

    assert verify_mock.call_count == 2
    verify_mock.assert_any_call(HELPER_PID, 0)

    assert read_mock.call_count >= 5


def test_direct_launcher_ancestry_is_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A direct child relationship is also a valid process-tree shape."""

    records = {
        LAUNCHER_PID: LAUNCHER,
        HELPER_PID: entry(
            HELPER_PID,
            LAUNCHER_PID,
            HELPER_START,
        ),
    }

    mock_process_evidence(
        monkeypatch,
        observations=records,
    )

    result = assess()

    assert result.verified
    assert [item.pid for item in result.ancestry] == [
        HELPER_PID,
        LAUNCHER_PID,
    ]


def test_helper_and_launcher_cannot_be_same_process() -> None:
    """The launched sudo process cannot be its own separate helper."""

    peer = PeerIdentity(
        pid=LAUNCHER_PID,
        uid=0,
        gid=0,
    )

    with patch(
        "envsight.elevated_helper_provenance._read_process_stat"
    ) as read_mock:
        result = assess(peer=peer)

    assert result.state == ProvenanceState.MISMATCH
    assert not result.verified
    read_mock.assert_not_called()


@pytest.mark.parametrize(
    "observed_euid",
    [1, 1000, 65534],
)
def test_nonroot_effective_uid_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    observed_euid: int,
) -> None:
    """An authenticated socket peer is not automatically root."""

    _, verify_mock = mock_process_evidence(
        monkeypatch,
        identity_results=[
            identity(
                state=ProcessIdentityState.MISMATCH,
                effective_uid=observed_euid,
            )
        ],
    )

    result = assess()

    assert result.state == ProvenanceState.MISMATCH
    assert not result.verified
    assert not result.root_transition_verified
    verify_mock.assert_called_once_with(HELPER_PID, 0)


@pytest.mark.parametrize(
    "state,euid",
    [
        (ProcessIdentityState.INCONCLUSIVE, None),
        (ProcessIdentityState.INCONCLUSIVE, 0),
        (ProcessIdentityState.MISMATCH, None),
    ],
)
def test_unverified_helper_identity_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
    state: ProcessIdentityState,
    euid: int | None,
) -> None:
    """Missing or inconclusive identity evidence must fail closed."""

    mock_process_evidence(
        monkeypatch,
        identity_results=[
            identity(
                state=state,
                effective_uid=euid,
            )
        ],
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_launcher_pid_reuse_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The launcher PID must retain its trusted process start time."""

    records = {
        LAUNCHER_PID: entry(
            LAUNCHER_PID,
            50,
            LAUNCHER_START + 1,
        ),
        MONITOR_PID: MONITOR,
        HELPER_PID: HELPER,
    }

    _, verify_mock = mock_process_evidence(
        monkeypatch,
        observations=records,
    )

    result = assess()

    assert result.state == ProvenanceState.MISMATCH
    assert not result.verified
    verify_mock.assert_not_called()


def test_helper_identity_start_time_mismatch_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Procfs identity and ancestry must describe the same helper."""

    mock_process_evidence(
        monkeypatch,
        identity_results=[
            identity(start_time=HELPER_START + 1)
        ],
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_broken_ancestry_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing link cannot establish the authorized process origin."""

    records = {
        LAUNCHER_PID: LAUNCHER,
        HELPER_PID: entry(
            HELPER_PID,
            999,
            HELPER_START,
        ),
    }

    mock_process_evidence(
        monkeypatch,
        observations=records,
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_reparented_helper_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A helper reparented outside the launch tree fails closed."""

    records = {
        LAUNCHER_PID: LAUNCHER,
        HELPER_PID: entry(
            HELPER_PID,
            1,
            HELPER_START,
        ),
    }

    mock_process_evidence(
        monkeypatch,
        observations=records,
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_cyclic_ancestry_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cyclic ancestry graph must never cause unbounded traversal."""

    records = {
        LAUNCHER_PID: LAUNCHER,
        HELPER_PID: HELPER,
        MONITOR_PID: entry(
            MONITOR_PID,
            HELPER_PID,
            MONITOR_START,
        ),
    }

    read_mock, _ = mock_process_evidence(
        monkeypatch,
        observations=records,
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified
    assert read_mock.call_count <= 8


def test_self_referential_parent_is_inconclusive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A process cannot establish ancestry through itself."""

    records = {
        LAUNCHER_PID: LAUNCHER,
        HELPER_PID: entry(
            HELPER_PID,
            HELPER_PID,
            HELPER_START,
        ),
    }

    mock_process_evidence(
        monkeypatch,
        observations=records,
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_ancestry_depth_limit_is_enforced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An insufficient traversal budget must not imply verification."""

    mock_process_evidence(monkeypatch)

    result = assess(
        max_ancestry_depth=2
    )

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified
    assert len(result.ancestry) == 2


def test_helper_changes_during_traversal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changed helper ancestry observations must be rejected."""

    read_mock, _ = mock_process_evidence(monkeypatch)

    original = read_mock.side_effect
    helper_reads = 0

    def changing_stat(pid: int) -> ProcessAncestryEntry:
        nonlocal helper_reads

        if pid == HELPER_PID:
            helper_reads += 1

            if helper_reads >= 3:
                return entry(
                    HELPER_PID,
                    1,
                    HELPER_START,
                )

        return original(pid)

    read_mock.side_effect = changing_stat

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_launcher_changes_during_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changed launcher identity must invalidate the observation."""

    read_mock, _ = mock_process_evidence(monkeypatch)

    original = read_mock.side_effect
    launcher_reads = 0

    def changing_stat(pid: int) -> ProcessAncestryEntry:
        nonlocal launcher_reads

        if pid == LAUNCHER_PID:
            launcher_reads += 1

            if launcher_reads >= 3:
                return entry(
                    LAUNCHER_PID,
                    50,
                    LAUNCHER_START + 1,
                )

        return original(pid)

    read_mock.side_effect = changing_stat

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_second_identity_check_must_remain_verified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Root identity must still match after ancestry traversal."""

    mock_process_evidence(
        monkeypatch,
        identity_results=[
            identity(),
            identity(
                state=ProcessIdentityState.MISMATCH,
                effective_uid=1000,
            ),
        ],
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_second_identity_check_rejects_pid_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A changed helper start time invalidates final verification."""

    mock_process_evidence(
        monkeypatch,
        identity_results=[
            identity(),
            identity(
                start_time=HELPER_START + 1,
            ),
        ],
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified


def test_unavailable_procfs_evidence_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing kernel process records cannot establish provenance."""

    read_mock, verify_mock = mock_process_evidence(
        monkeypatch
    )

    read_mock.side_effect = ProvenanceInspectionError(
        "Mocked procfs access failure."
    )

    result = assess()

    assert result.state == ProvenanceState.INCONCLUSIVE
    assert not result.verified
    verify_mock.assert_not_called()


@pytest.mark.parametrize(
    "invalid_peer",
    [
        None,
        object(),
        "300",
        300,
    ],
)
def test_invalid_peer_inputs_are_rejected(
    invalid_peer: object,
) -> None:
    """Only kernel peer identity objects may be supplied."""

    with pytest.raises(TypeError):
        verify_elevated_helper_provenance(
            invalid_peer,  # type: ignore[arg-type]
            launcher_pid=LAUNCHER_PID,
            launcher_start_time=LAUNCHER_START,
        )


@pytest.mark.parametrize(
    "invalid_pid",
    [
        0,
        -1,
        True,
        "100",
        1.5,
    ],
)
def test_invalid_launcher_pids_are_rejected(
    invalid_pid: object,
) -> None:
    """Launcher identifiers must be positive nonboolean integers."""

    with pytest.raises(ValueError):
        verify_elevated_helper_provenance(
            PEER,
            launcher_pid=invalid_pid,  # type: ignore[arg-type]
            launcher_start_time=LAUNCHER_START,
        )


@pytest.mark.parametrize(
    "invalid_start",
    [
        0,
        -1,
        True,
        "1000",
        1.5,
    ],
)
def test_invalid_launcher_start_times_are_rejected(
    invalid_start: object,
) -> None:
    """Trusted launcher start times must be valid integers."""

    with pytest.raises(ValueError):
        verify_elevated_helper_provenance(
            PEER,
            launcher_pid=LAUNCHER_PID,
            launcher_start_time=invalid_start,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    "invalid_depth",
    [
        0,
        -1,
        33,
        True,
        2.5,
        "4",
    ],
)
def test_invalid_ancestry_depths_are_rejected(
    invalid_depth: object,
) -> None:
    """Traversal limits must remain within the reviewed bound."""

    with pytest.raises(ValueError):
        verify_elevated_helper_provenance(
            PEER,
            launcher_pid=LAUNCHER_PID,
            launcher_start_time=LAUNCHER_START,
            max_ancestry_depth=invalid_depth,  # type: ignore[arg-type]
        )


def test_successful_provenance_is_not_execution_authorization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verified ancestry snapshot must not grant execution rights."""

    mock_process_evidence(monkeypatch)

    with patch(
        "subprocess.Popen",
        side_effect=AssertionError(
            "Provenance inspection must not launch processes."
        ),
    ):
        result = assess()

    assert result.verified
    assert not result.root_transition_verified

    # The result contains observational evidence, not a reusable
    # authorization token or executable command.
    assert not hasattr(result, "execute")
    assert not hasattr(result, "launch")
    assert not hasattr(result, "authorization_grant")
