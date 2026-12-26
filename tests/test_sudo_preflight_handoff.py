"""Regression tests for EnvSight sudo preflight ownership transfer.

These tests exercise the concrete prepared-session lifecycle while
mocking prerequisite assessment and sudo permission inspection.

No test invokes sudo, launches a child, or requests elevation.

Coverage:

- READY preflight transfers the exact prepared endpoint.
- Transferred endpoint retains its socket and command.
- The original preflight cannot reuse or close transferred ownership.
- A second transfer is rejected.
- Transfer before inspection is rejected.
- Failed and inconclusive inspections never permit transfer.
- Closed preparations cannot be transferred.
- Non-concrete prepared objects cannot cross the ownership boundary.
- Mismatched permission evidence fails closed.
- Changed prerequisite evidence fails closed.
- Missing permission evidence fails closed.
- Context-manager exit preserves transferred ownership.
- Ordinary close discards an untransferred endpoint.
- No transfer path launches a subprocess.

These tests establish resource-ownership behavior, not authorization
to execute sudo or proof of elevated process identity.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from envsight.child_launcher import (
    ChildLaunchConfig,
    PreparedChildSession,
    PreparedSessionState,
)
from envsight.policy import InspectionPolicy
from envsight.sudo_command_authorization import (
    ExactSudoCommand,
    SudoCommandPermissionResult,
    SudoCommandPermissionState,
    TRUSTED_SUDO_METHOD_ID,
)
from envsight.sudo_transition_preflight import (
    SudoPreflightState,
    SudoTransitionPreflight,
)
from envsight.transition_prerequisites import (
    PrerequisiteKind,
    PrerequisiteResult,
    PrerequisiteState,
    TransitionPrerequisiteAssessment,
)


pytestmark = pytest.mark.skipif(
    sys.platform != "linux"
    or not hasattr(socket, "SO_PEERCRED"),
    reason="Linux Unix-domain socket support is required.",
)


def _config() -> ChildLaunchConfig:
    """Return a fixed configuration that is never executed."""

    return ChildLaunchConfig(
        executable=str(Path(sys.executable).resolve()),
        arguments=(
            "-m",
            "envsight.child_helper",
        ),
        startup_timeout_seconds=10.0,
        session_timeout_seconds=1.0,
        max_messages=8,
    )


def _policy() -> InspectionPolicy:
    """Construct a policy instance for mocked dependency tests."""

    return object.__new__(InspectionPolicy)


def _assessment(
    state: PrerequisiteState = PrerequisiteState.VERIFIED,
) -> TransitionPrerequisiteAssessment:
    """Build deterministic prerequisite evidence."""

    return TransitionPrerequisiteAssessment(
        method_id=TRUSTED_SUDO_METHOD_ID,
        results=(
            PrerequisiteResult(
                identifier="sudo.authorization_verified",
                kind=PrerequisiteKind.AUTHORIZATION_VERIFIED,
                state=state,
                reason="Synthetic prerequisite evidence.",
            ),
        ),
    )


def _permission(
    command: ExactSudoCommand,
    *,
    state: SudoCommandPermissionState = (
        SudoCommandPermissionState.PERMITTED
    ),
    method_id: str = TRUSTED_SUDO_METHOD_ID,
    target_uid: int = 0,
    target_user: str = "root",
) -> SudoCommandPermissionResult:
    """Build sudo-policy evidence without invoking sudo."""

    return SudoCommandPermissionResult(
        method_id=method_id,
        command=command,
        state=state,
        reason="Synthetic sudo-policy evidence.",
        sudo_executable="/usr/bin/sudo",
        return_code=(
            0
            if state == SudoCommandPermissionState.PERMITTED
            else 1
        ),
        target_uid=target_uid,
        target_user=target_user,
    )


@pytest.fixture
def dependencies(monkeypatch):
    """Mock inspection dependencies while retaining real sockets."""

    prerequisite_factory = Mock()
    prerequisite_factory.return_value.assess.return_value = (
        _assessment()
    )

    permission_verifier = Mock()

    def inspect_permission(method, command):
        return _permission(command)

    permission_verifier.return_value.inspect.side_effect = (
        inspect_permission
    )

    monkeypatch.setattr(
        "envsight.sudo_transition_preflight."
        "build_authorized_prerequisite_verifier",
        prerequisite_factory,
    )

    monkeypatch.setattr(
        "envsight.sudo_transition_preflight."
        "SudoCommandPermissionVerifier",
        permission_verifier,
    )

    return prerequisite_factory, permission_verifier


def _ready_preflight() -> SudoTransitionPreflight:
    """Create a fresh preflight without inspecting it."""

    return SudoTransitionPreflight(
        _policy(),
        _config(),
    )


def test_ready_preflight_transfers_exact_prepared_session(
    dependencies,
) -> None:
    """Successful transfer preserves the original prepared endpoint."""

    preflight = _ready_preflight()

    try:
        result = preflight.inspect()

        assert result.state == SudoPreflightState.READY
        assert result.ready

        command = preflight.exact_command
        endpoint = command.argv[-1]

        assert os.path.exists(endpoint)

        prepared = preflight.take_prepared_session()

        try:
            assert isinstance(prepared, PreparedChildSession)
            assert prepared.state == PreparedSessionState.PREPARED
            assert prepared.endpoint == endpoint
            assert prepared.exact_command == command.argv

            assert preflight.closed
            assert preflight.transferred

            assert os.path.exists(endpoint)

        finally:
            prepared.close()

        assert not os.path.exists(endpoint)

    finally:
        preflight.close()


def test_transfer_is_single_use(
    dependencies,
) -> None:
    """The same preflight cannot transfer ownership twice."""

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    prepared = preflight.take_prepared_session()

    try:
        with pytest.raises(RuntimeError):
            preflight.take_prepared_session()

        with pytest.raises(RuntimeError):
            preflight.inspect()

        with pytest.raises(RuntimeError):
            _ = preflight.exact_command

        assert preflight.closed
        assert preflight.transferred

    finally:
        prepared.close()


def test_preflight_close_does_not_close_transferred_session(
    dependencies,
) -> None:
    """Transferred ownership remains independent of preflight close."""

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    prepared = preflight.take_prepared_session()
    endpoint = prepared.endpoint

    try:
        preflight.close()
        preflight.close()

        assert os.path.exists(endpoint)
        assert not prepared.closed
        assert prepared.state == PreparedSessionState.PREPARED

    finally:
        prepared.close()

    assert not os.path.exists(endpoint)


def test_context_exit_preserves_transferred_endpoint(
    dependencies,
) -> None:
    """Leaving the preflight context cannot reclaim transferred resources."""

    with _ready_preflight() as preflight:
        assert preflight.inspect().ready

        prepared = preflight.take_prepared_session()
        endpoint = prepared.endpoint

    try:
        assert preflight.closed
        assert preflight.transferred
        assert os.path.exists(endpoint)
        assert not prepared.closed

    finally:
        prepared.close()

    assert not os.path.exists(endpoint)


def test_transfer_before_inspection_is_rejected() -> None:
    """An uninspected preflight cannot transfer an endpoint."""

    preflight = _ready_preflight()

    with pytest.raises(RuntimeError):
        preflight.take_prepared_session()

    assert preflight.closed
    assert not preflight.transferred

    with pytest.raises(RuntimeError):
        preflight.inspect()


def test_closed_preflight_cannot_transfer() -> None:
    """Closing before inspection permanently disables handoff."""

    preflight = _ready_preflight()
    preflight.close()

    with pytest.raises(RuntimeError):
        preflight.take_prepared_session()

    assert preflight.closed
    assert not preflight.transferred


@pytest.mark.parametrize(
    "state",
    [
        PrerequisiteState.BLOCKED,
        PrerequisiteState.INCONCLUSIVE,
    ],
)
def test_unverified_prerequisites_prevent_transfer(
    dependencies,
    state,
) -> None:
    """A failed prerequisite assessment never yields an endpoint."""

    prerequisite_factory, permission_verifier = dependencies

    prerequisite_factory.return_value.assess.return_value = (
        _assessment(state)
    )

    preflight = _ready_preflight()
    result = preflight.inspect()

    assert not result.ready
    assert preflight.closed
    assert not preflight.transferred

    permission_verifier.assert_not_called()

    with pytest.raises(RuntimeError):
        preflight.take_prepared_session()


@pytest.mark.parametrize(
    "state",
    [
        SudoCommandPermissionState.BLOCKED,
        SudoCommandPermissionState.UNAVAILABLE,
        SudoCommandPermissionState.INCONCLUSIVE,
    ],
)
def test_unapproved_sudo_permission_prevents_transfer(
    dependencies,
    state,
) -> None:
    """Non-permitted sudo evidence cannot retain the endpoint."""

    _, permission_verifier = dependencies

    permission_verifier.return_value.inspect.side_effect = (
        lambda method, command: _permission(
            command,
            state=state,
        )
    )

    preflight = _ready_preflight()
    result = preflight.inspect()

    assert not result.ready
    assert preflight.closed
    assert not preflight.transferred

    with pytest.raises(RuntimeError):
        preflight.take_prepared_session()


def test_closed_prepared_endpoint_cannot_transfer(
    dependencies,
) -> None:
    """A READY result cannot revive an endpoint closed separately."""

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    prepared = preflight._prepared

    assert isinstance(prepared, PreparedChildSession)

    endpoint = prepared.endpoint

    prepared.close()

    with pytest.raises(RuntimeError):
        preflight.take_prepared_session()

    assert preflight.closed
    assert not preflight.transferred
    assert not os.path.exists(endpoint)


def test_nonconcrete_preparation_cannot_transfer(
    dependencies,
    monkeypatch,
) -> None:
    """Mocks may support inspection but cannot receive ownership."""

    prepared = Mock()

    prepared.exact_command = (
        "/usr/bin/python3",
        "-m",
        "envsight.child_helper",
        "--envsight-session-socket",
        "/tmp/synthetic-envsight-test.sock",
    )

    monkeypatch.setattr(
        "envsight.sudo_transition_preflight.prepare_child_session",
        Mock(return_value=prepared),
    )

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    with pytest.raises(
        RuntimeError,
        match="concrete",
    ):
        preflight.take_prepared_session()

    assert preflight.closed
    assert not preflight.transferred

    prepared.close.assert_called_once()


@pytest.mark.parametrize(
    "mismatch",
    [
        "command",
        "method",
        "target_uid",
        "target_user",
    ],
)
def test_permission_mismatch_prevents_transfer(
    dependencies,
    mismatch,
) -> None:
    """Mutated inspection evidence must invalidate ownership transfer."""

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    prepared = preflight._prepared
    assert isinstance(prepared, PreparedChildSession)

    endpoint = prepared.endpoint
    result = preflight.result

    assert result is not None
    assert result.permission is not None

    original = result.permission

    from dataclasses import replace

    if mismatch == "command":
        changed = replace(
            original,
            command=ExactSudoCommand("/usr/bin/false"),
        )
    elif mismatch == "method":
        changed = replace(
            original,
            method_id="transition.untrusted",
        )
    elif mismatch == "target_uid":
        changed = replace(
            original,
            target_uid=1000,
        )
    else:
        changed = replace(
            original,
            target_user="nobody",
        )

    preflight._result = replace(
        result,
        permission=changed,
    )

    with pytest.raises(RuntimeError):
        preflight.take_prepared_session()

    assert preflight.closed
    assert not preflight.transferred
    assert not os.path.exists(endpoint)


def test_missing_permission_evidence_prevents_transfer(
    dependencies,
) -> None:
    """READY without matching permission evidence cannot transfer."""

    from dataclasses import replace

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    prepared = preflight._prepared
    assert isinstance(prepared, PreparedChildSession)

    endpoint = prepared.endpoint
    result = preflight.result
    assert result is not None

    preflight._result = replace(
        result,
        permission=None,
    )

    with pytest.raises(RuntimeError):
        preflight.take_prepared_session()

    assert preflight.closed
    assert not preflight.transferred
    assert not os.path.exists(endpoint)


def test_changed_prerequisite_evidence_prevents_transfer(
    dependencies,
) -> None:
    """A READY result cannot transfer after prerequisite evidence changes."""

    from dataclasses import replace

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    prepared = preflight._prepared
    assert isinstance(prepared, PreparedChildSession)

    endpoint = prepared.endpoint
    result = preflight.result
    assert result is not None

    preflight._result = replace(
        result,
        prerequisites=_assessment(
            PrerequisiteState.BLOCKED,
        ),
    )

    with pytest.raises(RuntimeError):
        preflight.take_prepared_session()

    assert preflight.closed
    assert not preflight.transferred
    assert not os.path.exists(endpoint)


def test_untransferred_preflight_close_discards_endpoint(
    dependencies,
) -> None:
    """Ordinary preflight close retains responsibility for cleanup."""

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    prepared = preflight._prepared
    assert isinstance(prepared, PreparedChildSession)

    endpoint = prepared.endpoint

    preflight.close()
    preflight.close()

    assert preflight.closed
    assert not preflight.transferred
    assert prepared.closed
    assert not os.path.exists(endpoint)


def test_transfer_does_not_launch_a_process(
    dependencies,
) -> None:
    """Ownership transfer must not execute sudo or any other child."""

    with patch(
        "subprocess.Popen",
        side_effect=AssertionError(
            "Ownership transfer must not launch a process."
        ),
    ):
        preflight = _ready_preflight()

        assert preflight.inspect().ready

        prepared = preflight.take_prepared_session()

        try:
            assert prepared.state == PreparedSessionState.PREPARED
            assert preflight.transferred

        finally:
            prepared.close()


def test_transfer_does_not_verify_effective_root(
    dependencies,
) -> None:
    """A successful handoff must not claim privilege acquisition."""

    preflight = _ready_preflight()

    assert preflight.inspect().ready

    prepared = preflight.take_prepared_session()

    try:
        result = preflight.result

        assert result is not None
        assert result.ready
        assert not result.root_transition_verified
        assert preflight.transferred

    finally:
        prepared.close()
