"""Regression tests for EnvSight's non-executing sudo transition preflight.

All authorization, endpoint, and sudo-policy dependencies are mocked.
No test invokes sudo or launches a child process.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from envsight.child_launcher import ChildLaunchConfig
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
from envsight.transition_methods import build_default_transition_registry
from envsight.transition_prerequisites import (
    PrerequisiteKind,
    PrerequisiteResult,
    PrerequisiteState,
    TransitionPrerequisiteAssessment,
)


METHOD = build_default_transition_registry().get(TRUSTED_SUDO_METHOD_ID)
assert METHOD is not None
COMMAND = ExactSudoCommand(
    "/usr/bin/python3",
    ("-m", "envsight.child_helper", "--envsight-session-socket", "/tmp/test.sock"),
)
CONFIG = ChildLaunchConfig(executable="/usr/bin/python3", arguments=("-m", "envsight.child_helper"))


def assessment(state: PrerequisiteState) -> TransitionPrerequisiteAssessment:
    return TransitionPrerequisiteAssessment(
        method_id=TRUSTED_SUDO_METHOD_ID,
        results=(PrerequisiteResult(
            identifier="sudo.authorization_verified",
            kind=PrerequisiteKind.AUTHORIZATION_VERIFIED,
            state=state,
            reason="Mocked prerequisite outcome.",
        ),),
    )


def permission(state: SudoCommandPermissionState, *, command: ExactSudoCommand = COMMAND, target_uid: int = 0, target_user: str = "root", method_id: str = TRUSTED_SUDO_METHOD_ID) -> SudoCommandPermissionResult:
    return SudoCommandPermissionResult(
        method_id=method_id,
        command=command,
        state=state,
        reason="Mocked sudo policy result.",
        sudo_executable="/usr/bin/sudo",
        return_code=0 if state == SudoCommandPermissionState.PERMITTED else 1,
        target_uid=target_uid,
        target_user=target_user,
    )


def _setup(monkeypatch, state=PrerequisiteState.VERIFIED, permission_state=SudoCommandPermissionState.PERMITTED):
    """Build isolated dependencies using a policy instance without initialization."""
    from envsight.policy import InspectionPolicy
    policy = object.__new__(InspectionPolicy)
    prerequisite_factory = Mock()
    prerequisite_factory.return_value.assess.return_value = assessment(state)
    prepared = Mock()
    prepared.exact_command = COMMAND.argv
    prepare = Mock(return_value=prepared)
    verifier_type = Mock()
    verifier_type.return_value.inspect.return_value = permission(permission_state)
    monkeypatch.setattr("envsight.sudo_transition_preflight.build_authorized_prerequisite_verifier", prerequisite_factory)
    monkeypatch.setattr("envsight.sudo_transition_preflight.prepare_child_session", prepare)
    monkeypatch.setattr("envsight.sudo_transition_preflight.SudoCommandPermissionVerifier", verifier_type)
    return SimpleNamespace(policy=policy, prerequisites=prerequisite_factory, prepared=prepared, prepare=prepare, verifier_type=verifier_type)


def test_successful_preflight_is_nonexecuting_and_bound_to_exact_command(monkeypatch):
    deps = _setup(monkeypatch)
    with patch("subprocess.Popen", side_effect=AssertionError("must not launch")):
        with SudoTransitionPreflight(deps.policy, CONFIG) as preflight:
            result = preflight.inspect()
            assert result.state == SudoPreflightState.READY
            assert result.ready
            assert not result.root_transition_verified
            assert preflight.exact_command == COMMAND
            deps.prepare.assert_called_once_with(CONFIG)
            deps.verifier_type.return_value.inspect.assert_called_once_with(METHOD, COMMAND)
            deps.prepared.close.assert_not_called()
        deps.prepared.close.assert_called_once()
        assert preflight.closed


@pytest.mark.parametrize("state,expected", [
    (PrerequisiteState.BLOCKED, SudoPreflightState.BLOCKED),
    (PrerequisiteState.INCONCLUSIVE, SudoPreflightState.INCONCLUSIVE),
])
def test_unverified_prerequisites_prevent_preparation_and_permission_query(monkeypatch, state, expected):
    deps = _setup(monkeypatch, state=state)
    preflight = SudoTransitionPreflight(deps.policy, CONFIG)
    result = preflight.inspect()
    assert result.state == expected
    assert preflight.closed
    deps.prepare.assert_not_called()
    deps.verifier_type.assert_not_called()


@pytest.mark.parametrize("state", [
    SudoCommandPermissionState.BLOCKED,
    SudoCommandPermissionState.UNAVAILABLE,
    SudoCommandPermissionState.INCONCLUSIVE,
])
def test_unapproved_permission_closes_prepared_endpoint(monkeypatch, state):
    deps = _setup(monkeypatch, permission_state=state)
    preflight = SudoTransitionPreflight(deps.policy, CONFIG)
    result = preflight.inspect()
    assert result.state == SudoPreflightState.BLOCKED
    assert not result.ready
    assert preflight.closed
    deps.prepared.close.assert_called_once()
    with pytest.raises(RuntimeError):
        _ = preflight.exact_command


@pytest.mark.parametrize("override", [
    {"command": ExactSudoCommand("/usr/bin/false")},
    {"target_uid": 1000},
    {"target_user": "nobody"},
    {"method_id": "transition.unknown"},
])
def test_permission_evidence_mismatch_fails_closed(monkeypatch, override):
    deps = _setup(monkeypatch)
    deps.verifier_type.return_value.inspect.return_value = permission(
        SudoCommandPermissionState.PERMITTED, **override
    )
    preflight = SudoTransitionPreflight(deps.policy, CONFIG)
    result = preflight.inspect()
    assert result.state == SudoPreflightState.INCONCLUSIVE
    assert preflight.closed
    deps.prepared.close.assert_called_once()


def test_preparation_failure_is_inconclusive(monkeypatch):
    deps = _setup(monkeypatch)
    deps.prepare.side_effect = OSError("socket unavailable")
    preflight = SudoTransitionPreflight(deps.policy, CONFIG)
    result = preflight.inspect()
    assert result.state == SudoPreflightState.INCONCLUSIVE
    assert preflight.closed
    deps.verifier_type.assert_not_called()


def test_permission_verifier_exception_closes_endpoint(monkeypatch):
    deps = _setup(monkeypatch)
    deps.verifier_type.return_value.inspect.side_effect = RuntimeError("policy unavailable")
    preflight = SudoTransitionPreflight(deps.policy, CONFIG)
    result = preflight.inspect()
    assert result.state == SudoPreflightState.INCONCLUSIVE
    assert preflight.closed
    deps.prepared.close.assert_called_once()


def test_preflight_cannot_be_reused(monkeypatch):
    deps = _setup(monkeypatch)
    preflight = SudoTransitionPreflight(deps.policy, CONFIG)
    assert preflight.inspect().ready
    with pytest.raises(RuntimeError, match="single-use"):
        preflight.inspect()
    preflight.close()
    preflight.close()
    deps.prepared.close.assert_called_once()
    with pytest.raises(RuntimeError):
        preflight.inspect()
    with pytest.raises(RuntimeError):
        _ = preflight.exact_command


def test_context_manager_closes_even_after_exception(monkeypatch):
    deps = _setup(monkeypatch)
    preflight = SudoTransitionPreflight(deps.policy, CONFIG)
    with pytest.raises(ZeroDivisionError):
        with preflight:
            assert preflight.inspect().ready
            raise ZeroDivisionError
    assert preflight.closed
    deps.prepared.close.assert_called_once()


def test_constructor_rejects_invalid_inputs(monkeypatch):
    deps = _setup(monkeypatch)
    with pytest.raises(TypeError):
        SudoTransitionPreflight(object(), CONFIG)
    with pytest.raises(TypeError):
        SudoTransitionPreflight(deps.policy, object())


def test_close_before_inspection_prevents_use(monkeypatch):
    deps = _setup(monkeypatch)
    preflight = SudoTransitionPreflight(deps.policy, CONFIG)
    preflight.close()
    with pytest.raises(RuntimeError):
        preflight.inspect()
    with pytest.raises(RuntimeError):
        with preflight:
            pass
    deps.prepare.assert_not_called()
