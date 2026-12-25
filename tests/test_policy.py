"""Regression tests for EnvSight's existing policy authorization boundary.

These tests are deliberately compatible with the current policy implementation.
Additional strict-validation tests should be added when policy.py is hardened.
No commands, host inspections, or privilege transitions are executed.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from envsight.models import InspectionAction, OperationalProfile, PrivilegeContext
from envsight.policy import (
    ActionClass,
    Authorization,
    InspectionPolicy,
    PolicyDecisionCode,
    PolicyEngine,
    RegisteredAction,
    ResourceLimits,
    build_default_policy,
    is_path_within_roots,
)


def action(name="kernel", executable="/usr/bin/uname", arguments=("-r",), **changes):
    base = InspectionAction(
        identifier="policy-test-action",
        name=name,
        executable=executable,
        arguments=arguments,
        approved=True,
        timeout_seconds=1.0,
        max_output_bytes=1024,
    )
    return replace(base, **changes)


def decision(request, policy=None, *, registrations=None, **kwargs):
    engine = PolicyEngine(
        policy or build_default_policy(),
        actions=registrations if registrations is not None else None,
    ) if registrations is not None else PolicyEngine(policy or build_default_policy())
    return engine.evaluate(request, **kwargs)


def test_registered_read_only_action_is_allowed():
    result = decision(action())
    assert result.allowed is True
    assert result.code == PolicyDecisionCode.ALLOWED


@pytest.mark.parametrize(
    ("action_request", "expected"),
    [
        (action(approved=False), PolicyDecisionCode.ACTION_NOT_APPROVED),
        (action(name="unknown"), PolicyDecisionCode.UNREGISTERED_ACTION),
        (action(executable="/bin/sh"), PolicyDecisionCode.EXECUTABLE_NOT_ALLOWED),
        (action(arguments=("-z",)), PolicyDecisionCode.ARGUMENTS_NOT_ALLOWED),
        (action(timeout_seconds=16.0), PolicyDecisionCode.RESOURCE_LIMIT_EXCEEDED),
        (action(max_output_bytes=65537), PolicyDecisionCode.RESOURCE_LIMIT_EXCEEDED),
    ],
)
def test_read_only_action_denial_cases(action_request, expected):
    result = decision(action_request)
    assert result.allowed is False
    assert result.code == expected


def test_unverified_prerequisites_are_denied():
    request = action(prerequisite_fact_ids=("fact-one",))
    blocked = decision(request)
    assert blocked.code == PolicyDecisionCode.PREREQUISITES_UNVERIFIED
    allowed = decision(request, verified_prerequisite_ids=frozenset({"fact-one"}))
    assert allowed.allowed is True


def test_required_privilege_context_must_be_verified_and_match():
    request = action(required_privilege_context_id="expected")
    assert decision(request).code == PolicyDecisionCode.PRIVILEGE_CONTEXT_UNVERIFIED
    wrong = PrivilegeContext(
        identifier="wrong", uid=1000, euid=1000, gid=1000, egid=1000,
        verified=True, verification_method="synthetic_test",
    )
    assert decision(request, privilege_context=wrong).code == PolicyDecisionCode.PRIVILEGE_CONTEXT_MISMATCH
    matching = replace(wrong, identifier="expected")
    assert decision(request, privilege_context=matching).allowed is True


def test_extended_operation_requires_explicit_selection():
    with pytest.raises(ValueError):
        InspectionPolicy(profile=OperationalProfile.EXTENDED, operation="standalone")
    with pytest.raises(ValueError):
        InspectionPolicy(profile=OperationalProfile.STANDALONE, operation="collect")


def test_transition_is_denied_without_explicit_authorization():
    registration = RegisteredAction(
        name="test_transition",
        executable="/usr/bin/id",
        action_class=ActionClass.PRIVILEGE_TRANSITION,
        allowed_argument_sets=((),),
        allowed_profiles=(OperationalProfile.EXTENDED,),
    )
    request = action(
        name="test_transition", executable="/usr/bin/id", arguments=(),
        prerequisite_fact_ids=("verified-prerequisite",),
    )
    context = PrivilegeContext(
        identifier="synthetic-parent", uid=1000, euid=1000,
        gid=1000, egid=1000, verified=True,
        verification_method="synthetic_test",
    )
    policy = build_default_policy(
        profile=OperationalProfile.EXTENDED, operation="assess-privesc"
    )
    result = decision(
        request, policy, registrations=(registration,),
        privilege_context=context,
        verified_prerequisite_ids=frozenset({"verified-prerequisite"}),
    )
    assert result.allowed is False
    assert result.code == PolicyDecisionCode.AUTHORIZATION_REQUIRED


def test_transition_authorization_is_not_inferred_from_profile():
    authorization = Authorization(
        privilege_transitions_allowed=True,
        authorized_transition_names=frozenset({"test_transition"}),
    )
    assert authorization.permits_transition("test_transition") is False


def test_privileged_read_requires_extended_collect_and_verified_root():
    registration = RegisteredAction(
        name="test_privileged_read", executable="/usr/bin/id",
        action_class=ActionClass.PRIVILEGED_READ,
        allowed_argument_sets=((),),
    )
    request = action(name="test_privileged_read", executable="/usr/bin/id", arguments=())
    standalone = decision(request, registrations=(registration,))
    assert standalone.code == PolicyDecisionCode.OPERATION_RESTRICTED
    extended = build_default_policy(profile=OperationalProfile.EXTENDED, operation="collect")
    assert decision(request, extended, registrations=(registration,)).code == PolicyDecisionCode.PRIVILEGE_CONTEXT_UNVERIFIED
    root = PrivilegeContext(
        identifier="synthetic-root", uid=0, euid=0, gid=0, egid=0,
        verified=True, verification_method="synthetic_test",
    )
    assert decision(request, extended, registrations=(registration,), privilege_context=root).allowed is True


def test_resource_limits_reject_zero_and_negative_values():
    with pytest.raises(ValueError):
        ResourceLimits(max_actions_per_run=0)
    with pytest.raises(ValueError):
        ResourceLimits(max_action_seconds=-1)


def test_registration_rejects_unsafe_executable_and_arguments():
    with pytest.raises(ValueError):
        RegisteredAction(name="bad", executable="uname", action_class=ActionClass.READ_ONLY)
    with pytest.raises(ValueError):
        RegisteredAction(name="bad", executable="/usr/bin/id", action_class=ActionClass.READ_ONLY,
                         allowed_argument_sets=((";id",),))


def test_duplicate_registration_names_are_rejected():
    registration = RegisteredAction(
        name="duplicate", executable="/usr/bin/id", action_class=ActionClass.READ_ONLY
    )
    with pytest.raises(ValueError):
        PolicyEngine(build_default_policy(), actions=(registration, registration))


def test_filesystem_roots_reject_parent_traversal(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    assert is_path_within_roots(str(root / "file"), (str(root),)) is True
    assert is_path_within_roots(str(root / ".." / "outside"), (str(root),)) is False
    assert is_path_within_roots("relative/path", (str(root),)) is False
