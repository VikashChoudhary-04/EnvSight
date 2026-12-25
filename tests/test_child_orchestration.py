"""Fail-closed tests for policy-gated, isolated child orchestration.

No subprocess is launched. Launcher and ingestion are controlled fakes;
real policy evaluation is exercised.
"""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from envsight import child_orchestration as workflow
from envsight.child_evidence import ChildEvidenceError
from envsight.child_launcher import ChildLaunchConfig, ChildLaunchError
from envsight.evidence import EvidenceStore
from envsight.models import EvidenceSource, InspectionAction, OperationalProfile
from envsight.policy import (
    ActionClass, Authorization, PolicyEngine, RegisteredAction,
    build_default_policy,
)

ACTION_NAME = "reviewed_transition"
EXECUTABLE = "/usr/bin/true"
PREREQUISITE = "verified-fact-1"


@pytest.fixture(autouse=True)
def trusted_test_process_identity(monkeypatch):
    """Simulate a matching process; negative tests override this explicitly."""
    monkeypatch.setattr(workflow, "current_process_matches", lambda context: True)


@pytest.fixture
def source_context(unprivileged_context):
    return unprivileged_context


@pytest.fixture
def action(source_context):
    return InspectionAction(
        identifier="action-1", name=ACTION_NAME, executable=EXECUTABLE,
        arguments=(), approved=True, prerequisite_fact_ids=(PREREQUISITE,),
        required_privilege_context_id=source_context.identifier,
        timeout_seconds=1, max_output_bytes=1024,
    )


@pytest.fixture
def engine():
    authorization = Authorization(
        privilege_transitions_allowed=True,
        authorized_transition_names=frozenset({ACTION_NAME}),
        authorization_source="test_fixture", authorization_reference="test-approval",
    )
    policy = build_default_policy(
        profile=OperationalProfile.EXTENDED, operation="assess-privesc",
        authorization=authorization,
    )
    return PolicyEngine(policy, actions=(RegisteredAction(
        name=ACTION_NAME, executable=EXECUTABLE,
        action_class=ActionClass.PRIVILEGE_TRANSITION,
        allowed_argument_sets=((),),
        allowed_profiles=(OperationalProfile.EXTENDED,),
    ),))


@pytest.fixture
def config():
    return ChildLaunchConfig(executable=EXECUTABLE)


def invoke(engine, action, source_context, config, prerequisites=frozenset({PREREQUISITE})):
    return workflow.collect_authorized_child_evidence(
        policy_engine=engine, transition_action=action,
        source_context=source_context, verified_prerequisite_ids=prerequisites,
        helper_config=config,
    )


@pytest.fixture
def launched(monkeypatch):
    calls = []

    class FakeChild:
        def __enter__(self):
            calls.append("enter")
            return self

        def __exit__(self, *args):
            calls.append("exit")

    def launch(_config):
        calls.append("launch")
        return FakeChild()

    monkeypatch.setattr(workflow, "launch_child", launch)
    return calls


def test_success_keeps_evidence_isolated(engine, action, source_context, config, launched, monkeypatch):
    observed = {}
    evidence_result = SimpleNamespace(
        privileged_child_verified=True, privilege_transition_demonstrated=False
    )

    def ingest(*, child, evidence_store, parent_context_id):
        observed["store"] = evidence_store
        observed["parent"] = parent_context_id
        return evidence_result

    monkeypatch.setattr(workflow, "ingest_child_process_status", ingest)
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.VERIFIED_CHILD
    assert result.evidence_store is observed["store"]
    assert isinstance(result.evidence_store, EvidenceStore)
    assert result.evidence_result is evidence_result
    assert observed["parent"] == source_context.identifier
    assert result.privilege_transition_demonstrated is False
    assert launched == ["launch", "enter", "exit"]


@pytest.mark.parametrize("missing", [frozenset(), frozenset({"other"})])
def test_missing_prerequisites_never_launch(engine, action, source_context, config, missing, monkeypatch):
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("launched without prerequisites"))
    result = invoke(engine, action, source_context, config, missing)
    assert result.state == workflow.ChildWorkflowState.BLOCKED
    assert result.evidence_store is None
    assert result.evidence_result is None


def test_empty_action_prerequisites_block(engine, action, source_context, config, monkeypatch):
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    result = invoke(engine, replace(action, prerequisite_fact_ids=()), source_context, config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED


def test_unverified_source_blocks(engine, action, source_context, config, monkeypatch):
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    result = invoke(engine, action, replace(source_context, verified=False), config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED


def test_unregistered_action_blocks(engine, action, source_context, config, monkeypatch):
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    result = invoke(engine, replace(action, name="not_registered"), source_context, config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED


@pytest.mark.parametrize("change", [
    {"approved": False}, {"executable": "/usr/bin/id"},
    {"arguments": ("-a",)}, {"required_privilege_context_id": "wrong"},
])
def test_policy_denial_never_launch(engine, action, source_context, config, change, monkeypatch):
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    result = invoke(engine, replace(action, **change), source_context, config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED
    assert result.privilege_transition_demonstrated is False


def test_default_authorization_denies(engine, action, source_context, config, monkeypatch):
    denied_policy = build_default_policy(
        profile=OperationalProfile.EXTENDED, operation="assess-privesc"
    )
    denied = PolicyEngine(denied_policy, actions=(RegisteredAction(
        name=ACTION_NAME, executable=EXECUTABLE,
        action_class=ActionClass.PRIVILEGE_TRANSITION,
    ),))
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    result = invoke(denied, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED


@pytest.mark.parametrize("exception", [
    ChildLaunchError("unavailable"), OSError("unavailable"), ValueError("invalid")
])
def test_launcher_failure_discards_store(engine, action, source_context, config, exception, monkeypatch):
    def fail(_):
        raise exception

    monkeypatch.setattr(workflow, "launch_child", fail)
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.FAILED
    assert result.evidence_store is None
    assert result.evidence_result is None
    assert result.privilege_transition_demonstrated is False


def test_ingestion_failure_discards_partial_store(engine, action, source_context, config, launched, monkeypatch):
    stores = []

    def fail(*, child, evidence_store, parent_context_id):
        stores.append(evidence_store)
        raise ChildEvidenceError("partial update")

    monkeypatch.setattr(workflow, "ingest_child_process_status", fail)
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.FAILED
    assert stores and isinstance(stores[0], EvidenceStore)
    assert result.evidence_store is None
    assert result.evidence_result is None
    assert launched[-1] == "exit"


@pytest.mark.parametrize("field,bad", [
    ("policy_engine", object()), ("transition_action", object()),
    ("source_context", object()), ("verified_prerequisite_ids", [PREREQUISITE]),
    ("verified_prerequisite_ids", frozenset({123})), ("helper_config", object()),
])
def test_invalid_inputs_rejected_before_launch(engine, action, source_context, config, field, bad, monkeypatch):
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    kwargs = dict(
        policy_engine=engine, transition_action=action,
        source_context=source_context,
        verified_prerequisite_ids=frozenset({PREREQUISITE}), helper_config=config,
    )
    kwargs[field] = bad
    with pytest.raises(TypeError):
        workflow.collect_authorized_child_evidence(**kwargs)


def test_no_transition_claim_even_with_verified_child(engine, action, source_context, config, launched, monkeypatch):
    monkeypatch.setattr(workflow, "ingest_child_process_status", lambda **_: SimpleNamespace(
        privileged_child_verified=True, privilege_transition_demonstrated=False
    ))
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.VERIFIED_CHILD
    assert result.privilege_transition_demonstrated is False


@pytest.mark.parametrize("executable,arguments", [
    ("/usr/bin/id", ()),
    (EXECUTABLE, ("--unexpected",)),
    ("/usr/bin/id", ("--unexpected",)),
])
def test_helper_mismatch_blocks_before_launch(
    engine, action, source_context, executable, arguments, monkeypatch
):
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    config = ChildLaunchConfig(executable=executable, arguments=arguments)
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED
    assert "does not match" in result.reason
    assert result.evidence_store is None
    assert result.evidence_result is None
    assert result.privilege_transition_demonstrated is False


def test_source_identity_mismatch_blocks_before_launch(engine, action, source_context, config, monkeypatch):
    monkeypatch.setattr(workflow, "current_process_matches", lambda _: False)
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED
    assert "does not match" in result.reason


def test_source_identity_exception_fails_closed(engine, action, source_context, config, monkeypatch):
    def unavailable(_):
        raise OSError("kernel identity unavailable")

    monkeypatch.setattr(workflow, "current_process_matches", unavailable)
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED
    assert result.evidence_store is None


def test_source_identity_changes_immediately_before_launch(engine, action, source_context, config, monkeypatch):
    checks = iter((True, False))
    monkeypatch.setattr(workflow, "current_process_matches", lambda _: next(checks))
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.BLOCKED
    assert "changed before child launch" in result.reason
    assert result.evidence_store is None


def test_source_identity_checked_twice_on_success(engine, action, source_context, config, launched, monkeypatch):
    checks = []

    def matches(context):
        checks.append(context.identifier)
        return True

    monkeypatch.setattr(workflow, "current_process_matches", matches)
    monkeypatch.setattr(
        workflow, "ingest_child_process_status",
        lambda **_: SimpleNamespace(
            privileged_child_verified=False,
            privilege_transition_demonstrated=False,
        ),
    )
    result = invoke(engine, action, source_context, config)
    assert result.state == workflow.ChildWorkflowState.VERIFIED_CHILD
    assert checks == [source_context.identifier, source_context.identifier]
    assert launched == ["launch", "enter", "exit"]
    assert result.privilege_transition_demonstrated is False


# Additional failure-path regressions.
@pytest.mark.parametrize("message", [
    "Child collection could not be verified.",
    "Could not ingest authenticated child evidence; discard this run's store.",
])
def test_child_evidence_errors_return_failed_without_leaking_store(
    engine, action, source_context, config, launched, monkeypatch, message
):
    captured = []

    def fail(*, child, evidence_store, parent_context_id):
        captured.append(evidence_store)
        raise ChildEvidenceError(message)

    monkeypatch.setattr(workflow, "ingest_child_process_status", fail)
    result = invoke(engine, action, source_context, config)
    assert result.state is workflow.ChildWorkflowState.FAILED
    assert result.evidence_store is None
    assert result.evidence_result is None
    assert result.privilege_transition_demonstrated is False
    assert len(captured) == 1
    assert launched == ["launch", "enter", "exit"]


def test_failed_ingestion_does_not_return_partially_written_observations(
    engine, action, source_context, config, launched, monkeypatch
):
    captured = []

    def fail(*, child, evidence_store, parent_context_id):
        captured.append(evidence_store)
        evidence_store.add_observation(
            category="child_process_security",
            subject="child-process:synthetic",
            attribute="NoNewPrivs",
            value="1",
            source=EvidenceSource(
                source_type="authenticated_child_procfs",
                locator="/proc/self/status",
                collector="child_process_security_status",
                privilege_context_id="synthetic-context",
            ),
        )
        raise ChildEvidenceError("simulated failure after first observation")

    monkeypatch.setattr(workflow, "ingest_child_process_status", fail)
    result = invoke(engine, action, source_context, config)
    assert result.state is workflow.ChildWorkflowState.FAILED
    assert result.evidence_store is None
    assert result.evidence_result is None
    assert len(captured[0].snapshot()["observations"]) == 1
    assert launched == ["launch", "enter", "exit"]


def test_failure_reason_does_not_expose_child_error_details(
    engine, action, source_context, config, launched, monkeypatch
):
    secret = "synthetic-private-child-payload"

    def fail(**kwargs):
        raise ChildEvidenceError(secret)

    monkeypatch.setattr(workflow, "ingest_child_process_status", fail)
    result = invoke(engine, action, source_context, config)
    assert result.state is workflow.ChildWorkflowState.FAILED
    assert secret not in result.reason
    assert "ChildEvidenceError" in result.reason
    assert result.evidence_store is None


def test_blocked_action_never_invokes_ingestion(engine, action, source_context, config, monkeypatch):
    monkeypatch.setattr(workflow, "launch_child", lambda _: pytest.fail("unexpected launch"))
    monkeypatch.setattr(workflow, "ingest_child_process_status", lambda **_: pytest.fail("unexpected ingestion"))
    result = invoke(engine, replace(action, approved=False), source_context, config)
    assert result.state is workflow.ChildWorkflowState.BLOCKED
    assert result.evidence_store is None
    assert result.evidence_result is None
