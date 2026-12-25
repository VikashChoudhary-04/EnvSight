"""Regression tests for presentation-only authenticated child dataset attachment.

No child is launched, no authorization is granted, and no privilege transition
is attempted. Synthetic records exercise the trusted integration boundary.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from envsight.child_dataset_integration import (
    ChildDatasetIntegrationError,
    attach_verified_child_evidence,
)
from envsight.child_evidence import ChildEvidenceResult
from envsight.child_orchestration import ChildWorkflowResult, ChildWorkflowState
from envsight.evidence import EvidenceStore
from envsight.models import (
    AnalysisDataset,
    EvidenceSource,
    OperationalProfile,
    PrivilegeContext,
    ValidationState,
)


FIELDS = {
    "Pid": "43210",
    "Uid": "1000\t1000\t1000\t1000",
    "Gid": "1000\t1000\t1000\t1000",
    "CapEff": "0000000000000000",
    "NoNewPrivs": "1",
    "Seccomp": "2",
}


def _context(identifier: str, *, parent: str | None = None, euid: int = 1000):
    return PrivilegeContext(
        identifier=identifier,
        uid=1000,
        euid=euid,
        gid=1000,
        egid=1000,
        groups=(),
        verification_method="test_kernel_attestation",
        verified=True,
        parent_context_id=parent,
    )


def _dataset():
    dataset = AnalysisDataset(
        schema_version="1.0",
        run_id="test-run",
        profile=OperationalProfile.EXTENDED,
        operation="assess-privesc",
        started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:00:01Z",
    )
    dataset.privilege_contexts.append(_context("parent"))
    dataset.metadata["privileged_transition_demonstrated"] = False
    dataset.metadata["child_workflow"] = {"status": "not_configured", "attempted": False}
    return dataset


def _workflow(*, euid: int = 1000, values: dict[str, str] | None = None):
    context = _context("child", parent="parent", euid=euid)
    store = EvidenceStore()
    source = EvidenceSource(
        source_type="authenticated_child_procfs",
        locator="/proc/self/status",
        collector="child_process_security_status",
        privilege_context_id=context.identifier,
    )
    observation_ids = []
    evidence_ids = []
    fact_ids = []
    for attribute, value in (FIELDS if values is None else values).items():
        observation = store.add_observation(
            category="child_process_security",
            subject="child-process:43210:123456",
            attribute=attribute,
            value=value,
            source=source,
            validation=ValidationState.VERIFIED,
        )
        evidence = store.normalize_observation(observation.identifier)
        fact = store.add_observed_fact(evidence.identifier)
        observation_ids.append(observation.identifier)
        evidence_ids.append(evidence.identifier)
        fact_ids.append(fact.identifier)
    result = ChildEvidenceResult(
        privilege_context=context,
        observation_ids=tuple(observation_ids),
        evidence_ids=tuple(evidence_ids),
        fact_ids=tuple(fact_ids),
        collection_request_id="request_123",
        privileged_child_verified=euid == 0,
        privilege_transition_demonstrated=False,
    )
    return ChildWorkflowResult(
        state=ChildWorkflowState.VERIFIED_CHILD,
        reason="Authenticated child collection verified; no transition demonstrated.",
        evidence_store=store,
        evidence_result=result,
        privilege_transition_demonstrated=False,
    )


def _reject(dataset, workflow):
    before = dataset.metadata.copy(), tuple(dataset.observations), tuple(dataset.privilege_contexts)
    with pytest.raises(ChildDatasetIntegrationError):
        attach_verified_child_evidence(dataset=dataset, workflow_result=workflow)
    assert (dataset.metadata, tuple(dataset.observations), tuple(dataset.privilege_contexts)) == before


def test_success_attaches_records_without_mutating_inputs():
    dataset, workflow = _dataset(), _workflow()
    original_snapshot = workflow.evidence_store.snapshot()
    merged = attach_verified_child_evidence(dataset=dataset, workflow_result=workflow)
    assert merged is not dataset
    assert len(merged.observations) == len(FIELDS)
    assert len(merged.evidence) == len(FIELDS)
    assert len(merged.facts) == len(FIELDS)
    assert len(merged.privilege_contexts) == 2
    assert merged.privilege_contexts[-1].parent_context_id == "parent"
    assert all(item.source.privilege_context_id == "child" for item in merged.observations)
    assert merged.metadata["child_workflow"]["status"] == "verified_child"
    assert merged.metadata["child_workflow"]["attempted"] is True
    assert merged.metadata["privileged_transition_demonstrated"] is False
    assert dataset.observations == []
    assert len(dataset.privilege_contexts) == 1
    assert dataset.metadata["child_workflow"]["status"] == "not_configured"
    assert workflow.evidence_store.snapshot() == original_snapshot


def test_verified_root_child_is_not_a_transition():
    merged = attach_verified_child_evidence(dataset=_dataset(), workflow_result=_workflow(euid=0))
    assert merged.privilege_contexts[-1].euid == 0
    assert merged.metadata["child_workflow"]["privileged_child_verified"] is True
    assert merged.metadata["child_workflow"]["privilege_transition_demonstrated"] is False
    assert merged.metadata["privileged_transition_demonstrated"] is False


@pytest.mark.parametrize("state", [ChildWorkflowState.BLOCKED, ChildWorkflowState.FAILED])
def test_unsuccessful_workflows_are_rejected(state):
    _reject(_dataset(), replace(_workflow(), state=state))


def test_missing_collection_result_or_store_is_rejected():
    _reject(_dataset(), replace(_workflow(), evidence_result=None))
    _reject(_dataset(), replace(_workflow(), evidence_store=None))


def test_transition_claims_are_rejected_at_both_boundaries():
    workflow = _workflow()
    _reject(_dataset(), replace(workflow, privilege_transition_demonstrated=True))
    _reject(_dataset(), replace(workflow, evidence_result=replace(
        workflow.evidence_result, privilege_transition_demonstrated=True
    )))


def test_missing_or_incorrect_parent_is_rejected():
    workflow = _workflow()
    _reject(_dataset(), replace(workflow, evidence_result=replace(
        workflow.evidence_result,
        privilege_context=replace(workflow.evidence_result.privilege_context, parent_context_id="missing"),
    )))


def test_inconsistent_privileged_status_is_rejected():
    workflow = _workflow()
    _reject(_dataset(), replace(workflow, evidence_result=replace(
        workflow.evidence_result, privileged_child_verified=True
    )))


def test_missing_required_field_is_rejected():
    values = dict(FIELDS)
    values.pop("Seccomp")
    _reject(_dataset(), _workflow(values=values))


def test_unapproved_field_is_rejected():
    values = dict(FIELDS)
    values["Unexpected"] = "untrusted"
    _reject(_dataset(), _workflow(values=values))


def test_withdrawn_observation_is_rejected():
    workflow = _workflow()
    workflow.evidence_store.withdraw_observation(workflow.evidence_result.observation_ids[0])
    _reject(_dataset(), workflow)


def test_withdrawn_evidence_is_rejected():
    workflow = _workflow()
    workflow.evidence_store.withdraw_evidence(workflow.evidence_result.evidence_ids[0])
    _reject(_dataset(), workflow)


def test_mismatched_references_are_rejected():
    workflow = _workflow()
    _reject(_dataset(), replace(workflow, evidence_result=replace(
        workflow.evidence_result,
        observation_ids=workflow.evidence_result.observation_ids[:-1],
    )))


def test_duplicate_references_are_rejected():
    workflow = _workflow()
    _reject(_dataset(), replace(workflow, evidence_result=replace(
        workflow.evidence_result,
        fact_ids=workflow.evidence_result.fact_ids[:-1] + (workflow.evidence_result.fact_ids[0],),
    )))


def test_existing_dataset_record_conflict_is_rejected():
    dataset, workflow = _dataset(), _workflow()
    dataset.observations.append(workflow.evidence_store.get_observation(
        workflow.evidence_result.observation_ids[0]
    ))
    _reject(dataset, workflow)


def test_duplicate_child_context_is_rejected():
    dataset, workflow = _dataset(), _workflow()
    dataset.privilege_contexts.append(workflow.evidence_result.privilege_context)
    _reject(dataset, workflow)


def test_existing_transition_claim_is_rejected():
    dataset = _dataset()
    dataset.metadata["privileged_transition_demonstrated"] = True
    _reject(dataset, _workflow())


def test_invalid_top_level_inputs_are_rejected():
    with pytest.raises(TypeError):
        attach_verified_child_evidence(dataset=object(), workflow_result=_workflow())
    with pytest.raises(TypeError):
        attach_verified_child_evidence(dataset=_dataset(), workflow_result=object())
