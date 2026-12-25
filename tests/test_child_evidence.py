"""Regression tests for authenticated child evidence ingestion.

These tests never elevate privileges or launch a process. The authenticated
collection boundary is replaced with deterministic results; protocol and
kernel-identity checks are covered by their dedicated test modules.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from envsight import child_evidence
from envsight.child_collection import ChildCollectionError, VerifiedChildCollection
from envsight.child_identity import VerifiedChildIdentity
from envsight.child_launcher import LaunchedChild
from envsight.evidence import EvidenceStore
from envsight.models import ValidationState


def _identity(*, euid: int = 1000) -> VerifiedChildIdentity:
    return VerifiedChildIdentity(
        pid=43210, uid=1000, euid=euid, suid=1000, fsuid=euid,
        gid=1000, egid=1000, sgid=1000, fsgid=1000,
        start_time_ticks=123456,
    )


def _collection(*, euid: int = 1000, fields=None) -> VerifiedChildCollection:
    identity = _identity(euid=euid)
    values = {
        "Pid": "43210", "Uid": f"1000\t{euid}\t1000\t{euid}",
        "Gid": "1000\t1000\t1000\t1000", "Groups": "1000",
        "NoNewPrivs": "1", "Seccomp": "2", "Seccomp_filters": "1",
        "CapInh": "0000000000000000", "CapPrm": "0000000000000000",
        "CapEff": "0000000000000000", "CapBnd": "0000000000000000",
        "CapAmb": "0000000000000000",
    }
    if fields is not None:
        values = fields
    return VerifiedChildCollection(
        operation="process_security_status", identity=identity,
        request_id="request_123", fields=values,
        source="/proc/self/status", privileged=euid == 0,
    )


@pytest.fixture
def child(monkeypatch):
    # Avoid running LaunchedChild.__init__: its process ownership is not
    # relevant to testing the evidence adapter's normalization boundary.
    instance = object.__new__(LaunchedChild)
    monkeypatch.setattr(child_evidence, "collect_child_process_status", lambda value: _collection())
    return instance


def test_ingestion_records_observations_evidence_and_facts(child):
    store = EvidenceStore()
    result = child_evidence.ingest_child_process_status(
        child=child, evidence_store=store, parent_context_id="parent-123"
    )
    assert len(result.observation_ids) == 12
    assert len(result.evidence_ids) == 12
    assert len(result.fact_ids) == 12
    assert len(set(result.observation_ids)) == 12
    assert len(set(result.evidence_ids)) == 12
    assert len(set(result.fact_ids)) == 12
    assert result.collection_request_id == "request_123"
    assert result.privilege_context.parent_context_id == "parent-123"
    assert result.privilege_context.verified is True
    assert result.privilege_context.euid == 1000
    assert result.privileged_child_verified is False
    assert result.privilege_transition_demonstrated is False

    for observation_id, evidence_id, fact_id in zip(
        result.observation_ids, result.evidence_ids, result.fact_ids
    ):
        observation = store.get_observation(observation_id)
        evidence = store.get_evidence(evidence_id)
        fact = store.get_fact(fact_id)
        assert observation.validation == ValidationState.VERIFIED
        assert observation.source.source_type == "authenticated_child_procfs"
        assert observation.source.locator == "/proc/self/status"
        assert observation.source.privilege_context_id == result.privilege_context.identifier
        assert observation.identifier in evidence.observation_ids
        assert evidence.identifier in fact.evidence_ids
        assert fact.active


def test_verified_root_does_not_imply_transition(child, monkeypatch):
    monkeypatch.setattr(child_evidence, "collect_child_process_status", lambda _: _collection(euid=0))
    result = child_evidence.ingest_child_process_status(child=child, evidence_store=EvidenceStore())
    assert result.privileged_child_verified is True
    assert result.privilege_context.euid == 0
    assert result.privilege_transition_demonstrated is False


def test_missing_optional_fields_are_not_invented(child, monkeypatch):
    values = {"Pid": "43210", "Uid": "1000 1000 1000 1000", "Gid": "1000 1000 1000 1000", "NoNewPrivs": "0", "Seccomp": "0", "CapEff": "0"}
    monkeypatch.setattr(child_evidence, "collect_child_process_status", lambda _: _collection(fields=values))
    store = EvidenceStore()
    result = child_evidence.ingest_child_process_status(child=child, evidence_store=store)
    assert len(result.observation_ids) == len(values)
    assert {store.get_observation(item).attribute for item in result.observation_ids} == set(values)


def test_unapproved_fields_are_not_recorded(child, monkeypatch):
    values = dict(_collection().fields)
    values["Unexpected"] = "do not ingest"
    monkeypatch.setattr(child_evidence, "collect_child_process_status", lambda _: _collection(fields=values))
    result = child_evidence.ingest_child_process_status(child=child, evidence_store=EvidenceStore())
    assert len(result.observation_ids) == 12


@pytest.mark.parametrize(
    "failure_message",
    [
        "Unmatched or unsuccessful child response.",
        "Child kernel identity changed during collection.",
        "Child collection could not be verified.",
    ],
)
def test_collector_failure_is_wrapped_and_store_remains_empty(
    child, monkeypatch, failure_message
):
    """Protocol and identity failures must reach orchestration as one error type."""
    def fail(_):
        raise ChildCollectionError(failure_message)

    monkeypatch.setattr(child_evidence, "collect_child_process_status", fail)
    store = EvidenceStore()
    with pytest.raises(child_evidence.ChildEvidenceError) as captured:
        child_evidence.ingest_child_process_status(child=child, evidence_store=store)

    assert isinstance(captured.value.__cause__, ChildCollectionError)
    assert failure_message not in str(captured.value)
    assert store.snapshot()["observations"] == []
    assert store.snapshot()["facts"] == []


def test_unexpected_collector_programming_error_is_not_misclassified(child, monkeypatch):
    """Unexpected errors are not silently converted to authentication failures."""
    def fail(_):
        raise RuntimeError("synthetic programming error")

    monkeypatch.setattr(child_evidence, "collect_child_process_status", fail)
    store = EvidenceStore()
    with pytest.raises(RuntimeError, match="synthetic programming error"):
        child_evidence.ingest_child_process_status(child=child, evidence_store=store)
    assert store.snapshot()["observations"] == []


def test_privilege_context_construction_failure_is_wrapped(child, monkeypatch):
    """A failed context construction must never produce accepted evidence."""
    def fail_context(*args, **kwargs):
        raise ValueError("synthetic invalid context")

    monkeypatch.setattr(child_evidence, "_context_from_collection", fail_context)
    store = EvidenceStore()
    with pytest.raises(child_evidence.ChildEvidenceError) as captured:
        child_evidence.ingest_child_process_status(child=child, evidence_store=store)
    assert isinstance(captured.value.__cause__, ValueError)
    assert "synthetic invalid context" not in str(captured.value)
    assert store.snapshot()["observations"] == []


def test_evidence_source_construction_failure_is_wrapped(child, monkeypatch):
    """A source/provenance failure must not leave normalized observations."""
    def fail_source(*args, **kwargs):
        raise ValueError("synthetic invalid provenance")

    monkeypatch.setattr(child_evidence, "EvidenceSource", fail_source)
    store = EvidenceStore()
    with pytest.raises(child_evidence.ChildEvidenceError) as captured:
        child_evidence.ingest_child_process_status(child=child, evidence_store=store)
    assert isinstance(captured.value.__cause__, ValueError)
    assert store.snapshot()["observations"] == []



@pytest.mark.parametrize("bad_parent", ["", 42, False, [], {}])
def test_rejects_invalid_parent_context_id(child, bad_parent):
    with pytest.raises(ValueError):
        child_evidence.ingest_child_process_status(
            child=child, evidence_store=EvidenceStore(), parent_context_id=bad_parent
        )


def test_rejects_invalid_child():
    with pytest.raises(TypeError):
        child_evidence.ingest_child_process_status(child=object(), evidence_store=EvidenceStore())


def test_rejects_invalid_store(child):
    with pytest.raises(TypeError):
        child_evidence.ingest_child_process_status(child=child, evidence_store=object())


def test_storage_error_is_wrapped_and_partial_store_must_be_discarded(child, monkeypatch):
    store = EvidenceStore()
    original = store.add_observation
    calls = 0

    def fail_after_one(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("storage failed")
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "add_observation", fail_after_one)
    with pytest.raises(child_evidence.ChildEvidenceError, match="discard this run's store"):
        child_evidence.ingest_child_process_status(child=child, evidence_store=store)
    assert len(store.snapshot()["observations"]) == 1


def test_context_identity_contains_process_start_time(child, monkeypatch):
    first = child_evidence.ingest_child_process_status(child=child, evidence_store=EvidenceStore())
    original = _collection()
    altered = replace(original, identity=replace(original.identity, start_time_ticks=123457))
    monkeypatch.setattr(child_evidence, "collect_child_process_status", lambda _: altered)
    second = child_evidence.ingest_child_process_status(child=child, evidence_store=EvidenceStore())
    assert first.privilege_context.identifier != second.privilege_context.identifier


def test_context_identity_contains_request_id(child, monkeypatch):
    first = child_evidence.ingest_child_process_status(child=child, evidence_store=EvidenceStore())
    monkeypatch.setattr(child_evidence, "collect_child_process_status", lambda _: replace(_collection(), request_id="request_456"))
    second = child_evidence.ingest_child_process_status(child=child, evidence_store=EvidenceStore())
    assert first.privilege_context.identifier != second.privilege_context.identifier


def test_no_supplementary_groups_are_claimed_without_independent_attestation(child):
    result = child_evidence.ingest_child_process_status(child=child, evidence_store=EvidenceStore())
    assert result.privilege_context.groups == ()
