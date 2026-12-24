
"""
EnvSight — Evidence Integrity and Provenance Tests.

Tests the EvidenceStore lifecycle:

    Observation
        -> Normalized Evidence
        -> Observed Fact
        -> Derived Fact
        -> Recursive Dependency

Coverage includes:

- Observation creation and retrieval.
- Evidence normalization.
- Observed fact creation.
- Deterministic identifiers.
- Duplicate observation handling.
- Multiple independent evidence sources.
- Fact status and validation.
- Hypothesis isolation.
- Derived fact provenance.
- Multiple supporting justifications.
- Contradiction tracking.
- Evidence withdrawal.
- Observation withdrawal.
- Recursive fact retraction.
- Alternative support preservation.
- Snapshot consistency.
- Read-only lookup behavior.

Security and correctness requirements:

1. Evidence must never be fabricated by normalization.
2. Hypotheses must not be treated as verified observations.
3. Derived facts must retain their reasoning provenance.
4. Circular reasoning must not establish a fact.
5. Withdrawn evidence must not remain active support.
6. Contradictory values must not be silently discarded.
7. Independent support must survive unrelated withdrawal.
8. Store snapshots must not expose mutable internal state.
9. Identifiers must be stable for equivalent inputs.
10. Evidence operations must not require system access.

All tests operate entirely on synthetic in-memory records.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest

from envsight.evidence import EvidenceStore
from envsight.models import (
    EvidenceSource,
    Fact,
    FactStatus,
    ValidationState,
    stable_identifier,
)


def add_observed(
    store: EvidenceStore,
    source: EvidenceSource,
    *,
    subject: str,
    predicate: str,
    value: object,
    validation: ValidationState = ValidationState.VERIFIED,
) -> tuple[str, str, Fact]:
    """
    Create one observed fact through the production lifecycle.

    Returns the observation ID, evidence ID, and observed fact.
    """
    observation = store.add_observation(
        category="synthetic_test",
        subject=subject,
        attribute=predicate,
        value=value,
        source=source,
        validation=validation,
    )

    evidence = store.normalize_observation(
        observation.identifier
    )

    fact = store.add_observed_fact(
        evidence.identifier
    )

    return (
        observation.identifier,
        evidence.identifier,
        fact,
    )


@pytest.fixture
def verified_source() -> EvidenceSource:
    """Return a deterministic synthetic evidence source."""
    return EvidenceSource(
        source_type="test_fixture",
        locator="fixture://verified-source",
        collector="pytest_evidence",
        collected_at="2026-01-01T00:00:00+00:00",
    )


@pytest.fixture
def independent_source() -> EvidenceSource:
    """Return an independent source for provenance tests."""
    return EvidenceSource(
        source_type="test_fixture",
        locator="fixture://independent-source",
        collector="pytest_evidence_secondary",
        collected_at="2026-01-01T00:00:01+00:00",
    )


# ---------------------------------------------------------------------
# Observation lifecycle
# ---------------------------------------------------------------------

def test_add_observation_returns_record(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """Creating an observation must return its typed record."""
    observation = evidence_store.add_observation(
        category="identity",
        subject="synthetic-process",
        attribute="effective_uid",
        value=1000,
        source=verified_source,
        validation=ValidationState.VERIFIED,
    )

    assert observation.identifier
    assert observation.subject == "synthetic-process"
    assert observation.attribute == "effective_uid"
    assert observation.value == 1000
    assert observation.validation == ValidationState.VERIFIED


def test_observation_can_be_retrieved(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """Stored observations must remain retrievable by identifier."""
    observation = evidence_store.add_observation(
        category="system",
        subject="synthetic-host",
        attribute="kernel_release",
        value="6.1-test",
        source=verified_source,
    )

    retrieved = evidence_store.get_observation(
        observation.identifier
    )

    assert retrieved == observation


def test_observation_preserves_source(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """An observation must retain its exact source provenance."""
    observation = evidence_store.add_observation(
        category="system",
        subject="synthetic-host",
        attribute="architecture",
        value="x86_64",
        source=verified_source,
    )

    assert observation.source == verified_source


def test_equivalent_observations_have_stable_identity(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """Equivalent observations should have stable identifiers."""
    arguments = {
        "category": "system",
        "subject": "synthetic-host",
        "attribute": "architecture",
        "value": "x86_64",
        "source": verified_source,
    }

    first = evidence_store.add_observation(**arguments)
    second = evidence_store.add_observation(**arguments)

    assert first.identifier == second.identifier


def test_distinct_values_do_not_share_observation_identity(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """Different observed values must remain distinguishable."""
    first = evidence_store.add_observation(
        category="security",
        subject="synthetic-host",
        attribute="security_mode",
        value="enabled",
        source=verified_source,
    )

    second = evidence_store.add_observation(
        category="security",
        subject="synthetic-host",
        attribute="security_mode",
        value="disabled",
        source=verified_source,
    )

    assert first.identifier != second.identifier


# ---------------------------------------------------------------------
# Evidence normalization
# ---------------------------------------------------------------------

def test_normalization_creates_evidence(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """An observation must normalize into evidence."""
    observation = evidence_store.add_observation(
        category="system",
        subject="synthetic-host",
        attribute="kernel_release",
        value="6.1-test",
        source=verified_source,
    )

    evidence = evidence_store.normalize_observation(
        observation.identifier
    )

    assert evidence.identifier
    assert evidence.subject == observation.subject
    assert evidence.predicate == observation.attribute
    assert evidence.value == observation.value
    assert observation.identifier in evidence.observation_ids


def test_normalization_is_idempotent(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """Repeated normalization must not fabricate extra evidence."""
    observation = evidence_store.add_observation(
        category="system",
        subject="synthetic-host",
        attribute="architecture",
        value="x86_64",
        source=verified_source,
    )

    first = evidence_store.normalize_observation(
        observation.identifier
    )

    second = evidence_store.normalize_observation(
        observation.identifier
    )

    assert first.identifier == second.identifier


def test_independent_sources_preserve_provenance(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
    independent_source: EvidenceSource,
) -> None:
    """
    Equivalent evidence from separate sources must preserve
    the ability to identify both observations.
    """
    first = evidence_store.add_observation(
        category="system",
        subject="synthetic-host",
        attribute="architecture",
        value="x86_64",
        source=verified_source,
    )

    second = evidence_store.add_observation(
        category="system",
        subject="synthetic-host",
        attribute="architecture",
        value="x86_64",
        source=independent_source,
    )

    normalized_first = evidence_store.normalize_observation(
        first.identifier
    )

    normalized_second = evidence_store.normalize_observation(
        second.identifier
    )

    assert normalized_first.identifier == (
        normalized_second.identifier
    )

    supporting = evidence_store.supporting_observations(
        normalized_first.identifier
    )

    identifiers = {
        observation.identifier
        for observation in supporting
    }

    assert first.identifier in identifiers
    assert second.identifier in identifiers


# ---------------------------------------------------------------------
# Observed facts
# ---------------------------------------------------------------------

def test_observed_fact_is_grounded(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """An observed fact must reference its supporting evidence."""
    _, evidence_id, fact = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="kernel_release",
        value="6.1-test",
    )

    assert fact.status == FactStatus.OBSERVED
    assert evidence_id in fact.evidence_ids
    assert fact.active is True


def test_observed_fact_is_retrievable(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """A created fact must be available by its identifier."""
    _, _, fact = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="architecture",
        value="x86_64",
    )

    assert evidence_store.get_fact(
        fact.identifier
    ) == fact


def test_find_facts_filters_by_subject_and_predicate(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """Fact lookup must not return unrelated subjects or predicates."""
    add_observed(
        evidence_store,
        verified_source,
        subject="host-a",
        predicate="kernel_release",
        value="6.1",
    )

    add_observed(
        evidence_store,
        verified_source,
        subject="host-b",
        predicate="kernel_release",
        value="5.15",
    )

    add_observed(
        evidence_store,
        verified_source,
        subject="host-a",
        predicate="architecture",
        value="x86_64",
    )

    facts = evidence_store.find_facts(
        "host-a",
        "kernel_release",
    )

    assert len(facts) == 1
    assert facts[0].value == "6.1"


# ---------------------------------------------------------------------
# Hypothesis isolation
# ---------------------------------------------------------------------

def test_hypothesis_has_distinct_status(
    evidence_store: EvidenceStore,
) -> None:
    """A hypothesis must never be classified as observed evidence."""
    hypothesis = evidence_store.add_hypothesis(
        subject="synthetic-host",
        predicate="possible_misconfiguration",
        value=True,
    )

    assert hypothesis.status == FactStatus.HYPOTHESIS
    assert hypothesis.evidence_ids == ()


def test_hypotheses_are_excluded_from_default_fact_search(
    evidence_store: EvidenceStore,
) -> None:
    """Default grounded-fact searches must exclude hypotheses."""
    evidence_store.add_hypothesis(
        subject="synthetic-host",
        predicate="possible_misconfiguration",
        value=True,
    )

    facts = evidence_store.find_facts(
        "synthetic-host",
        "possible_misconfiguration",
    )

    assert facts == ()


def test_hypotheses_can_be_explicitly_requested(
    evidence_store: EvidenceStore,
) -> None:
    """A caller may request hypotheses without promoting them."""
    hypothesis = evidence_store.add_hypothesis(
        subject="synthetic-host",
        predicate="possible_misconfiguration",
        value=True,
    )

    facts = evidence_store.find_facts(
        "synthetic-host",
        "possible_misconfiguration",
        include_hypotheses=True,
    )

    assert any(
        fact.identifier == hypothesis.identifier
        for fact in facts
    )


# ---------------------------------------------------------------------
# Derived facts and recursive dependencies
# ---------------------------------------------------------------------

def test_derived_fact_records_justification(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """A derived conclusion must retain its reasoning support."""
    _, _, premise = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-process",
        predicate="no_new_privileges",
        value=True,
    )

    derived = evidence_store.add_derived_fact(
        subject="synthetic-process",
        predicate="restricted_execution",
        value=True,
        rule_id="test.restriction_rule",
        premise_fact_ids=(premise.identifier,),
    )

    assert derived.status == FactStatus.DERIVED
    assert derived.active is True
    assert derived.justification_ids

    justification = evidence_store.get_justification(
        derived.justification_ids[0]
    )

    assert justification.rule_id == (
        "test.restriction_rule"
    )

    assert premise.identifier in (
        justification.premise_fact_ids
    )


def test_recursive_derivation_supports_multiple_levels(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """A derived fact may support another grounded conclusion."""
    _, _, original = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-process",
        predicate="no_new_privileges",
        value=True,
    )

    first = evidence_store.add_derived_fact(
        subject="synthetic-process",
        predicate="restricted_execution",
        value=True,
        rule_id="test.first",
        premise_fact_ids=(original.identifier,),
    )

    second = evidence_store.add_derived_fact(
        subject="synthetic-process",
        predicate="multiple_restrictions",
        value=True,
        rule_id="test.second",
        premise_fact_ids=(first.identifier,),
    )

    assert first.active is True
    assert second.active is True
    assert second.status == FactStatus.DERIVED


def test_hypothesis_cannot_be_used_as_verified_support(
    evidence_store: EvidenceStore,
) -> None:
    """Ungrounded hypotheses must not establish derived facts."""
    hypothesis = evidence_store.add_hypothesis(
        subject="synthetic-process",
        predicate="possible_restriction",
        value=True,
    )

    try:
        derived = evidence_store.add_derived_fact(
            subject="synthetic-process",
            predicate="confirmed_restriction",
            value=True,
            rule_id="test.invalid_hypothesis_support",
            premise_fact_ids=(hypothesis.identifier,),
        )
    except (ValueError, KeyError):
        return

    assert derived.active is False


def test_unknown_premise_cannot_establish_derived_fact(
    evidence_store: EvidenceStore,
) -> None:
    """A nonexistent premise must not produce an active conclusion."""
    try:
        derived = evidence_store.add_derived_fact(
            subject="synthetic-host",
            predicate="unsupported_conclusion",
            value=True,
            rule_id="test.missing_premise",
            premise_fact_ids=("nonexistent-fact",),
        )
    except (ValueError, KeyError):
        return

    assert derived.active is False


# ---------------------------------------------------------------------
# Contradiction handling
# ---------------------------------------------------------------------

def test_conflicting_values_are_preserved(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
    independent_source: EvidenceSource,
) -> None:
    """Contradictory observations must not overwrite one another."""
    add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="security_mode",
        value="enabled",
    )

    add_observed(
        evidence_store,
        independent_source,
        subject="synthetic-host",
        predicate="security_mode",
        value="disabled",
    )

    facts = evidence_store.find_facts(
        "synthetic-host",
        "security_mode",
    )

    values = {fact.value for fact in facts}

    assert values == {"enabled", "disabled"}


def test_contradiction_records_conflicting_fact_ids(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
    independent_source: EvidenceSource,
) -> None:
    """Contradiction metadata must identify the conflicting facts."""
    _, _, first = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="security_mode",
        value="enabled",
    )

    _, _, second = add_observed(
        evidence_store,
        independent_source,
        subject="synthetic-host",
        predicate="security_mode",
        value="disabled",
    )

    contradictions = evidence_store.contradictions()

    assert any(
        first.identifier in item.conflicting_fact_ids
        and second.identifier in item.conflicting_fact_ids
        for item in contradictions
    )


# ---------------------------------------------------------------------
# Evidence withdrawal and recursive retraction
# ---------------------------------------------------------------------

def test_withdrawing_observation_deactivates_sole_support(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """Removing the only observation must invalidate its evidence."""
    observation_id, evidence_id, fact = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="kernel_release",
        value="6.1-test",
    )

    evidence_store.withdraw_observation(
        observation_id
    )

    assert evidence_store.is_evidence_active(
        evidence_id
    ) is False

    current = evidence_store.get_fact(
        fact.identifier
    )

    assert current.active is False


def test_withdrawing_evidence_deactivates_observed_fact(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """An observed fact cannot remain active without evidence."""
    _, evidence_id, fact = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="architecture",
        value="x86_64",
    )

    evidence_store.withdraw_evidence(
        evidence_id
    )

    current = evidence_store.get_fact(
        fact.identifier
    )

    assert current.active is False


def test_recursive_retraction_reaches_dependent_facts(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """
    Retracting original evidence must invalidate dependent
    conclusions through multiple reasoning levels.
    """
    observation_id, _, original = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-process",
        predicate="no_new_privileges",
        value=True,
    )

    first = evidence_store.add_derived_fact(
        subject="synthetic-process",
        predicate="restricted_execution",
        value=True,
        rule_id="test.first",
        premise_fact_ids=(original.identifier,),
    )

    second = evidence_store.add_derived_fact(
        subject="synthetic-process",
        predicate="restriction_chain",
        value=True,
        rule_id="test.second",
        premise_fact_ids=(first.identifier,),
    )

    evidence_store.withdraw_observation(
        observation_id
    )

    assert evidence_store.get_fact(
        original.identifier
    ).active is False

    assert evidence_store.get_fact(
        first.identifier
    ).active is False

    assert evidence_store.get_fact(
        second.identifier
    ).active is False


def test_independent_observation_preserves_evidence(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
    independent_source: EvidenceSource,
) -> None:
    """
    Withdrawing one source must not invalidate equivalent
    evidence still supported by an independent observation.
    """
    first_observation, evidence_id, fact = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="architecture",
        value="x86_64",
    )

    second_observation, second_evidence_id, _ = (
        add_observed(
            evidence_store,
            independent_source,
            subject="synthetic-host",
            predicate="architecture",
            value="x86_64",
        )
    )

    assert evidence_id == second_evidence_id

    evidence_store.withdraw_observation(
        first_observation
    )

    assert evidence_store.is_evidence_active(
        evidence_id
    ) is True

    supporting = evidence_store.supporting_observations(
        evidence_id,
        active_only=True,
    )

    identifiers = {
        observation.identifier
        for observation in supporting
    }

    assert second_observation in identifiers
    assert first_observation not in identifiers
    assert evidence_store.get_fact(fact.identifier).active is True


def test_alternative_justification_preserves_derived_fact(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
    independent_source: EvidenceSource,
) -> None:
    """
    A conclusion with two independent justifications must
    survive the withdrawal of only one supporting premise.
    """
    first_observation, _, first = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="source_a",
        value=True,
    )

    _, _, second = add_observed(
        evidence_store,
        independent_source,
        subject="synthetic-host",
        predicate="source_b",
        value=True,
    )

    first_conclusion = evidence_store.add_derived_fact(
        subject="synthetic-host",
        predicate="combined_conclusion",
        value=True,
        rule_id="test.support_a",
        premise_fact_ids=(first.identifier,),
    )

    second_conclusion = evidence_store.add_derived_fact(
        subject="synthetic-host",
        predicate="combined_conclusion",
        value=True,
        rule_id="test.support_b",
        premise_fact_ids=(second.identifier,),
    )

    assert first_conclusion.identifier == (
        second_conclusion.identifier
    )

    evidence_store.withdraw_observation(
        first_observation
    )

    current = evidence_store.get_fact(
        first_conclusion.identifier
    )

    assert current.active is True


def test_withdrawing_justification_retracts_sole_derivation(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """A derived fact without active justifications must retract."""
    _, _, premise = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="source",
        value=True,
    )

    derived = evidence_store.add_derived_fact(
        subject="synthetic-host",
        predicate="derived",
        value=True,
        rule_id="test.single_justification",
        premise_fact_ids=(premise.identifier,),
    )

    evidence_store.withdraw_justification(
        derived.justification_ids[0]
    )

    assert evidence_store.get_fact(
        derived.identifier
    ).active is False


# ---------------------------------------------------------------------
# Snapshot integrity
# ---------------------------------------------------------------------

def test_snapshot_contains_core_record_collections(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """The store snapshot must expose its core record groups."""
    add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="architecture",
        value="x86_64",
    )

    snapshot = evidence_store.snapshot()

    for key in (
        "observations",
        "evidence",
        "facts",
        "justifications",
        "contradictions",
    ):
        assert key in snapshot


def test_snapshot_is_not_a_mutable_internal_reference(
    evidence_store: EvidenceStore,
    verified_source: EvidenceSource,
) -> None:
    """
    Mutating a returned snapshot must not modify stored facts.

    Snapshots may be dictionaries or serialized representations,
    but they must not expose mutable internal indexes.
    """
    _, _, fact = add_observed(
        evidence_store,
        verified_source,
        subject="synthetic-host",
        predicate="architecture",
        value="x86_64",
    )

    snapshot = evidence_store.snapshot()

    snapshot["facts"].clear()

    assert evidence_store.get_fact(
        fact.identifier
    ) is not None


def test_stable_identifier_is_deterministic() -> None:
    """Equivalent identifier inputs must produce identical IDs."""
    first = stable_identifier(
        "fact",
        "synthetic-host",
        "architecture",
        "x86_64",
    )

    second = stable_identifier(
        "fact",
        "synthetic-host",
        "architecture",
        "x86_64",
    )

    assert first == second


def test_stable_identifier_distinguishes_values() -> None:
    """Different values must not accidentally share an identifier."""
    first = stable_identifier(
        "fact",
        "synthetic-host",
        "security_mode",
        "enabled",
    )

    second = stable_identifier(
        "fact",
        "synthetic-host",
        "security_mode",
        "disabled",
    )

    assert first != second
