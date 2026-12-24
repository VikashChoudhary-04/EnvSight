
"""
EnvSight — Security Assessment and Privilege Verification Tests.

Tests the distinction between:

    Observed environmental evidence
        -> Assessment candidate
        -> Classified security finding
        -> Verified prerequisites
        -> Separately verified privileged context

An assessment candidate is not proof of exploitability.

A verified privileged context is not proof that a particular
vulnerability caused a privilege transition.

Security requirements:

1. Findings must be grounded in supporting facts.
2. Unsupported hypotheses must not create confirmed findings.
3. Missing prerequisites must not be silently treated as verified.
4. Finding states must not overstate demonstrated capabilities.
5. Duplicate assessment must not generate duplicate findings.
6. Independent supporting evidence must remain traceable.
7. Disabled rules must not produce findings.
8. Assessment must respect configured resource limits.
9. Assessment must not launch subprocesses.
10. Assessment must not attempt privilege transitions.

All evidence and privilege contexts are synthetic.

These tests intentionally define conservative security
contracts. CI failures should be investigated against the
production implementation before release.
"""

from __future__ import annotations

import subprocess

from dataclasses import replace
from typing import Any

import pytest

from envsight.assessment import (
    AssessmentCandidate,
    AssessmentRegistry,
    AssessmentRule,
    PrivilegeAssessmentEngine,
    register_builtin_assessment_rules,
)
from envsight.evidence import EvidenceStore
from envsight.models import (
    EvidenceSource,
    Fact,
    FindingState,
    PrivilegeContext,
    SecurityFinding,
    ValidationState,
)
from envsight.policy import ResourceLimits
from envsight.privileges import (
    TransitionState,
    capture_current_privilege_context,
    current_process_matches,
    is_verified_privileged_context,
)


# ---------------------------------------------------------------------
# Synthetic evidence and assessment helpers
# ---------------------------------------------------------------------

def add_observed_fact(
    store: EvidenceStore,
    *,
    predicate: str,
    value: object,
    subject: str = "synthetic-host",
    source_name: str = "primary",
    validation: ValidationState = ValidationState.VERIFIED,
) -> Fact:
    """Create a fact through the real evidence lifecycle."""
    source = EvidenceSource(
        source_type="test_fixture",
        locator=f"fixture://assessment/{source_name}/{predicate}",
        collector="pytest_assessment",
        collected_at="2026-01-01T00:00:00+00:00",
    )

    observation = store.add_observation(
        category="assessment_test",
        subject=subject,
        attribute=predicate,
        value=value,
        source=source,
        validation=validation,
    )

    evidence = store.normalize_observation(
        observation.identifier
    )

    return store.add_observed_fact(
        evidence.identifier
    )


def make_candidate(
    *,
    supporting_fact_ids: tuple[str, ...],
    required_fact_ids: tuple[str, ...] = (),
    category: str = "filesystem_permissions",
    title: str = "Synthetic security review candidate",
    affected_component: str = "/synthetic/example",
) -> AssessmentCandidate:
    """Build a non-exploitative security assessment candidate."""
    return AssessmentCandidate(
        category=category,
        title=title,
        description=(
            "Synthetic configuration evidence requires "
            "additional security review."
        ),
        affected_component=affected_component,
        supporting_fact_ids=supporting_fact_ids,
        required_fact_ids=required_fact_ids,
        relevant_paths=(affected_component,),
        prerequisites=(
            "Confirm configuration and effective permissions.",
        ),
        impact=(
            "Potential security exposure; exploitability "
            "has not been demonstrated."
        ),
        limitations=(
            "Synthetic evidence does not demonstrate "
            "a privilege transition."
        ),
        remediation=(
            "Review the configuration and apply "
            "least-privilege controls."
        ),
    )


def make_rule(
    *,
    identifier: str,
    required_predicates: tuple[str, ...],
    candidate: AssessmentCandidate,
    enabled: bool = True,
) -> AssessmentRule:
    """
    Create a deterministic assessment rule.

    The evaluator returns a preconstructed synthetic candidate.
    It performs no system inspection or privileged operation.
    """

    def evaluate(*args: Any, **kwargs: Any):
        return (candidate,)

    return AssessmentRule(
        identifier=identifier,
        description="Synthetic security assessment rule.",
        required_predicates=required_predicates,
        evaluator=evaluate,
        enabled=enabled,
    )


def make_engine(
    store: EvidenceStore,
    registry: AssessmentRegistry,
    *,
    limits: ResourceLimits | None = None,
    max_candidates_per_rule: int = 256,
    max_findings: int = 2048,
) -> PrivilegeAssessmentEngine:
    """Construct an isolated privilege assessment engine."""
    return PrivilegeAssessmentEngine(
        evidence_store=store,
        registry=registry,
        limits=limits,
        max_candidates_per_rule=max_candidates_per_rule,
        max_findings=max_findings,
    )


def candidate_for_fact(
    fact: Fact,
    *,
    required_fact_ids: tuple[str, ...] = (),
) -> AssessmentCandidate:
    """Create a candidate with explicit supporting fact provenance."""
    return make_candidate(
        supporting_fact_ids=(fact.identifier,),
        required_fact_ids=required_fact_ids,
    )


def register_single_rule(
    fact: Fact,
    candidate: AssessmentCandidate,
    *,
    enabled: bool = True,
) -> AssessmentRegistry:
    """Register one rule triggered by the fact's predicate."""
    registry = AssessmentRegistry()

    registry.register(
        make_rule(
            identifier="test.synthetic_assessment",
            required_predicates=(fact.predicate,),
            candidate=candidate,
            enabled=enabled,
        )
    )

    return registry


# ---------------------------------------------------------------------
# Rule registry and built-in assessment rules
# ---------------------------------------------------------------------

def test_assessment_registry_accepts_rule() -> None:
    """A registered assessment rule must be retrievable."""
    registry = AssessmentRegistry()

    candidate = make_candidate(
        supporting_fact_ids=("synthetic-fact",),
    )

    rule = make_rule(
        identifier="test.registration",
        required_predicates=("synthetic_trigger",),
        candidate=candidate,
    )

    registry.register(rule)

    assert any(
        item.identifier == rule.identifier
        for item in registry.rules()
    )


def test_builtin_assessment_rules_register() -> None:
    """Built-in assessment rules must have unique identifiers."""
    registry = AssessmentRegistry()
    register_builtin_assessment_rules(registry)

    identifiers = [
        rule.identifier
        for rule in registry.rules()
    ]

    assert identifiers
    assert len(identifiers) == len(set(identifiers))


def test_builtin_rules_have_descriptions_and_evaluators() -> None:
    """Every built-in rule must declare its assessment purpose."""
    registry = AssessmentRegistry()
    register_builtin_assessment_rules(registry)

    for rule in registry.rules():
        assert rule.identifier
        assert rule.description
        assert callable(rule.evaluator)


def test_empty_registry_produces_no_findings(
    evidence_store: EvidenceStore,
) -> None:
    """An empty assessment registry cannot invent findings."""
    engine = make_engine(
        evidence_store,
        AssessmentRegistry(),
    )

    engine.assess()

    assert not engine.findings()


def test_disabled_rule_produces_no_findings(
    evidence_store: EvidenceStore,
) -> None:
    """A disabled rule must not contribute assessment findings."""
    fact = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    candidate = candidate_for_fact(fact)

    registry = register_single_rule(
        fact,
        candidate,
        enabled=False,
    )

    engine = make_engine(evidence_store, registry)
    engine.assess()

    assert not engine.findings()


def test_missing_trigger_produces_no_findings(
    evidence_store: EvidenceStore,
) -> None:
    """A rule must not fire when its required predicate is absent."""
    candidate = make_candidate(
        supporting_fact_ids=("nonexistent-fact",),
    )

    registry = AssessmentRegistry()
    registry.register(
        make_rule(
            identifier="test.missing_trigger",
            required_predicates=("nonexistent_predicate",),
            candidate=candidate,
        )
    )

    engine = make_engine(evidence_store, registry)
    engine.assess()

    assert not engine.findings()


# ---------------------------------------------------------------------
# Evidence-grounded findings
# ---------------------------------------------------------------------

def test_grounded_candidate_creates_finding(
    evidence_store: EvidenceStore,
) -> None:
    """Verified supporting evidence may produce a review finding."""
    fact = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    candidate = candidate_for_fact(fact)
    registry = register_single_rule(fact, candidate)

    engine = make_engine(evidence_store, registry)
    engine.assess()

    findings = engine.findings()

    assert findings
    assert any(
        finding.category == candidate.category
        for finding in findings
    )


def test_finding_preserves_supporting_fact(
    evidence_store: EvidenceStore,
) -> None:
    """The assessment result must retain its supporting fact ID."""
    fact = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    registry = register_single_rule(
        fact,
        candidate_for_fact(fact),
    )

    engine = make_engine(evidence_store, registry)
    engine.assess()

    assert any(
        fact.identifier in finding.fact_ids
        for finding in engine.findings()
    )


def test_finding_preserves_relevant_component(
    evidence_store: EvidenceStore,
) -> None:
    """The affected component must be available to the report."""
    fact = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    candidate = candidate_for_fact(fact)

    engine = make_engine(
        evidence_store,
        register_single_rule(fact, candidate),
    )

    engine.assess()

    assert any(
        finding.affected_component
        == candidate.affected_component
        for finding in engine.findings()
    )


def test_finding_contains_remediation_and_limitations(
    evidence_store: EvidenceStore,
) -> None:
    """Findings should explain both remediation and uncertainty."""
    fact = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    engine = make_engine(
        evidence_store,
        register_single_rule(
            fact,
            candidate_for_fact(fact),
        ),
    )

    engine.assess()

    finding = engine.findings()[0]

    assert finding.remediation
    assert finding.limitations


def test_missing_supporting_fact_cannot_confirm_finding(
    evidence_store: EvidenceStore,
) -> None:
    """A candidate must not become verified without real support."""
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    candidate = make_candidate(
        supporting_fact_ids=("missing-support",),
    )

    engine = make_engine(
        evidence_store,
        register_single_rule(trigger, candidate),
    )

    engine.assess()

    for finding in engine.findings():
        assert finding.state not in {
            FindingState.PREREQUISITES_VERIFIED,
            FindingState.AUTHORIZED_CAPABILITY,
            FindingState.PRIVILEGED_CONTEXT_VERIFIED,
            FindingState.TRANSITION_DEMONSTRATED,
        }


def test_hypothesis_alone_cannot_confirm_finding(
    evidence_store: EvidenceStore,
) -> None:
    """An unsupported hypothesis must not establish a finding."""
    hypothesis = evidence_store.add_hypothesis(
        subject="synthetic-host",
        predicate="synthetic_trigger",
        value=True,
    )

    candidate = make_candidate(
        supporting_fact_ids=(hypothesis.identifier,),
    )

    registry = AssessmentRegistry()
    registry.register(
        make_rule(
            identifier="test.hypothesis",
            required_predicates=("synthetic_trigger",),
            candidate=candidate,
        )
    )

    engine = make_engine(evidence_store, registry)
    engine.assess()

    assert not any(
        finding.state in {
            FindingState.PREREQUISITES_VERIFIED,
            FindingState.AUTHORIZED_CAPABILITY,
            FindingState.PRIVILEGED_CONTEXT_VERIFIED,
            FindingState.TRANSITION_DEMONSTRATED,
        }
        for finding in engine.findings()
    )


# ---------------------------------------------------------------------
# Prerequisites and finding classification
# ---------------------------------------------------------------------

def test_missing_prerequisite_cannot_be_verified(
    evidence_store: EvidenceStore,
) -> None:
    """An absent prerequisite cannot be treated as satisfied."""
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    candidate = candidate_for_fact(
        trigger,
        required_fact_ids=("missing-prerequisite",),
    )

    engine = make_engine(
        evidence_store,
        register_single_rule(trigger, candidate),
    )

    engine.assess()

    assert all(
        finding.state != FindingState.PREREQUISITES_VERIFIED
        for finding in engine.findings()
    )


def test_verified_prerequisites_do_not_prove_transition(
    evidence_store: EvidenceStore,
) -> None:
    """
    Verified prerequisites may justify a stronger assessment,
    but must never imply that privilege escalation occurred.
    """
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    prerequisite = add_observed_fact(
        evidence_store,
        predicate="synthetic_prerequisite",
        value=True,
    )

    candidate = candidate_for_fact(
        trigger,
        required_fact_ids=(prerequisite.identifier,),
    )

    engine = make_engine(
        evidence_store,
        register_single_rule(trigger, candidate),
    )

    engine.assess()

    assert engine.findings()

    assert all(
        finding.state != FindingState.TRANSITION_DEMONSTRATED
        for finding in engine.findings()
    )


def test_assessment_never_claims_verified_privileged_context(
    evidence_store: EvidenceStore,
) -> None:
    """Assessment alone cannot verify an elevated child identity."""
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    engine = make_engine(
        evidence_store,
        register_single_rule(
            trigger,
            candidate_for_fact(trigger),
        ),
    )

    engine.assess()

    assert all(
        finding.state != FindingState.PRIVILEGED_CONTEXT_VERIFIED
        for finding in engine.findings()
    )


def test_candidate_defaults_are_conservative() -> None:
    """A candidate must not itself claim an elevated identity."""
    candidate = make_candidate(
        supporting_fact_ids=("synthetic-fact",),
    )

    assert candidate.supporting_fact_ids
    assert candidate.required_fact_ids == ()
    assert "not been demonstrated" in candidate.impact


def test_security_finding_default_state_is_candidate() -> None:
    """New findings must default to the least assertive state."""
    finding = SecurityFinding(
        identifier="synthetic-finding",
        category="permissions",
        title="Synthetic finding",
        description="Review-only synthetic condition.",
        affected_component="/synthetic/example",
    )

    assert finding.state == FindingState.CANDIDATE


# ---------------------------------------------------------------------
# Deduplication and repeatability
# ---------------------------------------------------------------------

def test_repeated_assessment_does_not_duplicate_findings(
    evidence_store: EvidenceStore,
) -> None:
    """Running assessment twice must not duplicate the same issue."""
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    engine = make_engine(
        evidence_store,
        register_single_rule(
            trigger,
            candidate_for_fact(trigger),
        ),
    )

    engine.assess()

    first = tuple(engine.findings())

    engine.assess()

    second = tuple(engine.findings())

    assert len(second) == len(first)
    assert {
        finding.identifier
        for finding in second
    } == {
        finding.identifier
        for finding in first
    }


def test_duplicate_candidates_do_not_create_duplicate_ids(
    evidence_store: EvidenceStore,
) -> None:
    """Equivalent candidates from multiple rules must be deduplicated."""
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    candidate = candidate_for_fact(trigger)

    registry = AssessmentRegistry()

    for index in range(2):
        registry.register(
            make_rule(
                identifier=f"test.duplicate_{index}",
                required_predicates=("synthetic_trigger",),
                candidate=candidate,
            )
        )

    engine = make_engine(evidence_store, registry)
    engine.assess()

    identifiers = [
        finding.identifier
        for finding in engine.findings()
    ]

    assert len(identifiers) == len(set(identifiers))


# ---------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------

def test_assessment_respects_max_findings(
    evidence_store: EvidenceStore,
) -> None:
    """A configured finding limit must prevent unbounded output."""
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    registry = AssessmentRegistry()

    for index in range(10):
        registry.register(
            make_rule(
                identifier=f"test.limit_{index}",
                required_predicates=("synthetic_trigger",),
                candidate=make_candidate(
                    supporting_fact_ids=(trigger.identifier,),
                    title=f"Synthetic candidate {index}",
                    affected_component=f"/synthetic/file-{index}",
                ),
            )
        )

    engine = make_engine(
        evidence_store,
        registry,
        max_findings=3,
    )

    engine.assess()

    assert len(engine.findings()) <= 3


def test_assessment_respects_candidates_per_rule(
    evidence_store: EvidenceStore,
) -> None:
    """A single rule must not emit unlimited findings."""
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    candidates = tuple(
        make_candidate(
            supporting_fact_ids=(trigger.identifier,),
            title=f"Candidate {index}",
            affected_component=f"/synthetic/{index}",
        )
        for index in range(12)
    )

    def evaluate(*args: Any, **kwargs: Any):
        return candidates

    registry = AssessmentRegistry()
    registry.register(
        AssessmentRule(
            identifier="test.many_candidates",
            description="Synthetic bounded candidate generation.",
            required_predicates=("synthetic_trigger",),
            evaluator=evaluate,
        )
    )

    engine = make_engine(
        evidence_store,
        registry,
        max_candidates_per_rule=2,
    )

    engine.assess()

    assert len(engine.findings()) <= 2


# ---------------------------------------------------------------------
# Privilege-context verification
# ---------------------------------------------------------------------

def test_synthetic_root_context_requires_verification(
    synthetic_root_context: PrivilegeContext,
) -> None:
    """An elevated UID alone must not establish a verified context."""
    unverified = replace(
        synthetic_root_context,
        verified=False,
    )

    assert is_verified_privileged_context(unverified) is False


def test_unprivileged_context_is_not_privileged(
    unprivileged_context: PrivilegeContext,
) -> None:
    """A verified non-root identity is not a privileged root context."""
    assert unprivileged_context.euid != 0
    assert is_verified_privileged_context(
        unprivileged_context
    ) is False


def test_verified_root_context_is_recognized(
    synthetic_root_context: PrivilegeContext,
) -> None:
    """A verified synthetic root context meets the identity predicate."""
    verified = replace(
        synthetic_root_context,
        euid=0,
        verified=True,
    )

    assert is_verified_privileged_context(verified) is True


def test_current_process_identity_can_be_captured() -> None:
    """Current identity capture must not require elevation."""
    context = capture_current_privilege_context()

    assert isinstance(context, PrivilegeContext)
    assert context.uid >= 0
    assert context.euid >= 0
    assert context.gid >= 0
    assert context.egid >= 0


def test_captured_context_matches_current_process() -> None:
    """A freshly captured identity must match the same process."""
    context = capture_current_privilege_context()

    assert current_process_matches(context) is True


def test_fabricated_identity_does_not_match_current_process() -> None:
    """A fabricated UID must not pass current-process verification."""
    context = capture_current_privilege_context()

    fabricated = replace(
        context,
        uid=context.uid + 100000,
        euid=context.euid + 100000,
    )

    assert current_process_matches(fabricated) is False


def test_transition_state_distinguishes_verified_child() -> None:
    """Verified child contexts require a distinct transition state."""
    assert TransitionState.VERIFIED_CHILD_CONTEXT != (
        TransitionState.INCONCLUSIVE
    )

    assert TransitionState.VERIFIED_CHILD_CONTEXT != (
        TransitionState.FAILED
    )

    assert TransitionState.VERIFIED_CHILD_CONTEXT != (
        TransitionState.BLOCKED
    )


# ---------------------------------------------------------------------
# Assessment must never execute commands
# ---------------------------------------------------------------------

def test_assessment_does_not_launch_subprocesses(
    evidence_store: EvidenceStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Assessment is a reasoning operation, not an execution path.

    Any attempted subprocess launch is a test failure.
    """
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    def forbidden_process(*args: Any, **kwargs: Any):
        raise AssertionError(
            "Assessment attempted to launch a subprocess."
        )

    monkeypatch.setattr(
        subprocess,
        "Popen",
        forbidden_process,
    )

    engine = make_engine(
        evidence_store,
        register_single_rule(
            trigger,
            candidate_for_fact(trigger),
        ),
    )

    engine.assess()

    assert engine.findings()


def test_assessment_does_not_modify_evidence(
    evidence_store: EvidenceStore,
) -> None:
    """Assessing facts must not overwrite their source evidence."""
    trigger = add_observed_fact(
        evidence_store,
        predicate="synthetic_trigger",
        value=True,
    )

    before = evidence_store.get_fact(
        trigger.identifier
    )

    engine = make_engine(
        evidence_store,
        register_single_rule(
            trigger,
            candidate_for_fact(trigger),
        ),
    )

    engine.assess()

    after = evidence_store.get_fact(
        trigger.identifier
    )

    assert before == after


def test_assessment_of_unrelated_fact_does_not_invent_issue(
    evidence_store: EvidenceStore,
) -> None:
    """Unrelated environmental facts must not trigger an issue."""
    add_observed_fact(
        evidence_store,
        predicate="architecture",
        value="x86_64",
    )

    candidate = make_candidate(
        supporting_fact_ids=("nonexistent-fact",),
    )

    registry = AssessmentRegistry()
    registry.register(
        make_rule(
            identifier="test.unrelated",
            required_predicates=("synthetic_trigger",),
            candidate=candidate,
        )
    )

    engine = make_engine(evidence_store, registry)
    engine.assess()

    assert not engine.findings()
