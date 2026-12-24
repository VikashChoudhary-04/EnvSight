
"""
EnvSight — Recursive Reasoning Engine Tests.

Tests evidence-grounded inference, recursive dependencies,
fixed-point convergence, and resource-bound reasoning.

Core correctness requirements:

1. Observed evidence may support derived facts.
2. Derived facts may support additional derived facts.
3. Every derived conclusion must retain its justification.
4. Unsupported hypotheses must not establish conclusions.
5. Duplicate inference must not generate unlimited facts.
6. Circular reasoning must not establish unsupported facts.
7. Multiple independent supports must be preserved.
8. Withdrawing evidence must retract unsupported conclusions.
9. Reasoning must terminate within configured limits.
10. Rule evaluation must not execute operating-system commands.

These tests use synthetic in-memory evidence only.

The tests intentionally include cross-rule recursion and
resource-limit scenarios to expose integration defects
between RuleRegistry, ReasoningEngine, and EvidenceStore.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

import pytest

from envsight.evidence import EvidenceStore
from envsight.models import (
    EvidenceSource,
    Fact,
    FactStatus,
    ValidationState,
)
from envsight.policy import ResourceLimits
from envsight.reasoning import (
    FactCondition,
    InferenceRule,
    ReasoningEngine,
    RuleConclusion,
    RuleRegistry,
    register_builtin_rules,
)


def observe(
    store: EvidenceStore,
    source: EvidenceSource,
    *,
    subject: str,
    predicate: str,
    value: object,
    validation: ValidationState = ValidationState.VERIFIED,
) -> tuple[str, Fact]:
    """Create grounded observed evidence and return its fact."""
    observation = store.add_observation(
        category="reasoning_test",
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

    return observation.identifier, fact


def make_rule(
    *,
    identifier: str,
    input_predicate: str,
    output_predicate: str,
    input_value: object = True,
    output_value: object = True,
    enabled: bool = True,
) -> InferenceRule:
    """
    Create a deterministic one-premise inference rule.

    The evaluator accepts the matched fact binding and emits
    a conclusion on the same subject.
    """

    def evaluate(bindings):
        fact = bindings["premise"]

        if fact.value != input_value:
            return ()

        return (
            RuleConclusion(
                subject=fact.subject,
                predicate=output_predicate,
                value=output_value,
            ),
        )

    return InferenceRule(
        identifier=identifier,
        description=f"{input_predicate} implies {output_predicate}",
        conditions=(
            FactCondition(
                variable="premise",
                predicate=input_predicate,
            ),
        ),
        evaluator=evaluate,
        enabled=enabled,
    )


def make_engine(
    store: EvidenceStore,
    registry: RuleRegistry,
    limits: ResourceLimits | None = None,
) -> ReasoningEngine:
    """Construct a bounded reasoning engine for synthetic tests."""
    return ReasoningEngine(
        evidence_store=store,
        registry=registry,
        limits=limits,
    )


@pytest.fixture
def reasoning_source() -> EvidenceSource:
    """Provide deterministic provenance for reasoning tests."""
    return EvidenceSource(
        source_type="test_fixture",
        locator="fixture://reasoning",
        collector="pytest_reasoning",
        collected_at="2026-01-01T00:00:00+00:00",
    )


@pytest.fixture
def second_reasoning_source() -> EvidenceSource:
    """Provide independent provenance for alternative support."""
    return EvidenceSource(
        source_type="test_fixture",
        locator="fixture://reasoning-secondary",
        collector="pytest_reasoning_secondary",
        collected_at="2026-01-01T00:00:01+00:00",
    )


# ---------------------------------------------------------------------
# Rule registration
# ---------------------------------------------------------------------

def test_rule_registry_accepts_valid_rule() -> None:
    """A valid inference rule must be retrievable by identifier."""
    registry = RuleRegistry()

    rule = make_rule(
        identifier="test.rule_a",
        input_predicate="fact_a",
        output_predicate="fact_b",
    )

    registry.register(rule)

    assert registry.get("test.rule_a") == rule
    assert "test.rule_a" in registry.identifiers()


def test_builtin_rules_register_without_duplicates() -> None:
    """Built-in reasoning rules must have unique identifiers."""
    registry = RuleRegistry()
    register_builtin_rules(registry)

    identifiers = registry.identifiers()

    assert identifiers
    assert len(identifiers) == len(set(identifiers))


def test_disabled_rule_does_not_infer(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """Disabled rules must not produce conclusions."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()
    registry.register(
        make_rule(
            identifier="test.disabled",
            input_predicate="fact_a",
            output_predicate="fact_b",
            enabled=False,
        )
    )

    make_engine(evidence_store, registry).run()

    assert evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    ) == ()


# ---------------------------------------------------------------------
# Grounded inference
# ---------------------------------------------------------------------

def test_single_rule_derives_fact(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """A grounded premise must support a matching conclusion."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()
    registry.register(
        make_rule(
            identifier="test.a_to_b",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    statistics = make_engine(
        evidence_store,
        registry,
    ).run()

    derived = evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    )

    assert derived
    assert any(
        fact.status == FactStatus.DERIVED
        and fact.value is True
        and fact.active
        for fact in derived
    )

    assert statistics.new_facts >= 1


def test_nonmatching_value_does_not_infer(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """A rule must respect its evaluator's value condition."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=False,
    )

    registry = RuleRegistry()
    registry.register(
        make_rule(
            identifier="test.requires_true",
            input_predicate="fact_a",
            output_predicate="fact_b",
            input_value=True,
        )
    )

    make_engine(evidence_store, registry).run()

    assert evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    ) == ()


def test_derived_fact_preserves_rule_provenance(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """Derived facts must retain the rule and premise identifiers."""
    _, premise = observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()
    registry.register(
        make_rule(
            identifier="test.provenance",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    make_engine(evidence_store, registry).run()

    derived = evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    )[0]

    assert derived.justification_ids

    justification = evidence_store.get_justification(
        derived.justification_ids[0]
    )

    assert justification.rule_id == "test.provenance"
    assert premise.identifier in justification.premise_fact_ids


# ---------------------------------------------------------------------
# Recursive inference
# ---------------------------------------------------------------------

def test_two_level_recursive_inference(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """A derived fact must be usable as a later rule premise."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()

    registry.register(
        make_rule(
            identifier="test.a_to_b",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    registry.register(
        make_rule(
            identifier="test.b_to_c",
            input_predicate="fact_b",
            output_predicate="fact_c",
        )
    )

    statistics = make_engine(
        evidence_store,
        registry,
    ).run()

    assert evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    )

    assert evidence_store.find_facts(
        "synthetic-process",
        "fact_c",
    )

    assert statistics.new_facts >= 2


def test_three_level_recursive_inference(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """Reasoning must support more than one recursive dependency."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()

    for source, target in (
        ("fact_a", "fact_b"),
        ("fact_b", "fact_c"),
        ("fact_c", "fact_d"),
    ):
        registry.register(
            make_rule(
                identifier=f"test.{source}_to_{target}",
                input_predicate=source,
                output_predicate=target,
            )
        )

    make_engine(evidence_store, registry).run()

    final_facts = evidence_store.find_facts(
        "synthetic-process",
        "fact_d",
    )

    assert final_facts
    assert final_facts[0].active is True


def test_rule_registration_order_does_not_break_recursion(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """A later iteration must resolve rules registered out of order."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()

    registry.register(
        make_rule(
            identifier="test.b_to_c",
            input_predicate="fact_b",
            output_predicate="fact_c",
        )
    )

    registry.register(
        make_rule(
            identifier="test.a_to_b",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    make_engine(evidence_store, registry).run()

    assert evidence_store.find_facts(
        "synthetic-process",
        "fact_c",
    )


# ---------------------------------------------------------------------
# Fixed-point convergence and deduplication
# ---------------------------------------------------------------------

def test_reasoning_reaches_fixed_point(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """A finite inference chain must eventually stop changing."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()
    registry.register(
        make_rule(
            identifier="test.a_to_b",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    statistics = make_engine(
        evidence_store,
        registry,
    ).run()

    assert statistics.reached_fixed_point is True
    assert statistics.resource_limit_reached is False


def test_repeated_reasoning_does_not_duplicate_facts(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """Running the engine twice must not duplicate conclusions."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()
    registry.register(
        make_rule(
            identifier="test.a_to_b",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    engine = make_engine(
        evidence_store,
        registry,
    )

    engine.run()

    before = evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    )

    engine.run()

    after = evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    )

    assert len(before) == 1
    assert len(after) == 1
    assert before[0].identifier == after[0].identifier


def test_self_referential_rule_does_not_grow_indefinitely(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """A rule that reproduces its input must not loop forever."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()
    registry.register(
        make_rule(
            identifier="test.self_reference",
            input_predicate="fact_a",
            output_predicate="fact_a",
        )
    )

    statistics = make_engine(
        evidence_store,
        registry,
    ).run()

    facts = evidence_store.find_facts(
        "synthetic-process",
        "fact_a",
    )

    assert len(facts) <= 2
    assert statistics.iterations <= 64


# ---------------------------------------------------------------------
# Unsupported and circular reasoning
# ---------------------------------------------------------------------

def test_hypothesis_does_not_trigger_grounded_rule(
    evidence_store: EvidenceStore,
) -> None:
    """A hypothesis alone must not activate grounded inference."""
    evidence_store.add_hypothesis(
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()
    registry.register(
        make_rule(
            identifier="test.hypothesis_rejected",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    make_engine(evidence_store, registry).run()

    assert evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    ) == ()


def test_ungrounded_cycle_does_not_create_facts(
    evidence_store: EvidenceStore,
) -> None:
    """Two mutually dependent rules cannot bootstrap evidence."""
    registry = RuleRegistry()

    registry.register(
        make_rule(
            identifier="test.a_to_b",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    registry.register(
        make_rule(
            identifier="test.b_to_a",
            input_predicate="fact_b",
            output_predicate="fact_a",
        )
    )

    make_engine(evidence_store, registry).run()

    assert evidence_store.find_facts(
        "synthetic-process",
        "fact_a",
    ) == ()

    assert evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    ) == ()


def test_grounded_cycle_does_not_create_unbounded_facts(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """
    A cycle with an observed starting fact must remain bounded.

    The observed fact is valid; the engine must not invent
    infinitely many new facts from the same dependency loop.
    """
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()

    registry.register(
        make_rule(
            identifier="test.a_to_b",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    registry.register(
        make_rule(
            identifier="test.b_to_a",
            input_predicate="fact_b",
            output_predicate="fact_a",
        )
    )

    statistics = make_engine(
        evidence_store,
        registry,
    ).run()

    assert statistics.iterations <= 64

    assert len(evidence_store.find_facts(
        "synthetic-process",
        "fact_a",
    )) <= 2

    assert len(evidence_store.find_facts(
        "synthetic-process",
        "fact_b",
    )) <= 1


# ---------------------------------------------------------------------
# Independent support and retraction
# ---------------------------------------------------------------------

def test_alternative_rule_support_is_preserved(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
    second_reasoning_source: EvidenceSource,
) -> None:
    """Two independent premises may justify one conclusion."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    observe(
        evidence_store,
        second_reasoning_source,
        subject="synthetic-process",
        predicate="fact_b",
        value=True,
    )

    registry = RuleRegistry()

    registry.register(
        make_rule(
            identifier="test.a_to_c",
            input_predicate="fact_a",
            output_predicate="fact_c",
        )
    )

    registry.register(
        make_rule(
            identifier="test.b_to_c",
            input_predicate="fact_b",
            output_predicate="fact_c",
        )
    )

    make_engine(evidence_store, registry).run()

    conclusions = evidence_store.find_facts(
        "synthetic-process",
        "fact_c",
    )

    assert len(conclusions) == 1
    assert len(conclusions[0].justification_ids) >= 2


def test_withdrawal_retracts_recursive_conclusion(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
) -> None:
    """Removing the sole premise must retract dependent facts."""
    observation_id, _ = observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()

    registry.register(
        make_rule(
            identifier="test.a_to_b",
            input_predicate="fact_a",
            output_predicate="fact_b",
        )
    )

    registry.register(
        make_rule(
            identifier="test.b_to_c",
            input_predicate="fact_b",
            output_predicate="fact_c",
        )
    )

    make_engine(evidence_store, registry).run()

    conclusion = evidence_store.find_facts(
        "synthetic-process",
        "fact_c",
    )[0]

    evidence_store.withdraw_observation(
        observation_id
    )

    assert evidence_store.get_fact(
        conclusion.identifier
    ).active is False


def test_alternative_support_survives_withdrawal(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
    second_reasoning_source: EvidenceSource,
) -> None:
    """A conclusion must survive while independent support remains."""
    first_observation, _ = observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    observe(
        evidence_store,
        second_reasoning_source,
        subject="synthetic-process",
        predicate="fact_b",
        value=True,
    )

    registry = RuleRegistry()

    registry.register(
        make_rule(
            identifier="test.a_to_c",
            input_predicate="fact_a",
            output_predicate="fact_c",
        )
    )

    registry.register(
        make_rule(
            identifier="test.b_to_c",
            input_predicate="fact_b",
            output_predicate="fact_c",
        )
    )

    make_engine(evidence_store, registry).run()

    conclusion = evidence_store.find_facts(
        "synthetic-process",
        "fact_c",
    )[0]

    evidence_store.withdraw_observation(
        first_observation
    )

    assert evidence_store.get_fact(
        conclusion.identifier
    ).active is True


# ---------------------------------------------------------------------
# Resource boundaries
# ---------------------------------------------------------------------

def test_reasoning_respects_iteration_limit(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
    resource_limits: ResourceLimits,
) -> None:
    """Recursive evaluation must respect configured iteration bounds."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_0",
        value=True,
    )

    registry = RuleRegistry()

    for index in range(10):
        registry.register(
            make_rule(
                identifier=f"test.chain_{index}",
                input_predicate=f"fact_{index}",
                output_predicate=f"fact_{index + 1}",
            )
        )

    limits = replace(
        resource_limits,
        max_reasoning_iterations=2,
    )

    statistics = make_engine(
        evidence_store,
        registry,
        limits,
    ).run()

    assert statistics.iterations <= 2


def test_reasoning_respects_fact_limit(
    evidence_store: EvidenceStore,
    reasoning_source: EvidenceSource,
    resource_limits: ResourceLimits,
) -> None:
    """The engine must not exceed its configured fact budget."""
    observe(
        evidence_store,
        reasoning_source,
        subject="synthetic-process",
        predicate="fact_a",
        value=True,
    )

    registry = RuleRegistry()

    for index in range(20):
        registry.register(
            make_rule(
                identifier=f"test.branch_{index}",
                input_predicate="fact_a",
                output_predicate=f"derived_{index}",
            )
        )

    limits = replace(
        resource_limits,
        max_facts=5,
    )

    make_engine(
        evidence_store,
        registry,
        limits,
    ).run()

    snapshot = evidence_store.snapshot()

    assert len(snapshot["facts"]) <= 5


def test_empty_rule_registry_reaches_fixed_point(
    evidence_store: EvidenceStore,
) -> None:
    """An empty rule set must terminate without producing facts."""
    registry = RuleRegistry()

    statistics = make_engine(
        evidence_store,
        registry,
    ).run()

    assert statistics.new_facts == 0
    assert statistics.reached_fixed_point is True
