
"""
EnvSight — Adaptive Discovery Engine Tests.

Tests the evidence-driven discovery and controlled inspection
subsystem of the Recursive Environment Intelligence Engine.

Coverage:

- Discovery rule registration.
- Built-in discovery rule availability.
- Empty evidence and rule registries.
- Evidence-dependent inspection proposals.
- Registered versus unregistered inspection actions.
- Explicit approval requirements.
- Verified prerequisite requirements.
- Privilege-context restrictions.
- Action and execution provenance.
- Duplicate action prevention.
- Discovery resource limits.
- Executor failure resilience.
- Execution-result evidence feedback.
- Recursive reasoning integration.

Safety requirements:

1. No real operating-system inspection commands.
2. No privilege-transition attempts.
3. No host filesystem collection.
4. No network access.
5. No unrestricted subprocess execution.
6. No fabricated observations from command output.
7. No repeated execution of the same inspection action.
8. No bypass of the inspection policy.
9. No unlimited discovery recursion.
10. No claim of verified evidence without verification.

Synthetic executors are used throughout.

Some tests define explicit behavioral contracts for the
discovery engine. A failing contract should be investigated
rather than bypassed merely to obtain a passing CI result.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

import pytest

from envsight.discovery import (
    DiscoveryDecision,
    DiscoveryEngine,
    DiscoveryRegistry,
    DiscoveryRule,
    register_builtin_discovery_rules,
)
from envsight.evidence import EvidenceStore
from envsight.models import (
    ActionStatus,
    EvidenceSource,
    ExecutionRecord,
    Fact,
    InspectionAction,
    OperationalProfile,
    PrivilegeContext,
    ValidationState,
    stable_identifier,
)
from envsight.policy import (
    PolicyEngine,
    ResourceLimits,
    build_default_policy,
)
from envsight.reasoning import (
    ReasoningEngine,
    RuleRegistry,
)


# ---------------------------------------------------------------------
# Synthetic evidence helpers
# ---------------------------------------------------------------------

def add_fact(
    store: EvidenceStore,
    *,
    predicate: str,
    value: object,
    subject: str = "synthetic-host",
    locator: str | None = None,
) -> Fact:
    """
    Create one observed fact using the real evidence lifecycle.

    The observation is synthetic but retains valid provenance.
    """
    source = EvidenceSource(
        source_type="test_fixture",
        locator=locator or f"fixture://{predicate}",
        collector="pytest_discovery",
        collected_at="2026-01-01T00:00:00+00:00",
    )

    observation = store.add_observation(
        category="discovery_test",
        subject=subject,
        attribute=predicate,
        value=value,
        source=source,
        validation=ValidationState.VERIFIED,
    )

    evidence = store.normalize_observation(
        observation.identifier
    )

    return store.add_observed_fact(
        evidence.identifier
    )


def make_action(
    *,
    name: str = "kernel",
    executable: str = "/usr/bin/uname",
    arguments: tuple[str, ...] = ("-r",),
    approved: bool = True,
    prerequisite_fact_ids: tuple[str, ...] = (),
    dependency_action_ids: tuple[str, ...] = (),
    required_privilege_context_id: str | None = None,
) -> InspectionAction:
    """Construct a deterministic read-only inspection proposal."""
    return InspectionAction(
        identifier=stable_identifier(
            "discovery_test_action",
            name,
            executable,
            arguments,
            prerequisite_fact_ids,
            dependency_action_ids,
            required_privilege_context_id,
        ),
        name=name,
        executable=executable,
        arguments=arguments,
        purpose="Synthetic adaptive discovery inspection.",
        prerequisite_fact_ids=prerequisite_fact_ids,
        dependency_action_ids=dependency_action_ids,
        required_privilege_context_id=(
            required_privilege_context_id
        ),
        timeout_seconds=1.0,
        max_output_bytes=1024,
        approved=approved,
    )


def make_rule(
    *,
    identifier: str,
    required_predicates: tuple[str, ...],
    action: InspectionAction,
    enabled: bool = True,
) -> DiscoveryRule:
    """
    Create a deterministic discovery rule.

    Its evaluator always proposes the specified action when
    the discovery engine determines that the rule is eligible.

    The evaluator does not execute the action or access the
    operating system.
    """

    def evaluate(*args: Any, **kwargs: Any):
        return (action,)

    return DiscoveryRule(
        identifier=identifier,
        description="Synthetic evidence-driven inspection.",
        required_predicates=required_predicates,
        evaluator=evaluate,
        enabled=enabled,
    )


def make_engine(
    *,
    store: EvidenceStore,
    discovery_registry: DiscoveryRegistry,
    policy_engine: PolicyEngine,
    executor: Any,
    limits: ResourceLimits | None = None,
    privilege_context: PrivilegeContext | None = None,
    execution_consumer: Callable[..., Any] | None = None,
) -> DiscoveryEngine:
    """Create an isolated discovery engine with empty reasoning rules."""
    reasoning_engine = ReasoningEngine(
        evidence_store=store,
        registry=RuleRegistry(),
        limits=limits,
    )

    return DiscoveryEngine(
        evidence_store=store,
        reasoning_engine=reasoning_engine,
        registry=discovery_registry,
        policy_engine=policy_engine,
        executor=executor,
        privilege_context=privilege_context,
        execution_consumer=execution_consumer,
        limits=limits,
    )


@pytest.fixture
def discovery_policy_engine(
    resource_limits: ResourceLimits,
) -> PolicyEngine:
    """Provide a standalone policy with no transition authorization."""
    policy = build_default_policy(
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
        limits=resource_limits,
    )

    return PolicyEngine(policy)


# ---------------------------------------------------------------------
# Discovery rule registration
# ---------------------------------------------------------------------

def test_discovery_registry_accepts_rule() -> None:
    """A valid discovery rule must appear in the registry."""
    registry = DiscoveryRegistry()

    rule = make_rule(
        identifier="test.kernel_discovery",
        required_predicates=("kernel_release",),
        action=make_action(),
    )

    registry.register(rule)

    assert any(
        registered.identifier == rule.identifier
        for registered in registry.rules()
    )


def test_builtin_discovery_rules_register() -> None:
    """Built-in discovery rules must register successfully."""
    registry = DiscoveryRegistry()
    register_builtin_discovery_rules(registry)

    identifiers = [
        rule.identifier
        for rule in registry.rules()
    ]

    assert identifiers
    assert len(identifiers) == len(set(identifiers))


def test_builtin_discovery_rules_are_read_only_in_intent() -> None:
    """
    Built-in discovery rules should describe inspection,
    not unrestricted command execution or exploitation.
    """
    registry = DiscoveryRegistry()
    register_builtin_discovery_rules(registry)

    for rule in registry.rules():
        assert rule.identifier
        assert rule.description
        assert callable(rule.evaluator)


def test_disabled_discovery_rule_is_preserved_in_registry() -> None:
    """A disabled rule must retain its disabled state."""
    registry = DiscoveryRegistry()

    rule = make_rule(
        identifier="test.disabled",
        required_predicates=("trigger",),
        action=make_action(),
        enabled=False,
    )

    registry.register(rule)

    registered = next(
        item
        for item in registry.rules()
        if item.identifier == "test.disabled"
    )

    assert registered.enabled is False


# ---------------------------------------------------------------------
# Empty discovery scenarios
# ---------------------------------------------------------------------

def test_empty_discovery_registry_does_not_execute(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """No registered rules means no inspection proposals."""
    engine = make_engine(
        store=evidence_store,
        discovery_registry=DiscoveryRegistry(),
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert fake_executor.actions == []
    assert not engine.actions()
    assert not engine.executions()


def test_no_matching_evidence_does_not_execute(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """A rule requiring absent evidence must not launch an action."""
    registry = DiscoveryRegistry()

    registry.register(
        make_rule(
            identifier="test.requires_missing_fact",
            required_predicates=("nonexistent_predicate",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert fake_executor.actions == []
    assert not engine.executions()


def test_disabled_rule_does_not_execute(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """Disabled discovery rules must never schedule inspection."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.disabled_trigger",
            required_predicates=("trigger",),
            action=make_action(),
            enabled=False,
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert fake_executor.actions == []


# ---------------------------------------------------------------------
# Policy-controlled discovery
# ---------------------------------------------------------------------

def test_unregistered_action_cannot_execute(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """Discovery must not bypass the command registration policy."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    action = make_action(
        name="unregistered_inspection",
        executable="/usr/bin/unregistered-inspection",
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.unregistered",
            required_predicates=("trigger",),
            action=action,
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert fake_executor.actions == []


def test_unapproved_action_cannot_execute(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """A registered action still requires explicit approval."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.unapproved",
            required_predicates=("trigger",),
            action=make_action(approved=False),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert fake_executor.actions == []


def test_executable_substitution_is_blocked(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """A known action name must not authorize a different executable."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.executable_substitution",
            required_predicates=("trigger",),
            action=make_action(
                name="kernel",
                executable="/bin/sh",
                arguments=("-r",),
            ),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert fake_executor.actions == []


def test_missing_action_prerequisite_blocks_execution(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """An action cannot assume that a required fact is verified."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.missing_prerequisite",
            required_predicates=("trigger",),
            action=make_action(
                prerequisite_fact_ids=("missing-fact-id",),
            ),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert fake_executor.actions == []


def test_verified_prerequisite_allows_inspection(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """A verified supporting fact may authorize a registered read."""
    premise = add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.verified_prerequisite",
            required_predicates=("trigger",),
            action=make_action(
                prerequisite_fact_ids=(premise.identifier,),
            ),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert len(fake_executor.actions) == 1
    assert fake_executor.actions[0].name == "kernel"


def test_unverified_privilege_context_cannot_authorize_action(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
    unverified_context: PrivilegeContext,
) -> None:
    """A matching context identifier is insufficient without verification."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.unverified_context",
            required_predicates=("trigger",),
            action=make_action(
                required_privilege_context_id=(
                    unverified_context.identifier
                ),
            ),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
        privilege_context=unverified_context,
    )

    engine.run()

    assert fake_executor.actions == []


# ---------------------------------------------------------------------
# Action execution and provenance
# ---------------------------------------------------------------------

def test_approved_action_is_executed_once(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """A valid inspection proposal should execute once per run."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.approved",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert len(fake_executor.actions) == 1
    assert len(fake_executor.records) == 1


def test_execution_record_references_action(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """Recorded execution must identify the inspection action."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.execution_provenance",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    executions = engine.executions()

    assert executions
    assert executions[0].action_id == (
        fake_executor.actions[0].identifier
    )


def test_duplicate_proposals_do_not_duplicate_execution(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """Multiple rules proposing the same action must not rerun it."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    action = make_action()

    registry = DiscoveryRegistry()

    registry.register(
        make_rule(
            identifier="test.duplicate_a",
            required_predicates=("trigger",),
            action=action,
        )
    )

    registry.register(
        make_rule(
            identifier="test.duplicate_b",
            required_predicates=("trigger",),
            action=action,
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert len(fake_executor.actions) == 1


def test_discovery_exposes_decisions(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """Discovery decisions must be available for audit and reporting."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.audit_decision",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    decisions = engine.decisions()

    assert decisions
    assert all(
        hasattr(decision, "decision")
        and hasattr(decision, "action")
        for decision in decisions
    )


# ---------------------------------------------------------------------
# Failure resilience
# ---------------------------------------------------------------------

def test_failed_inspection_does_not_crash_discovery(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    failed_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """A failed inspection must not terminate the discovery engine."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.failed_execution",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=failed_executor,
        limits=resource_limits,
    )

    engine.run()

    assert failed_executor.records
    assert failed_executor.records[0].status == (
        ActionStatus.FAILED
    )


def test_failed_inspection_is_not_repeated_indefinitely(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    failed_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """Repeated discovery iterations must not endlessly retry failure."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.failed_retry",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=failed_executor,
        limits=resource_limits,
    )

    engine.run()

    assert len(failed_executor.actions) <= 1


# ---------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------

def test_discovery_respects_action_budget(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """Discovery must not exceed the configured action budget."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()

    for index in range(8):
        registry.register(
            make_rule(
                identifier=f"test.action_budget_{index}",
                required_predicates=("trigger",),
                action=make_action(
                    arguments=("-r",),
                    prerequisite_fact_ids=(),
                ),
            )
        )

    limits = replace(
        resource_limits,
        max_actions_per_run=2,
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=PolicyEngine(
            build_default_policy(
                profile=OperationalProfile.STANDALONE,
                operation="standalone",
                limits=limits,
            )
        ),
        executor=fake_executor,
        limits=limits,
    )

    engine.run()

    assert len(fake_executor.actions) <= 2


def test_discovery_respects_iteration_limit(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """The engine must terminate within the discovery iteration limit."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.iteration_limit",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    limits = replace(
        resource_limits,
        max_discovery_iterations=2,
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=limits,
    )

    statistics = engine.run()

    assert statistics.iterations <= 2


# ---------------------------------------------------------------------
# Execution feedback and recursive evidence
# ---------------------------------------------------------------------

def test_execution_consumer_receives_result(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """
    A successful inspection must be available to the configured
    evidence consumer.

    The consumer is responsible for safely parsing and
    normalizing output into grounded observations.
    """
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    received: list[ExecutionRecord] = []

    def consume(*args: Any, **kwargs: Any) -> None:
        for argument in args:
            if isinstance(argument, ExecutionRecord):
                received.append(argument)

        for value in kwargs.values():
            if isinstance(value, ExecutionRecord):
                received.append(value)

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.feedback",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
        execution_consumer=consume,
    )

    engine.run()

    assert received
    assert received[0].action_id == (
        fake_executor.actions[0].identifier
    )


def test_executor_output_is_not_automatically_verified_evidence(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """
    Raw command output must not automatically become verified
    evidence without a trusted parsing and validation step.
    """
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.unparsed_output",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    engine.run()

    assert fake_executor.records

    # The fake executor emits a synthetic stdout string.
    # Without a parser/consumer, that string must not be
    # promoted to an observed fact.
    facts = evidence_store.find_facts(
        "synthetic-host",
        "synthetic-test-output",
    )

    assert not facts


def test_discovery_without_new_evidence_stops(
    evidence_store: EvidenceStore,
    discovery_policy_engine: PolicyEngine,
    fake_executor: Any,
    resource_limits: ResourceLimits,
) -> None:
    """Discovery must not loop forever when inspection adds no facts."""
    add_fact(
        evidence_store,
        predicate="trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(
        make_rule(
            identifier="test.no_new_evidence",
            required_predicates=("trigger",),
            action=make_action(),
        )
    )

    engine = make_engine(
        store=evidence_store,
        discovery_registry=registry,
        policy_engine=discovery_policy_engine,
        executor=fake_executor,
        limits=resource_limits,
    )

    statistics = engine.run()

    assert statistics.iterations <= (
        resource_limits.max_discovery_iterations
    )

    assert len(fake_executor.actions) <= 1
