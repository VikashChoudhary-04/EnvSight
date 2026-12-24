
"""
EnvSight — Adaptive Recursive Discovery Engine.

EnvSight assembles scattered evidence to reveal relationships
that may justify further inspection.

This module coordinates fact-driven discovery:

    Collected evidence
        -> Grounded facts
        -> Reasoning conclusions
        -> Discovery rules
        -> Approved inspection actions
        -> New observations
        -> Updated grounded facts
        -> Further discovery

Responsibilities:

- Register trusted discovery rules.
- Select actions based on active, supported facts.
- Verify action prerequisites and dependencies.
- Enforce the existing inspection security policy.
- Deduplicate actions and prevent repeated execution.
- Coordinate bounded inspection and recursive reasoning.
- Preserve action execution records.
- Track skipped, blocked, failed, and completed actions.
- Stop when no further work is available or limits are reached.
- Report incomplete exploration without claiming completeness.

Security principles:

1. Evidence never becomes executable code.
2. Discovery rules originate from trusted application code.
3. Every inspection action requires explicit approval.
4. The policy engine remains the authority for action permission.
5. Only the secure executor launches registered commands.
6. Discovery does not bypass privilege-context requirements.
7. Failed or blocked actions are not silently retried.
8. Reasoning conclusions do not imply authorization.
9. All recursive exploration is bounded.
10. Privilege transitions are delegated to a separate subsystem.

Discovery rules may propose inspections, but they cannot expand
the executor's allowlist or grant themselves authorization.

The discovery engine operates on a single, already established
privilege context. It does not assume that a child subprocess
can elevate the privileges of the parent EnvSight process.
"""

from __future__ import annotations

import threading

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Iterable, Mapping

from .evidence import EvidenceStore
from .executor import SecureExecutor
from .models import (
    ActionStatus,
    ExecutionRecord,
    Fact,
    FactStatus,
    InspectionAction,
    PrivilegeContext,
    ValidationState,
    stable_identifier,
)
from .policy import PolicyEngine, ResourceLimits
from .reasoning import ReasoningEngine


# Discovery callbacks are trusted application code.
#
# They must be deterministic and must not execute commands,
# perform filesystem writes, or make network requests.
DiscoveryEvaluator = Callable[
    [Mapping[str, tuple[Fact, ...]]],
    Iterable[InspectionAction],
]

# The result consumer may parse a bounded execution record
# and submit new observations through the collection context.
#
# It must not interpret command output as executable code.
ExecutionConsumer = Callable[
    [InspectionAction, ExecutionRecord],
    None,
]


_UNUSABLE_FACT_STATES = frozenset(
    {
        ValidationState.STALE,
        ValidationState.CONTRADICTED,
        ValidationState.INCONCLUSIVE,
        ValidationState.BLOCKED,
        ValidationState.NOT_APPLICABLE,
    }
)


class DiscoveryDecision(str, Enum):
    """Describe why an inspection was scheduled or rejected."""

    READY = "ready"
    DUPLICATE = "duplicate"
    PREREQUISITES_MISSING = "prerequisites_missing"
    DEPENDENCY_PENDING = "dependency_pending"
    DEPENDENCY_FAILED = "dependency_failed"
    POLICY_BLOCKED = "policy_blocked"
    RESOURCE_LIMIT = "resource_limit"


@dataclass(frozen=True, slots=True)
class DiscoveryRule:
    """
    Describe a trusted fact-driven inspection rule.

    required_predicates:
        All listed predicates must have at least one active,
        grounded fact before the evaluator is called.

    evaluator:
        Returns proposed InspectionAction objects.

    The evaluator receives facts grouped by predicate.
    It must not assume that facts sharing a predicate also
    share a subject; subject correlation belongs in the rule.
    """

    identifier: str
    description: str
    required_predicates: tuple[str, ...]
    evaluator: DiscoveryEvaluator
    enabled: bool = True

    def __post_init__(self) -> None:
        """Validate the discovery rule definition."""
        if not self.identifier or not self.identifier.strip():
            raise ValueError("Discovery rule ID must be nonempty.")

        if not self.required_predicates:
            raise ValueError(
                "Discovery rules require at least one predicate."
            )

        if any(
            not isinstance(item, str) or not item.strip()
            for item in self.required_predicates
        ):
            raise ValueError(
                "Discovery predicates must be nonempty strings."
            )

        if not callable(self.evaluator):
            raise TypeError(
                "Discovery rule evaluator must be callable."
            )


@dataclass(frozen=True, slots=True)
class PlannedInspection:
    """
    Represent an action proposal and its scheduling decision.

    A READY decision means the action has passed the current
    planning checks. The executor still reevaluates policy
    immediately before launching the command.
    """

    action: InspectionAction
    decision: DiscoveryDecision
    reason: str = ""


@dataclass(slots=True)
class DiscoveryStatistics:
    """Track one bounded adaptive discovery invocation."""

    iterations: int = 0
    rules_evaluated: int = 0
    actions_proposed: int = 0
    actions_executed: int = 0
    actions_successful: int = 0
    actions_partial: int = 0
    actions_failed: int = 0
    actions_blocked: int = 0
    actions_skipped: int = 0
    reasoning_invocations: int = 0
    reached_fixed_point: bool = False
    resource_limit_reached: bool = False
    limitations: list[str] = field(default_factory=list)


class DiscoveryRegistry:
    """
    Maintain explicitly registered, trusted discovery rules.

    Discovery rules are never loaded from collected files,
    process output, or other untrusted environmental evidence.
    """

    def __init__(self) -> None:
        """Initialize an empty discovery rule registry."""
        self._rules: dict[str, DiscoveryRule] = {}

    def register(self, rule: DiscoveryRule) -> None:
        """Register a discovery rule under a unique identifier."""
        if rule.identifier in self._rules:
            raise ValueError(
                f"Duplicate discovery rule: {rule.identifier}"
            )

        self._rules[rule.identifier] = rule

    def rules(self) -> tuple[DiscoveryRule, ...]:
        """Return all registered rules, including disabled rules."""
        return tuple(
            self._rules[identifier]
            for identifier in sorted(self._rules)
        )


class DiscoveryEngine:
    """
    Coordinate evidence-driven, bounded recursive discovery.

    A discovery cycle:

    1. Refresh the reasoning engine.
    2. Select currently grounded facts.
    3. Evaluate applicable discovery rules.
    4. Validate proposed actions and dependencies.
    5. Execute permitted actions using SecureExecutor.
    6. Deliver execution records to a trusted consumer.
    7. Repeat when additional inspection work is possible.

    The consumer is responsible for transforming execution
    results into observations. The engine never assumes that
    successful command execution automatically created facts.

    The engine maintains one action history per instance.
    Construct a new engine for a separate analysis run.
    """

    def __init__(
        self,
        *,
        evidence_store: EvidenceStore,
        reasoning_engine: ReasoningEngine,
        registry: DiscoveryRegistry,
        policy_engine: PolicyEngine,
        executor: SecureExecutor,
        privilege_context: PrivilegeContext | None = None,
        execution_consumer: ExecutionConsumer | None = None,
        limits: ResourceLimits | None = None,
        max_proposals_per_rule: int = 64,
    ) -> None:
        """Initialize discovery coordination and action tracking."""
        if max_proposals_per_rule <= 0:
            raise ValueError(
                "max_proposals_per_rule must be positive."
            )

        self.evidence_store = evidence_store
        self.reasoning_engine = reasoning_engine
        self.registry = registry
        self.policy_engine = policy_engine
        self.executor = executor
        self.privilege_context = privilege_context
        self.execution_consumer = execution_consumer

        self.limits = limits or policy_engine.policy.limits
        self.max_proposals_per_rule = max_proposals_per_rule

        self._lock = threading.RLock()

        self._actions: dict[str, InspectionAction] = {}
        self._executions: dict[str, ExecutionRecord] = {}
        self._decisions: dict[str, PlannedInspection] = {}

        # A rejected proposal must not be reconsidered
        # indefinitely unless its prerequisites can change.
        self._terminal_action_ids: set[str] = set()

        # Track actions that have already consumed an execution
        # attempt, regardless of whether execution succeeded.
        self._attempted_action_ids: set[str] = set()

    @staticmethod
    def _active_facts(
        evidence_store: EvidenceStore,
    ) -> tuple[Fact, ...]:
        """
        Return active, grounded facts from the evidence store.

        Facts are retrieved through the store's current snapshot
        so withdrawn evidence cannot leave stale premises in
        the discovery planner.
        """
        records = evidence_store.snapshot().get("facts", [])
        results: list[Fact] = []

        for record in records:
            try:
                fact = Fact(
                    identifier=record["identifier"],
                    subject=record["subject"],
                    predicate=record["predicate"],
                    value=record["value"],
                    status=FactStatus(record["status"]),
                    evidence_ids=tuple(
                        record.get("evidence_ids", ())
                    ),
                    justification_ids=tuple(
                        record.get("justification_ids", ())
                    ),
                    validation=ValidationState(
                        record.get(
                            "validation",
                            ValidationState.UNVERIFIED.value,
                        )
                    ),
                    active=record.get("active") is True,
                    recorded_at=record.get("recorded_at", ""),
                )
            except (KeyError, TypeError, ValueError):
                continue

            if not fact.active:
                continue

            if fact.status == FactStatus.HYPOTHESIS:
                continue

            if fact.validation in _UNUSABLE_FACT_STATES:
                continue

            results.append(fact)

        return tuple(
            sorted(results, key=lambda fact: fact.identifier)
        )

    @staticmethod
    def _verified_fact_ids(
        evidence_store: EvidenceStore,
        facts: tuple[Fact, ...],
    ) -> frozenset[str]:
        """
        Identify facts supported by independently verified evidence.

        Normalizing a VERIFIED observation currently creates an
        observed Fact whose own validation defaults to UNVERIFIED.
        Preserve that provenance rather than incorrectly treating
        every observed fact as verified or ignoring verified sources.

        A fact qualifies if it is explicitly VERIFIED, or if an
        observed fact has active evidence backed by at least one
        active VERIFIED observation. Derived facts are not promoted
        solely because their premises were verified.
        """
        verified_ids = {
            fact.identifier
            for fact in facts
            if fact.validation == ValidationState.VERIFIED
        }

        for fact in facts:
            if fact.status != FactStatus.OBSERVED:
                continue

            for evidence_id in fact.evidence_ids:
                if not evidence_store.is_evidence_active(evidence_id):
                    continue

                observations = evidence_store.supporting_observations(
                    evidence_id,
                    active_only=True,
                )
                if any(
                    observation.validation == ValidationState.VERIFIED
                    for observation in observations
                ):
                    verified_ids.add(fact.identifier)
                    break

        return frozenset(verified_ids)

    @staticmethod
    def _index_facts(
        facts: tuple[Fact, ...],
    ) -> dict[str, tuple[Fact, ...]]:
        """Group grounded facts by predicate."""
        grouped: dict[str, list[Fact]] = {}

        for fact in facts:
            grouped.setdefault(fact.predicate, []).append(fact)

        return {
            predicate: tuple(values)
            for predicate, values in grouped.items()
        }

    def _plan(
        self,
        action: InspectionAction,
        verified_fact_ids: frozenset[str],
    ) -> PlannedInspection:
        """
        Evaluate the current scheduling state of an action.

        Prerequisite IDs must refer to facts with an explicitly
        VERIFIED validation state.

        A merely observed or derived UNVERIFIED fact may
        motivate discovery, but it cannot satisfy a prerequisite
        that requires verification.
        """
        if (
            action.identifier in self._terminal_action_ids
            or action.identifier in self._attempted_action_ids
        ):
            return PlannedInspection(
                action=action,
                decision=DiscoveryDecision.DUPLICATE,
                reason="This action has already been processed.",
            )

        if not set(
            action.prerequisite_fact_ids
        ).issubset(verified_fact_ids):
            return PlannedInspection(
                action=action,
                decision=DiscoveryDecision.PREREQUISITES_MISSING,
                reason=(
                    "One or more verified prerequisite facts "
                    "are unavailable."
                ),
            )

        for dependency_id in action.dependency_action_ids:
            if dependency_id == action.identifier:
                return PlannedInspection(
                    action=action,
                    decision=DiscoveryDecision.DEPENDENCY_FAILED,
                    reason="An action cannot depend on itself.",
                )

            execution = self._executions.get(dependency_id)

            if execution is None:
                return PlannedInspection(
                    action=action,
                    decision=DiscoveryDecision.DEPENDENCY_PENDING,
                    reason=(
                        "A prerequisite inspection has not "
                        "completed."
                    ),
                )

            if execution.status != ActionStatus.SUCCESS:
                return PlannedInspection(
                    action=action,
                    decision=DiscoveryDecision.DEPENDENCY_FAILED,
                    reason=(
                        "A prerequisite inspection did not "
                        "complete successfully."
                    ),
                )

        policy_decision = self.policy_engine.evaluate(
            action,
            privilege_context=self.privilege_context,
            verified_prerequisite_ids=verified_fact_ids,
        )

        if not policy_decision.allowed:
            return PlannedInspection(
                action=action,
                decision=DiscoveryDecision.POLICY_BLOCKED,
                reason=policy_decision.reason,
            )

        if (
            len(self._attempted_action_ids)
            >= self.limits.max_actions_per_run
        ):
            return PlannedInspection(
                action=action,
                decision=DiscoveryDecision.RESOURCE_LIMIT,
                reason="The discovery action budget is exhausted.",
            )

        return PlannedInspection(
            action=action,
            decision=DiscoveryDecision.READY,
            reason="All current scheduling checks passed.",
        )

    def _collect_proposals(
        self,
        fact_index: Mapping[str, tuple[Fact, ...]],
        statistics: DiscoveryStatistics,
    ) -> None:
        """
        Evaluate applicable rules and register new proposals.

        Each rule may propose only a bounded number of actions.

        Existing action IDs must describe exactly the same
        immutable action. Conflicting definitions are rejected
        rather than silently replacing an approved action.
        """
        for rule in self.registry.rules():
            if not rule.enabled:
                continue

            if not all(
                fact_index.get(predicate)
                for predicate in rule.required_predicates
            ):
                continue

            statistics.rules_evaluated += 1

            try:
                proposals = iter(rule.evaluator(fact_index))
            except Exception:
                statistics.limitations.append(
                    f"Discovery rule {rule.identifier} failed."
                )
                continue

            for index in range(self.max_proposals_per_rule + 1):
                try:
                    action = next(proposals)
                except StopIteration:
                    break
                except Exception:
                    statistics.limitations.append(
                        f"Discovery rule {rule.identifier} "
                        "failed while producing actions."
                    )
                    break

                if index >= self.max_proposals_per_rule:
                    statistics.resource_limit_reached = True
                    statistics.limitations.append(
                        f"Discovery rule {rule.identifier} "
                        "exceeded its proposal limit."
                    )
                    break

                if not isinstance(action, InspectionAction):
                    statistics.limitations.append(
                        f"Discovery rule {rule.identifier} "
                        "returned an invalid action."
                    )
                    continue

                statistics.actions_proposed += 1

                existing = self._actions.get(action.identifier)

                if existing is not None:
                    if existing != action:
                        statistics.limitations.append(
                            "Conflicting inspection definitions "
                            "share an action identifier."
                        )
                    continue

                self._actions[action.identifier] = action

    def _record_nonexecution(
        self,
        plan: PlannedInspection,
        statistics: DiscoveryStatistics,
    ) -> None:
        """
        Record a terminal rejection without invoking the executor.

        Pending prerequisites and dependencies are not terminal:
        they may become satisfied in later discovery iterations.
        """
        self._decisions[plan.action.identifier] = plan

        if plan.decision in (
            DiscoveryDecision.PREREQUISITES_MISSING,
            DiscoveryDecision.DEPENDENCY_PENDING,
        ):
            return

        if plan.decision == DiscoveryDecision.DUPLICATE:
            return

        if plan.decision == DiscoveryDecision.RESOURCE_LIMIT:
            statistics.resource_limit_reached = True
            return

        if plan.decision == DiscoveryDecision.POLICY_BLOCKED:
            status = ActionStatus.BLOCKED
            statistics.actions_blocked += 1
        else:
            status = ActionStatus.SKIPPED
            statistics.actions_skipped += 1

        self._terminal_action_ids.add(plan.action.identifier)

        self._executions[plan.action.identifier] = ExecutionRecord(
            identifier=stable_identifier(
                "discovery_execution",
                plan.action.identifier,
                plan.decision.value,
            ),
            action_id=plan.action.identifier,
            status=status,
            privilege_context_id=(
                self.privilege_context.identifier
                if self.privilege_context is not None
                else None
            ),
            reason=plan.reason,
        )

    def run(self) -> DiscoveryStatistics:
        """
        Run bounded recursive discovery.

        The engine stops when:
        - No additional action can execute.
        - The configured discovery iteration limit is reached.
        - The action budget is exhausted.
        - A reasoning resource limit prevents further analysis.

        A fixed point means no additional work was available
        under the current rule set and policy. It does not mean
        that every possible environmental fact was discovered.
        """
        with self._lock:
            statistics = DiscoveryStatistics()

            for iteration in range(
                self.limits.max_discovery_iterations
            ):
                statistics.iterations = iteration + 1

                reasoning_result = self.reasoning_engine.run()
                statistics.reasoning_invocations += 1

                if reasoning_result.resource_limit_reached:
                    statistics.resource_limit_reached = True
                    statistics.limitations.append(
                        "Recursive reasoning reached a resource limit."
                    )
                    break

                facts = self._active_facts(self.evidence_store)
                fact_index = self._index_facts(facts)

                verified_fact_ids = self._verified_fact_ids(
                    self.evidence_store,
                    facts,
                )

                self._collect_proposals(
                    fact_index,
                    statistics,
                )

                executed_this_iteration = False

                # Iterate in stable order so repeated runs with
                # equivalent evidence make consistent decisions.
                for identifier in sorted(self._actions):
                    action = self._actions[identifier]

                    if (
                        identifier in self._terminal_action_ids
                        or identifier in self._attempted_action_ids
                    ):
                        continue

                    plan = self._plan(
                        action,
                        verified_fact_ids,
                    )

                    self._decisions[identifier] = plan

                    if plan.decision != DiscoveryDecision.READY:
                        self._record_nonexecution(
                            plan,
                            statistics,
                        )
                        continue

                    self._attempted_action_ids.add(identifier)

                    # The executor independently checks policy,
                    # executable identity, arguments, and limits.
                    execution = self.executor.execute(
                        action,
                        privilege_context=self.privilege_context,
                        verified_prerequisite_ids=verified_fact_ids,
                    )

                    self._executions[identifier] = execution
                    self._terminal_action_ids.add(identifier)

                    statistics.actions_executed += 1
                    executed_this_iteration = True

                    if execution.status == ActionStatus.SUCCESS:
                        statistics.actions_successful += 1
                    elif execution.status == ActionStatus.PARTIAL:
                        statistics.actions_partial += 1
                    elif execution.status == ActionStatus.BLOCKED:
                        statistics.actions_blocked += 1
                    else:
                        statistics.actions_failed += 1

                    if self.execution_consumer is not None:
                        try:
                            self.execution_consumer(
                                action,
                                execution,
                            )
                        except Exception:
                            statistics.limitations.append(
                                "An inspection result could not "
                                "be normalized into evidence."
                            )

                    if (
                        len(self._attempted_action_ids)
                        >= self.limits.max_actions_per_run
                    ):
                        statistics.resource_limit_reached = True
                        break

                if statistics.resource_limit_reached:
                    break

                if not executed_this_iteration:
                    # Pending actions prevent a completeness
                    # claim because their dependencies may be
                    # unavailable or permanently unresolved.
                    pending = any(
                        identifier not in self._terminal_action_ids
                        and identifier not in self._attempted_action_ids
                        for identifier in self._actions
                    )

                    statistics.reached_fixed_point = not pending

                    if pending:
                        statistics.limitations.append(
                            "Discovery stopped with unresolved "
                            "inspection prerequisites or dependencies."
                        )

                    break

            else:
                statistics.resource_limit_reached = True
                statistics.limitations.append(
                    "The maximum discovery iteration count "
                    "was reached."
                )

            return statistics

    def actions(self) -> tuple[InspectionAction, ...]:
        """Return registered inspection actions in stable order."""
        with self._lock:
            return tuple(
                self._actions[identifier]
                for identifier in sorted(self._actions)
            )

    def executions(self) -> tuple[ExecutionRecord, ...]:
        """Return recorded inspection outcomes in stable order."""
        with self._lock:
            return tuple(
                self._executions[identifier]
                for identifier in sorted(self._executions)
            )

    def decisions(self) -> tuple[PlannedInspection, ...]:
        """Return the latest scheduling decision for each action."""
        with self._lock:
            return tuple(
                self._decisions[identifier]
                for identifier in sorted(self._decisions)
            )


def _propose_kernel_inspection(
    facts: Mapping[str, tuple[Fact, ...]],
) -> Iterable[InspectionAction]:
    """
    Propose a reviewed kernel metadata inspection.

    The action is only a proposal. It must still pass the
    policy engine's executable, argument, profile, and
    authorization checks.

    This rule does not attempt privilege escalation.
    """
    kernel_facts = facts.get("kernel_release", ())

    if not any(
        fact.subject == "local-host"
        for fact in kernel_facts
    ):
        return ()

    return (
        InspectionAction(
            identifier=stable_identifier(
                "inspection_action",
                "kernel",
                "/usr/bin/uname",
                ["-r"],
            ),
            name="kernel",
            executable="/usr/bin/uname",
            arguments=("-r",),
            purpose=(
                "Corroborate the locally observed kernel release."
            ),
            timeout_seconds=5.0,
            max_output_bytes=4096,
            approved=True,
        ),
    )


def _propose_identity_inspection(
    facts: Mapping[str, tuple[Fact, ...]],
) -> Iterable[InspectionAction]:
    """
    Propose an allowlisted local identity inspection.

    This does not authenticate to another account or request
    elevated privileges.
    """
    identity_facts = facts.get("effective_uid", ())

    if not any(
        fact.subject == "envsight-process"
        for fact in identity_facts
    ):
        return ()

    return (
        InspectionAction(
            identifier=stable_identifier(
                "inspection_action",
                "identity",
                "/usr/bin/id",
                ["-a"],
            ),
            name="identity",
            executable="/usr/bin/id",
            arguments=("-a",),
            purpose=(
                "Corroborate the current execution identity."
            ),
            timeout_seconds=5.0,
            max_output_bytes=4096,
            approved=True,
        ),
    )


def register_builtin_discovery_rules(
    registry: DiscoveryRegistry,
) -> None:
    """
    Register conservative, read-only discovery rules.

    These initial rules use executables and argument sets
    already defined in EnvSight's default inspection policy.

    More specialized discovery rules will be added alongside
    assessment and privilege-aware collection.
    """
    registry.register(
        DiscoveryRule(
            identifier="discovery.kernel_version",
            description=(
                "Corroborate kernel release metadata when "
                "a kernel fact is available."
            ),
            required_predicates=("kernel_release",),
            evaluator=_propose_kernel_inspection,
        )
    )

    registry.register(
        DiscoveryRule(
            identifier="discovery.current_identity",
            description=(
                "Corroborate the local process identity."
            ),
            required_predicates=("effective_uid",),
            evaluator=_propose_identity_inspection,
        )
    )
