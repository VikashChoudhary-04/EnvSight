
"""
EnvSight — Recursive Fact Reasoning Engine.

This module implements evidence-grounded, rule-based reasoning.

Core reasoning model:

    Fact A + Fact B -> Fact C
    Fact C + Fact D -> Fact E

The engine repeatedly evaluates trusted inference rules until
no additional supported conclusions can be established or a
configured resource limit is reached.

Responsibilities:

- Register trusted inference rules.
- Match rules against active, grounded facts.
- Support multi-premise reasoning.
- Create derived facts with explicit justifications.
- Preserve evidence and fact provenance.
- Avoid duplicate conclusions and repeated rule applications.
- Prevent unsupported hypotheses from becoming established facts.
- Recompute conclusions after evidence changes.
- Support incremental reasoning through rule dependencies.
- Bound iterations, rule matches, and total facts.
- Expose structured reasoning statistics and limitations.

Security principles:

1. Rules originate from trusted application code.
2. Evidence values are data, not executable instructions.
3. Rule predicates must not execute shell commands.
4. Hypotheses cannot independently establish conclusions.
5. Derived facts must retain their supporting premises.
6. Cyclic conclusions cannot establish themselves.
7. A conclusion is not automatically a verified vulnerability.
8. The engine does not perform filesystem or network inspection.
9. The engine does not attempt privilege escalation.
10. Every reasoning run must respect resource limits.

This module uses EvidenceStore as its source of truth.

The store is responsible for truth maintenance and retraction.
The reasoning engine is responsible for selecting, evaluating,
and applying trusted inference rules.
"""

from __future__ import annotations

import json
import threading

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from .evidence import EvidenceStore
from .models import (
    Fact,
    FactStatus,
    ValidationState,
    stable_identifier,
    to_json_compatible,
)
from .policy import ResourceLimits


# Rules are intended to be small, deterministic functions.
#
# This module cannot sandbox arbitrary Python callbacks.
# Only trusted built-in rules or reviewed application code
# should be registered.
RuleEvaluator = Callable[
    [Mapping[str, Fact]],
    Iterable["RuleConclusion"],
]


@dataclass(frozen=True, slots=True)
class FactCondition:
    """
    Describe one premise required by an inference rule.

    The variable name identifies the matching fact inside
    the rule evaluator.

    subject:
        Optional exact subject requirement.

    predicate:
        Required exact fact predicate.

    expected_value:
        Optional exact value requirement.

    match_value:
        Whether expected_value must be compared.

    allow_derived:
        Whether an already grounded derived fact may satisfy
        this premise.

    Conditions match active facts only.
    """

    variable: str
    predicate: str
    subject: str | None = None
    expected_value: Any = None
    match_value: bool = False
    allow_derived: bool = True

    def __post_init__(self) -> None:
        """Validate the rule condition definition."""
        if not self.variable or not self.variable.isidentifier():
            raise ValueError(
                "Condition variable must be a valid identifier."
            )

        if not self.predicate or not self.predicate.strip():
            raise ValueError(
                "Condition predicate must be nonempty."
            )

        if self.subject is not None and not self.subject.strip():
            raise ValueError(
                "Condition subject must not be empty."
            )

        if self.match_value:
            to_json_compatible(self.expected_value)


@dataclass(frozen=True, slots=True)
class RuleConclusion:
    """
    Describe one conclusion proposed by a trusted rule.

    A conclusion is not committed directly to the fact store.
    The reasoning engine attaches the matched premise IDs
    and delegates support validation to EvidenceStore.
    """

    subject: str
    predicate: str
    value: Any

    def __post_init__(self) -> None:
        """Validate conclusion fields and JSON compatibility."""
        if not self.subject or not self.subject.strip():
            raise ValueError("Conclusion subject must be nonempty.")

        if not self.predicate or not self.predicate.strip():
            raise ValueError("Conclusion predicate must be nonempty.")

        to_json_compatible(self.value)


@dataclass(frozen=True, slots=True)
class InferenceRule:
    """
    Define a trusted, named inference rule.

    Conditions are combined using logical AND.

    A rule evaluator receives one mapping from variable names
    to matched facts and returns zero or more conclusions.

    Evaluators must be deterministic, side-effect-free, and
    computationally bounded.

    This contract is enforced by code review and tests, not
    by executing evaluators in a sandbox.
    """

    identifier: str
    description: str
    conditions: tuple[FactCondition, ...]
    evaluator: RuleEvaluator
    enabled: bool = True

    def __post_init__(self) -> None:
        """Reject malformed rules and duplicate variables."""
        if not self.identifier or not self.identifier.strip():
            raise ValueError("Rule identifier must be nonempty.")

        if not self.conditions:
            raise ValueError(
                "Inference rules require at least one condition."
            )

        if not callable(self.evaluator):
            raise TypeError("Rule evaluator must be callable.")

        variables = [
            condition.variable
            for condition in self.conditions
        ]

        if len(variables) != len(set(variables)):
            raise ValueError(
                "Condition variables must be unique within a rule."
            )


@dataclass(slots=True)
class ReasoningStatistics:
    """
    Track the outcome of one reasoning invocation.

    Counts describe processing activity, not independently
    verified security findings.
    """

    iterations: int = 0
    rules_evaluated: int = 0
    candidate_matches: int = 0
    conclusions_proposed: int = 0
    new_facts: int = 0
    new_justifications: int = 0
    active_derived_facts: int = 0
    reached_fixed_point: bool = False
    resource_limit_reached: bool = False
    limitations: list[str] = field(default_factory=list)


def _canonical(value: Any) -> str:
    """Produce a stable JSON representation for comparisons."""
    return json.dumps(
        to_json_compatible(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _condition_matches(
    condition: FactCondition,
    fact: Fact,
) -> bool:
    """
    Determine whether an active fact satisfies a condition.

    Hypotheses and inactive facts never satisfy premises.
    """
    if not fact.active:
        return False

    if fact.status == FactStatus.HYPOTHESIS:
        return False

    if (
        fact.validation in (
            ValidationState.STALE,
            ValidationState.CONTRADICTED,
            ValidationState.BLOCKED,
            ValidationState.NOT_APPLICABLE,
            ValidationState.INCONCLUSIVE,
        )
    ):
        return False

    if (
        not condition.allow_derived
        and fact.status != FactStatus.OBSERVED
    ):
        return False

    if fact.predicate != condition.predicate:
        return False

    if (
        condition.subject is not None
        and fact.subject != condition.subject
    ):
        return False

    if condition.match_value:
        return (
            _canonical(fact.value)
            == _canonical(condition.expected_value)
        )

    return True


class RuleRegistry:
    """
    Maintain an explicit registry of trusted inference rules.

    Registration never loads executable code from the inspected
    environment or from untrusted evidence.
    """

    def __init__(self) -> None:
        """Initialize an empty registry."""
        self._rules: dict[str, InferenceRule] = {}

    def register(self, rule: InferenceRule) -> None:
        """Register one rule under a unique identifier."""
        if rule.identifier in self._rules:
            raise ValueError(
                f"Duplicate inference rule: {rule.identifier}"
            )

        self._rules[rule.identifier] = rule

    def get(self, identifier: str) -> InferenceRule | None:
        """Retrieve a registered rule."""
        return self._rules.get(identifier)

    def rules(self) -> tuple[InferenceRule, ...]:
        """Return enabled rules in deterministic order."""
        return tuple(
            self._rules[identifier]
            for identifier in sorted(self._rules)
            if self._rules[identifier].enabled
        )

    def identifiers(self) -> tuple[str, ...]:
        """Return all registered rule identifiers."""
        return tuple(sorted(self._rules))


class ReasoningEngine:
    """
    Apply trusted inference rules to an EvidenceStore.

    The engine evaluates supported facts in rounds.

    New conclusions may satisfy additional rules during later
    rounds, producing recursive inference.

    Existing derived facts remain managed by EvidenceStore,
    which recomputes grounded support after changes.

    The engine also keeps a bounded cache of attempted
    rule-and-premise combinations during each invocation.
    """

    def __init__(
        self,
        *,
        evidence_store: EvidenceStore,
        registry: RuleRegistry,
        limits: ResourceLimits | None = None,
        max_matches_per_rule: int = 4096,
        max_conclusions_per_match: int = 16,
    ) -> None:
        """Initialize the bounded reasoning engine."""
        if max_matches_per_rule <= 0:
            raise ValueError(
                "max_matches_per_rule must be positive."
            )

        if max_conclusions_per_match <= 0:
            raise ValueError(
                "max_conclusions_per_match must be positive."
            )

        self.evidence_store = evidence_store
        self.registry = registry
        self.limits = limits or ResourceLimits()

        self.max_matches_per_rule = max_matches_per_rule
        self.max_conclusions_per_match = (
            max_conclusions_per_match
        )

        self._lock = threading.RLock()

    def run(self) -> ReasoningStatistics:
        """
        Execute recursive inference until a fixed point or limit.

        The engine reads current facts from the evidence store
        at the beginning of each iteration.

        Rule matches are deduplicated by rule ID and the IDs
        of their matched premises.

        Previously established conclusions are not counted as
        newly discovered facts.

        A fixed point is reached when a complete round creates
        no new facts or justifications.
        """
        with self._lock:
            statistics = ReasoningStatistics()

            attempted_matches: set[str] = set()

            for iteration in range(
                self.limits.max_reasoning_iterations
            ):
                statistics.iterations = iteration + 1

                snapshot = self.evidence_store.snapshot()

                raw_facts = snapshot.get("facts", [])

                facts = self._load_facts(raw_facts)

                if len(facts) >= self.limits.max_facts:
                    statistics.resource_limit_reached = True
                    statistics.limitations.append(
                        "The fact count reached the configured limit."
                    )
                    break

                active_facts = tuple(
                    fact
                    for fact in facts
                    if (
                        fact.active
                        and fact.status
                        != FactStatus.HYPOTHESIS
                    )
                )

                fact_index = self._build_index(active_facts)

                round_changed = False
                round_exhausted = False

                for rule in self.registry.rules():
                    statistics.rules_evaluated += 1

                    matches, truncated = self._match_rule(
                        rule,
                        fact_index,
                    )

                    if truncated:
                        round_exhausted = True
                        statistics.resource_limit_reached = True

                        message = (
                            f"Rule {rule.identifier} reached "
                            "its match limit."
                        )

                        if message not in statistics.limitations:
                            statistics.limitations.append(message)

                    for bindings in matches:
                        premise_ids = tuple(
                            sorted(
                                fact.identifier
                                for fact in bindings.values()
                            )
                        )

                        match_id = stable_identifier(
                            "rule_match",
                            rule.identifier,
                            list(premise_ids),
                        )

                        if match_id in attempted_matches:
                            continue

                        attempted_matches.add(match_id)
                        statistics.candidate_matches += 1

                        try:
                            conclusions = iter(
                                rule.evaluator(dict(bindings))
                            )
                        except Exception:
                            statistics.limitations.append(
                                f"Rule {rule.identifier} failed "
                                "during evaluation."
                            )
                            round_exhausted = True
                            continue

                        for conclusion_index in range(
                            self.max_conclusions_per_match + 1
                        ):
                            try:
                                conclusion = next(conclusions)
                            except StopIteration:
                                break
                            except Exception:
                                statistics.limitations.append(
                                    f"Rule {rule.identifier} failed "
                                    "while producing conclusions."
                                )
                                round_exhausted = True
                                break

                            if (
                                conclusion_index
                                >= self.max_conclusions_per_match
                            ):
                                statistics.resource_limit_reached = True
                                round_exhausted = True

                                statistics.limitations.append(
                                    f"Rule {rule.identifier} "
                                    "exceeded its conclusion limit."
                                )
                                break

                            if not isinstance(
                                conclusion,
                                RuleConclusion,
                            ):
                                statistics.limitations.append(
                                    f"Rule {rule.identifier} "
                                    "returned an invalid conclusion."
                                )
                                round_exhausted = True
                                break

                            statistics.conclusions_proposed += 1

                            # The evidence store is the authority
                            # for fact identity and justification
                            # provenance. The engine does not
                            # invent evidence identifiers.
                            fact_id = stable_identifier(
                                "fact",
                                conclusion.subject,
                                conclusion.predicate,
                                conclusion.value,
                                FactStatus.DERIVED.value,
                            )

                            existing = (
                                self.evidence_store.get_fact(
                                    fact_id
                                )
                            )

                            existing_justifications = (
                                set(existing.justification_ids)
                                if existing is not None
                                else set()
                            )

                            if (
                                existing is None
                                and len(
                                    self.evidence_store.snapshot()[
                                        "facts"
                                    ]
                                ) >= self.limits.max_facts
                            ):
                                statistics.resource_limit_reached = True
                                round_exhausted = True
                                break

                            try:
                                derived = (
                                    self.evidence_store.add_derived_fact(
                                        subject=conclusion.subject,
                                        predicate=conclusion.predicate,
                                        value=conclusion.value,
                                        rule_id=rule.identifier,
                                        premise_fact_ids=premise_ids,
                                    )
                                )
                            except (ValueError, KeyError, TypeError):
                                statistics.limitations.append(
                                    f"Rule {rule.identifier} "
                                    "produced an unsupported conclusion."
                                )
                                round_exhausted = True
                                continue

                            if existing is None:
                                statistics.new_facts += 1
                                round_changed = True

                            new_justifications = (
                                set(derived.justification_ids)
                                - existing_justifications
                            )

                            if new_justifications:
                                statistics.new_justifications += len(
                                    new_justifications
                                )
                                round_changed = True

                        if statistics.resource_limit_reached:
                            break

                    if statistics.resource_limit_reached:
                        break

                if statistics.resource_limit_reached:
                    break

                if not round_changed:
                    statistics.reached_fixed_point = (
                        not round_exhausted
                    )

                    if round_exhausted:
                        statistics.limitations.append(
                            "Reasoning ended with incomplete "
                            "rule evaluation."
                        )

                    break

            else:
                statistics.resource_limit_reached = True
                statistics.limitations.append(
                    "The maximum reasoning iteration count "
                    "was reached."
                )

            final_snapshot = self.evidence_store.snapshot()

            statistics.active_derived_facts = sum(
                1
                for fact in final_snapshot.get("facts", [])
                if (
                    fact.get("active")
                    and fact.get("status")
                    == FactStatus.DERIVED.value
                )
            )

            return statistics

    @staticmethod
    def _load_facts(
        records: list[dict[str, Any]],
    ) -> tuple[Fact, ...]:
        """
        Reconstruct fact models from the evidence snapshot.

        Snapshot conversion produces JSON-compatible values.
        Enum fields are restored to their typed representation
        before condition matching.
        """
        facts: list[Fact] = []

        for record in records:
            try:
                fact = Fact(
                    identifier=record["identifier"],
                    subject=record["subject"],
                    predicate=record["predicate"],
                    value=record["value"],
                    status=FactStatus(record["status"]),
                    evidence_ids=tuple(
                        record.get("evidence_ids", [])
                    ),
                    justification_ids=tuple(
                        record.get("justification_ids", [])
                    ),
                    validation=ValidationState(
                        record.get(
                            "validation",
                            ValidationState.UNVERIFIED.value,
                        )
                    ),
                    active=bool(record.get("active", False)),
                    recorded_at=record.get("recorded_at", ""),
                )
            except (KeyError, TypeError, ValueError):
                continue

            facts.append(fact)

        return tuple(facts)

    @staticmethod
    def _build_index(
        facts: tuple[Fact, ...],
    ) -> dict[str, tuple[Fact, ...]]:
        """
        Index active facts by predicate.

        Indexing reduces the number of candidates considered
        for each rule condition.
        """
        grouped: dict[str, list[Fact]] = defaultdict(list)

        for fact in facts:
            grouped[fact.predicate].append(fact)

        return {
            predicate: tuple(
                sorted(
                    candidates,
                    key=lambda item: item.identifier,
                )
            )
            for predicate, candidates in grouped.items()
        }

    def _match_rule(
        self,
        rule: InferenceRule,
        fact_index: Mapping[str, tuple[Fact, ...]],
    ) -> tuple[list[dict[str, Fact]], bool]:
        """
        Match all premises of a rule using bounded backtracking.

        Different condition variables may match facts from
        different subjects. Rules that require subject equality
        must check that relationship inside their evaluator.

        Each fact can satisfy at most one condition within a
        single match, preventing accidental reuse of the same
        observation as two independent premises.

        Returns:
            A list of matched bindings and a truncation flag.
        """
        candidate_groups: list[
            tuple[FactCondition, tuple[Fact, ...]]
        ] = []

        for condition in rule.conditions:
            candidates = tuple(
                fact
                for fact in fact_index.get(
                    condition.predicate,
                    (),
                )
                if _condition_matches(condition, fact)
            )

            if not candidates:
                return [], False

            candidate_groups.append(
                (condition, candidates)
            )

        matches: list[dict[str, Fact]] = []
        truncated = False

        def visit(
            index: int,
            bindings: dict[str, Fact],
            used_ids: set[str],
        ) -> None:
            """
            Explore candidate combinations with an explicit
            upper bound on retained matches.
            """
            nonlocal truncated

            if len(matches) >= self.max_matches_per_rule:
                truncated = True
                return

            if index == len(candidate_groups):
                matches.append(dict(bindings))
                return

            condition, candidates = candidate_groups[index]

            for fact in candidates:
                if truncated:
                    return

                if fact.identifier in used_ids:
                    continue

                bindings[condition.variable] = fact
                used_ids.add(fact.identifier)

                visit(
                    index + 1,
                    bindings,
                    used_ids,
                )

                used_ids.remove(fact.identifier)
                bindings.pop(condition.variable, None)

        visit(0, {}, set())

        return matches, truncated


def _same_subject(
    bindings: Mapping[str, Fact],
    *variables: str,
) -> bool:
    """Check whether selected matched facts share a subject."""
    subjects = {
        bindings[variable].subject
        for variable in variables
    }

    return len(subjects) == 1


def _derive_restricted_process(
    bindings: Mapping[str, Fact],
) -> Iterable[RuleConclusion]:
    """
    Identify a process operating with NoNewPrivs enabled.

    This is a descriptive security property, not a
    vulnerability finding.
    """
    fact = bindings["no_new_privileges"]

    if fact.value != 1:
        return ()

    return (
        RuleConclusion(
            subject=fact.subject,
            predicate="privilege_gain_restricted",
            value=True,
        ),
    )


def _derive_seccomp_active(
    bindings: Mapping[str, Fact],
) -> Iterable[RuleConclusion]:
    """
    Describe a process with a recognized seccomp mode.

    Linux seccomp modes:
        0: Disabled.
        1: Strict filtering.
        2: Filter-based enforcement.

    The rule does not claim that every system call is blocked.
    """
    fact = bindings["seccomp"]

    if fact.value not in (1, 2):
        return ()

    return (
        RuleConclusion(
            subject=fact.subject,
            predicate="seccomp_active",
            value=True,
        ),
    )


def _derive_hardened_process(
    bindings: Mapping[str, Fact],
) -> Iterable[RuleConclusion]:
    """
    Combine independently established process restrictions.

    The result describes multiple observed restrictions;
    it does not claim complete process isolation.
    """
    if not _same_subject(
        bindings,
        "privilege_restriction",
        "seccomp_restriction",
    ):
        return ()

    if (
        bindings["privilege_restriction"].value is not True
        or bindings["seccomp_restriction"].value is not True
    ):
        return ()

    return (
        RuleConclusion(
            subject=bindings[
                "privilege_restriction"
            ].subject,
            predicate="multiple_process_restrictions",
            value=True,
        ),
    )


def _derive_world_writable_executable(
    bindings: Mapping[str, Fact],
) -> Iterable[RuleConclusion]:
    """
    Flag an executable with an observed world-writable mode.

    This creates an investigation candidate, not proof of
    exploitability or privilege escalation.
    """
    writable = bindings["world_writable"]
    file_type = bindings["file_type"]

    if not _same_subject(
        bindings,
        "world_writable",
        "file_type",
    ):
        return ()

    if (
        writable.value is not True
        or file_type.value != "regular_file"
    ):
        return ()

    if not writable.subject.startswith("executable:"):
        return ()

    return (
        RuleConclusion(
            subject=writable.subject,
            predicate="executable_permission_review_candidate",
            value=True,
        ),
    )


def _derive_suid_review_candidate(
    bindings: Mapping[str, Fact],
) -> Iterable[RuleConclusion]:
    """
    Identify a root-owned SUID executable for further review.

    Root-owned SUID executables are common on Linux and are
    not automatically vulnerabilities.

    This conclusion only indicates that later assessment may
    need to consider the executable and its security context.
    """
    suid = bindings["setuid"]
    owner = bindings["owner_uid"]

    if not _same_subject(
        bindings,
        "setuid",
        "owner_uid",
    ):
        return ()

    if suid.value is not True or owner.value != 0:
        return ()

    if not suid.subject.startswith("executable:"):
        return ()

    return (
        RuleConclusion(
            subject=suid.subject,
            predicate="root_suid_review_candidate",
            value=True,
        ),
    )


def register_builtin_rules(
    registry: RuleRegistry,
) -> None:
    """
    Register EnvSight's initial trusted reasoning rules.

    These rules intentionally derive conservative, descriptive
    facts rather than declaring vulnerabilities from isolated
    observations.

    Additional rules will be introduced alongside adaptive
    discovery and security assessment.
    """
    registry.register(
        InferenceRule(
            identifier="process.no_new_privileges",
            description=(
                "Identify processes with NoNewPrivs enabled."
            ),
            conditions=(
                FactCondition(
                    variable="no_new_privileges",
                    predicate="no_new_privileges",
                    expected_value=1,
                    match_value=True,
                ),
            ),
            evaluator=_derive_restricted_process,
        )
    )

    registry.register(
        InferenceRule(
            identifier="process.seccomp_active",
            description=(
                "Identify processes with active seccomp restrictions."
            ),
            conditions=(
                FactCondition(
                    variable="seccomp",
                    predicate="seccomp_mode",
                ),
            ),
            evaluator=_derive_seccomp_active,
        )
    )

    registry.register(
        InferenceRule(
            identifier="process.multiple_restrictions",
            description=(
                "Correlate independent process restrictions."
            ),
            conditions=(
                FactCondition(
                    variable="privilege_restriction",
                    predicate="privilege_gain_restricted",
                    expected_value=True,
                    match_value=True,
                ),
                FactCondition(
                    variable="seccomp_restriction",
                    predicate="seccomp_active",
                    expected_value=True,
                    match_value=True,
                ),
            ),
            evaluator=_derive_hardened_process,
        )
    )

    registry.register(
        InferenceRule(
            identifier="permissions.world_writable_executable",
            description=(
                "Identify executable permission review candidates."
            ),
            conditions=(
                FactCondition(
                    variable="world_writable",
                    predicate="world_writable",
                    expected_value=True,
                    match_value=True,
                ),
                FactCondition(
                    variable="file_type",
                    predicate="file_type",
                    expected_value="regular_file",
                    match_value=True,
                ),
            ),
            evaluator=_derive_world_writable_executable,
        )
    )

    registry.register(
        InferenceRule(
            identifier="permissions.root_suid_review",
            description=(
                "Identify root-owned SUID executable review candidates."
            ),
            conditions=(
                FactCondition(
                    variable="setuid",
                    predicate="setuid",
                    expected_value=True,
                    match_value=True,
                ),
                FactCondition(
                    variable="owner_uid",
                    predicate="owner_uid",
                    expected_value=0,
                    match_value=True,
                ),
            ),
            evaluator=_derive_suid_review_candidate,
        )
    )
