"""
EnvSight — Evidence-Based Linux Privilege Assessment.

This module evaluates Linux security observations and produces
structured, provenance-backed assessment findings.

Responsibilities:

- Correlate security-relevant facts from the evidence store.
- Evaluate the prerequisites of trusted assessment rules.
- Distinguish candidates from independently verified conditions.
- Identify configuration and permission review opportunities.
- Preserve evidence identifiers and supporting fact identifiers.
- Record incomplete or contradictory assessment conditions.
- Describe potential impact without claiming exploitation.
- Recommend defensive remediation and further validation.
- Enforce assessment scope and resource limits.
- Produce deterministic, deduplicated security findings.

Assessment lifecycle:

    Observed security metadata
        -> Grounded facts
        -> Assessment rule
        -> Candidate finding
        -> Prerequisite evaluation
        -> Verified or inconclusive assessment
        -> Optional separate privilege verification

The final privilege-verification stage is not implemented here.
It belongs to EnvSight's privilege-context subsystem.

Important distinctions:

- A SUID executable is not automatically vulnerable.
- A root-owned executable is not proof of privilege escalation.
- A writable executable is not proof of exploitable execution.
- Sudo installation does not establish sudo authorization.
- Root UID observed in one process does not elevate another.
- A successful inspection command does not prove a transition.
- Unverified facts cannot satisfy verified prerequisites.

Security principles:

1. Assessment rules are trusted application code.
2. Evidence is never executed as code.
3. No exploit payloads are generated or launched here.
4. No authentication credentials are requested or collected.
5. No filesystem changes are performed.
6. No network connections are initiated.
7. Findings must retain evidence provenance.
8. Missing prerequisites are reported, not silently assumed.
9. Contradictions must not be hidden.
10. A privilege transition requires separate verification.

The module is designed to operate with the existing EvidenceStore,
SecurityFinding model, and ResourceLimits policy.
"""

from __future__ import annotations

import json
import threading

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from .evidence import EvidenceStore
from .models import (
    Fact,
    FactStatus,
    FindingState,
    PrivilegeContext,
    SecurityFinding,
    ValidationState,
    stable_identifier,
    to_json_compatible,
)
from .policy import ResourceLimits


# Only trusted application code may register assessment rules.
#
# Assessment evaluators must be deterministic, side-effect-free,
# and must not execute commands or inspect additional files.
AssessmentEvaluator = Callable[
    [Mapping[str, tuple[Fact, ...]]],
    Iterable["AssessmentCandidate"],
]


_UNUSABLE_STATES = frozenset(
    {
        ValidationState.STALE,
        ValidationState.CONTRADICTED,
        ValidationState.INCONCLUSIVE,
        ValidationState.BLOCKED,
        ValidationState.NOT_APPLICABLE,
    }
)


@dataclass(frozen=True, slots=True)
class AssessmentCandidate:
    """
    Represent one security condition proposed by a trusted rule.

    Supporting facts must already exist in the evidence store.

    required_fact_ids:
        Facts that must be independently VERIFIED before the
        candidate may be classified as prerequisites verified.

    supporting_fact_ids:
        Facts providing the broader evidence and context.

    Missing or unverified required facts must not be silently
    treated as established prerequisites.
    """

    category: str
    title: str
    description: str
    affected_component: str
    supporting_fact_ids: tuple[str, ...]
    required_fact_ids: tuple[str, ...] = ()
    relevant_paths: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    impact: str = ""
    limitations: str = ""
    remediation: str = ""

    def __post_init__(self) -> None:
        """Validate required candidate fields and identifiers."""
        for name in (
            "category",
            "title",
            "description",
            "affected_component",
        ):
            value = getattr(self, name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Assessment candidate {name} must be nonempty."
                )

        if not self.supporting_fact_ids:
            raise ValueError(
                "Assessment candidates require supporting facts."
            )

        for identifier in (
            self.supporting_fact_ids
            + self.required_fact_ids
        ):
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError(
                    "Supporting fact identifiers must be nonempty."
                )


@dataclass(frozen=True, slots=True)
class AssessmentRule:
    """
    Define one trusted privilege-assessment rule.

    required_predicates:
        Every predicate must have at least one active, grounded
        fact before the evaluator is called.

    evaluator:
        Correlates facts and returns bounded candidate findings.

    Rule registration never grants privilege-transition
    authorization or bypasses the inspection policy.
    """

    identifier: str
    description: str
    required_predicates: tuple[str, ...]
    evaluator: AssessmentEvaluator
    enabled: bool = True

    def __post_init__(self) -> None:
        """Validate the assessment rule definition."""
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise ValueError("Assessment rule ID must be nonempty.")

        if not self.required_predicates:
            raise ValueError(
                "Assessment rules require at least one predicate."
            )

        if any(
            not isinstance(value, str) or not value.strip()
            for value in self.required_predicates
        ):
            raise ValueError(
                "Assessment predicates must be nonempty."
            )

        if not callable(self.evaluator):
            raise TypeError("Assessment evaluator must be callable.")


@dataclass(slots=True)
class AssessmentStatistics:
    """Record the outcome of one assessment invocation."""

    rules_evaluated: int = 0
    candidates_evaluated: int = 0
    findings_created: int = 0
    prerequisites_verified: int = 0
    inconclusive_findings: int = 0
    blocked_findings: int = 0
    resource_limit_reached: bool = False
    limitations: list[str] = field(default_factory=list)


def _canonical(value: Any) -> str:
    """Normalize a JSON-compatible value for stable comparison."""
    return json.dumps(
        to_json_compatible(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _usable(fact: Fact) -> bool:
    """
    Determine whether a fact is currently grounded and usable.

    Unverified facts remain usable as assessment evidence,
    but cannot independently satisfy verified prerequisites.
    """
    return (
        fact.active
        and fact.status != FactStatus.HYPOTHESIS
        and fact.validation not in _UNUSABLE_STATES
    )


def _load_facts(
    evidence_store: EvidenceStore,
) -> tuple[Fact, ...]:
    """
    Reconstruct current fact models from the evidence snapshot.

    The store remains authoritative for fact lifecycle and
    evidence-grounded support.
    """
    records = evidence_store.snapshot().get("facts", [])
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

        facts.append(fact)

    return tuple(
        sorted(facts, key=lambda fact: fact.identifier)
    )


def _index_facts(
    facts: tuple[Fact, ...],
) -> dict[str, tuple[Fact, ...]]:
    """Group usable facts by their exact predicate."""
    grouped: dict[str, list[Fact]] = {}

    for fact in facts:
        if _usable(fact):
            grouped.setdefault(fact.predicate, []).append(fact)

    return {
        predicate: tuple(values)
        for predicate, values in grouped.items()
    }


def _facts_by_subject(
    facts: tuple[Fact, ...],
) -> dict[str, dict[str, tuple[Fact, ...]]]:
    """
    Group usable facts by subject and predicate.

    This prevents combining unrelated executable metadata
    merely because the attributes have matching names.
    """
    grouped: dict[str, dict[str, list[Fact]]] = {}

    for fact in facts:
        if not _usable(fact):
            continue

        subject_group = grouped.setdefault(fact.subject, {})
        subject_group.setdefault(fact.predicate, []).append(fact)

    return {
        subject: {
            predicate: tuple(values)
            for predicate, values in predicates.items()
        }
        for subject, predicates in grouped.items()
    }


def _matching(
    facts: tuple[Fact, ...],
    expected: Any,
) -> tuple[Fact, ...]:
    """Return facts with the expected JSON-compatible value."""
    expected_value = _canonical(expected)

    return tuple(
        fact
        for fact in facts
        if _canonical(fact.value) == expected_value
    )


def _unique_ids(values: Iterable[str]) -> tuple[str, ...]:
    """Return sorted, unique identifiers."""
    return tuple(sorted(set(values)))


class AssessmentRegistry:
    """
    Maintain an explicit registry of trusted assessment rules.

    No rules are loaded from the environment being inspected.
    """

    def __init__(self) -> None:
        """Initialize an empty rule registry."""
        self._rules: dict[str, AssessmentRule] = {}

    def register(self, rule: AssessmentRule) -> None:
        """Register a uniquely identified assessment rule."""
        if rule.identifier in self._rules:
            raise ValueError(
                f"Duplicate assessment rule: {rule.identifier}"
            )

        self._rules[rule.identifier] = rule

    def rules(self) -> tuple[AssessmentRule, ...]:
        """Return enabled rules in deterministic order."""
        return tuple(
            self._rules[identifier]
            for identifier in sorted(self._rules)
            if self._rules[identifier].enabled
        )


class PrivilegeAssessmentEngine:
    """
    Evaluate grounded Linux security facts.

    This engine does not execute privilege transitions.

    It produces candidate findings and evaluates whether
    supporting prerequisites are independently verified.

    An authorized privilege-transition subsystem may later
    consume assessment results, but must independently enforce
    policy and verify any resulting execution context.
    """

    def __init__(
        self,
        *,
        evidence_store: EvidenceStore,
        registry: AssessmentRegistry,
        limits: ResourceLimits | None = None,
        max_candidates_per_rule: int = 256,
        max_findings: int = 2048,
    ) -> None:
        """Initialize the bounded assessment engine."""
        if max_candidates_per_rule <= 0:
            raise ValueError(
                "max_candidates_per_rule must be positive."
            )

        if max_findings <= 0:
            raise ValueError("max_findings must be positive.")

        self.evidence_store = evidence_store
        self.registry = registry
        self.limits = limits or ResourceLimits()

        self.max_candidates_per_rule = max_candidates_per_rule
        self.max_findings = max_findings

        self._lock = threading.RLock()
        self._findings: dict[str, SecurityFinding] = {}

    def assess(self) -> AssessmentStatistics:
        """
        Evaluate all applicable rules against current facts.

        Findings are rebuilt from current evidence on each call.
        This prevents withdrawn evidence from leaving previously
        generated findings incorrectly classified as supported.

        The assessment reports incomplete processing when a
        configured resource limit is reached.
        """
        with self._lock:
            statistics = AssessmentStatistics()
            facts = _load_facts(self.evidence_store)

            if len(facts) > self.limits.max_facts:
                statistics.resource_limit_reached = True
                statistics.limitations.append(
                    "The evidence store exceeds the fact limit."
                )
                self._findings.clear()
                return statistics

            fact_lookup = {
                fact.identifier: fact
                for fact in facts
            }

            indexed = _index_facts(facts)
            findings: dict[str, SecurityFinding] = {}

            for rule in self.registry.rules():
                if not all(
                    indexed.get(predicate)
                    for predicate in rule.required_predicates
                ):
                    continue

                statistics.rules_evaluated += 1

                try:
                    candidates = iter(rule.evaluator(indexed))
                except Exception:
                    statistics.limitations.append(
                        f"Assessment rule {rule.identifier} failed."
                    )
                    continue

                for index in range(
                    self.max_candidates_per_rule + 1
                ):
                    try:
                        candidate = next(candidates)
                    except StopIteration:
                        break
                    except Exception:
                        statistics.limitations.append(
                            f"Assessment rule {rule.identifier} "
                            "failed while generating candidates."
                        )
                        break

                    if index >= self.max_candidates_per_rule:
                        statistics.resource_limit_reached = True
                        statistics.limitations.append(
                            f"Assessment rule {rule.identifier} "
                            "exceeded its candidate limit."
                        )
                        break

                    if not isinstance(
                        candidate,
                        AssessmentCandidate,
                    ):
                        statistics.limitations.append(
                            f"Assessment rule {rule.identifier} "
                            "returned an invalid candidate."
                        )
                        continue

                    statistics.candidates_evaluated += 1

                    finding = self._evaluate_candidate(
                        rule,
                        candidate,
                        fact_lookup,
                    )

                    if finding is None:
                        statistics.limitations.append(
                            f"Assessment rule {rule.identifier} "
                            "referenced unavailable supporting facts."
                        )
                        continue

                    existing = findings.get(finding.identifier)

                    if existing is not None:
                        # A repeated logical finding is not
                        # counted as a separate discovery.
                        continue

                    if len(findings) >= self.max_findings:
                        statistics.resource_limit_reached = True
                        statistics.limitations.append(
                            "The maximum finding count was reached."
                        )
                        break

                    findings[finding.identifier] = finding
                    statistics.findings_created += 1

                    if (
                        finding.state
                        == FindingState.PREREQUISITES_VERIFIED
                    ):
                        statistics.prerequisites_verified += 1

                    elif finding.state == FindingState.INCONCLUSIVE:
                        statistics.inconclusive_findings += 1

                    elif finding.state == FindingState.BLOCKED:
                        statistics.blocked_findings += 1

                if statistics.resource_limit_reached:
                    break

            self._findings = findings
            return statistics

    @staticmethod
    def _evaluate_candidate(
        rule: AssessmentRule,
        candidate: AssessmentCandidate,
        fact_lookup: Mapping[str, Fact],
    ) -> SecurityFinding | None:
        """
        Evaluate the provenance and prerequisites of a candidate.

        All supporting facts must exist and remain usable.

        If no independently verified prerequisites were specified,
        the finding remains a candidate.

        Explicit required facts that are not VERIFIED produce
        an inconclusive finding, not a verified opportunity.
        """
        supporting_ids = _unique_ids(
            candidate.supporting_fact_ids
        )

        required_ids = _unique_ids(
            candidate.required_fact_ids
        )

        all_ids = _unique_ids(
            supporting_ids + required_ids
        )

        supporting_facts: list[Fact] = []

        for identifier in supporting_ids:
            fact = fact_lookup.get(identifier)

            if fact is None or not _usable(fact):
                return None

            supporting_facts.append(fact)

        missing_required: list[str] = []
        verified_required: list[str] = []

        for identifier in required_ids:
            fact = fact_lookup.get(identifier)

            if (
                fact is not None
                and _usable(fact)
                and fact.validation == ValidationState.VERIFIED
            ):
                verified_required.append(identifier)
            else:
                missing_required.append(identifier)

        if missing_required:
            state = FindingState.INCONCLUSIVE
            validation = ValidationState.INCONCLUSIVE

        elif required_ids:
            state = FindingState.PREREQUISITES_VERIFIED
            validation = ValidationState.VERIFIED

        else:
            state = FindingState.CANDIDATE
            validation = ValidationState.UNVERIFIED

        evidence_ids: set[str] = set()

        for fact in supporting_facts:
            evidence_ids.update(fact.evidence_ids)

        for identifier in verified_required:
            fact = fact_lookup[identifier]
            evidence_ids.update(fact.evidence_ids)

        # The identifier includes the rule and logical
        # component, but not transient timestamps or status.
        # Reassessment therefore retains stable finding IDs.
        identifier = stable_identifier(
            "security_finding",
            rule.identifier,
            candidate.category,
            candidate.affected_component,
            candidate.title,
        )

        limitations = candidate.limitations.strip()

        if missing_required:
            additional = (
                "One or more required facts are unavailable "
                "or have not been independently verified."
            )

            limitations = (
                f"{limitations} {additional}".strip()
            )

        return SecurityFinding(
            identifier=identifier,
            category=candidate.category,
            title=candidate.title,
            description=candidate.description,
            affected_component=candidate.affected_component,
            state=state,
            evidence_ids=tuple(sorted(evidence_ids)),
            fact_ids=all_ids,
            relevant_paths=tuple(
                sorted(set(candidate.relevant_paths))
            ),
            prerequisites=candidate.prerequisites,
            impact=candidate.impact,
            limitations=limitations,
            remediation=candidate.remediation,
            validation=validation,
        )

    def findings(self) -> tuple[SecurityFinding, ...]:
        """Return current findings in deterministic order."""
        with self._lock:
            return tuple(
                self._findings[identifier]
                for identifier in sorted(self._findings)
            )


def _root_suid_candidates(
    facts: Mapping[str, tuple[Fact, ...]],
) -> Iterable[AssessmentCandidate]:
    """
    Correlate root-owned SUID executables without double-counting aliases.

    Two paths are grouped only when each has exactly one matching,
    well-formed filesystem identity. Missing or contradictory identity
    evidence leaves the paths separate. No filesystem operations occur.
    """
    predicates = (
        "root_suid_review_candidate",
        "setuid",
        "owner_uid",
        "file_type",
        "filesystem_identity",
    )
    all_facts = tuple(
        fact for predicate in predicates
        for fact in facts.get(predicate, ())
    )
    by_subject = _facts_by_subject(all_facts)

    # A group contains (path, supporting IDs) pairs.
    grouped: dict[tuple[str, str], list[tuple[str, tuple[str, ...]]]] = {}

    for subject, attributes in sorted(by_subject.items()):
        if not subject.startswith("executable:"):
            continue

        candidate = _matching(
            attributes.get("root_suid_review_candidate", ()), True
        )
        suid = _matching(attributes.get("setuid", ()), True)
        owner = _matching(attributes.get("owner_uid", ()), 0)
        regular = _matching(
            attributes.get("file_type", ()), "regular_file"
        )
        if not (candidate and suid and owner and regular):
            continue

        path = subject.removeprefix("executable:")
        supporting_ids = _unique_ids(
            fact.identifier
            for matches in (candidate, suid, owner, regular)
            for fact in matches
        )

        identities = attributes.get("filesystem_identity", ())
        identity_values = {fact.value for fact in identities
                           if isinstance(fact.value, str)}
        valid_identity = None
        if len(identities) == 1 and len(identity_values) == 1:
            value = next(iter(identity_values))
            parts = value.split(":")
            if (
                len(parts) == 2
                and all(part.isascii() and part.isdecimal() for part in parts)
            ):
                valid_identity = (int(parts[0]), int(parts[1]))
                supporting_ids = _unique_ids(
                    supporting_ids + (identities[0].identifier,)
                )

        # Namespaced keys prevent an identity-less path from
        # accidentally merging with a valid filesystem identity.
        key = (
            ("identity", f"{valid_identity[0]}:{valid_identity[1]}")
            if valid_identity is not None
            else ("path", path)
        )
        grouped.setdefault(key, []).append((path, supporting_ids))

    for members in sorted(grouped.values(), key=lambda group: min(p for p, _ in group)):
        paths = tuple(sorted(path for path, _ in members))
        supporting_ids = _unique_ids(
            identifier
            for _, identifiers in members
            for identifier in identifiers
        )

        yield AssessmentCandidate(
            category="privileged_executable",
            title="Root-owned SUID executable requires review",
            description=(
                "A reviewed executable has the SUID permission "
                "bit and is owned by UID 0. This configuration "
                "may be expected and does not establish a "
                "privilege-escalation vulnerability."
            ),
            affected_component=paths[0],
            supporting_fact_ids=supporting_ids,
            relevant_paths=paths,
            prerequisites=(
                "Confirm the executable is an intended SUID binary.",
                "Review ownership, integrity, and trusted execution paths.",
                "Assess applicable security controls and authorization.",
            ),
            impact=(
                "An actual implementation or configuration flaw "
                "in a privileged executable could increase risk."
            ),
            limitations=(
                "No unsafe execution or privilege transition "
                "has been attempted or demonstrated."
            ),
            remediation=(
                "Remove unnecessary SUID permissions, keep the "
                "package updated, and restrict privileged "
                "execution to approved use cases."
            ),
        )


def _writable_executable_candidates(
    facts: Mapping[str, tuple[Fact, ...]],
) -> Iterable[AssessmentCandidate]:
    """
    Identify world-writable reviewed executable metadata.

    Writable permissions alone do not prove that the current
    user can modify the file or that a privileged consumer
    executes it.
    """
    relevant_predicates = (
        "executable_permission_review_candidate",
        "world_writable",
        "file_type",
        "owner_uid",
    )

    all_facts = tuple(
        fact
        for predicate in relevant_predicates
        for fact in facts.get(predicate, ())
    )

    by_subject = _facts_by_subject(all_facts)

    for subject, attributes in sorted(by_subject.items()):
        if not subject.startswith("executable:"):
            continue

        review = _matching(
            attributes.get(
                "executable_permission_review_candidate",
                (),
            ),
            True,
        )

        writable = _matching(
            attributes.get("world_writable", ()),
            True,
        )

        regular = _matching(
            attributes.get("file_type", ()),
            "regular_file",
        )

        if not (review and writable and regular):
            continue

        path = subject.removeprefix("executable:")

        supporting_ids = _unique_ids(
            (
                review[0].identifier,
                writable[0].identifier,
                regular[0].identifier,
            )
        )

        yield AssessmentCandidate(
            category="executable_permissions",
            title="Reviewed executable is world-writable",
            description=(
                "A reviewed regular executable has a "
                "world-writable permission bit. The actual "
                "security impact depends on access controls, "
                "filesystem behavior, and execution context."
            ),
            affected_component=path,
            supporting_fact_ids=supporting_ids,
            relevant_paths=(path,),
            prerequisites=(
                "Confirm the effective access-control policy.",
                "Identify whether privileged processes execute the file.",
                "Verify file integrity and ownership.",
            ),
            impact=(
                "Unauthorized modification of a trusted executable "
                "could compromise processes that subsequently run it."
            ),
            limitations=(
                "No file modification or privileged execution "
                "has been performed."
            ),
            remediation=(
                "Remove unnecessary write permissions, enforce "
                "appropriate ownership, and monitor executable "
                "integrity."
            ),
        )


def _sudo_configuration_candidates(
    facts: Mapping[str, tuple[Fact, ...]],
) -> Iterable[AssessmentCandidate]:
    """
    Identify potentially weak sudo configuration permissions.

    This rule inspects metadata only and does not parse sudoers
    policy contents or infer available sudo commands.
    """
    relevant_predicates = (
        "file_type",
        "world_writable",
        "owner_uid",
    )

    all_facts = tuple(
        fact
        for predicate in relevant_predicates
        for fact in facts.get(predicate, ())
    )

    by_subject = _facts_by_subject(all_facts)

    for subject, attributes in sorted(by_subject.items()):
        if not subject.startswith("sudo-path:"):
            continue

        writable = _matching(
            attributes.get("world_writable", ()),
            True,
        )

        if not writable:
            continue

        path = subject.removeprefix("sudo-path:")

        if path not in (
            "/etc/sudoers",
            "/etc/sudoers.d",
        ):
            continue

        supporting_ids = tuple(
            fact.identifier
            for fact in writable
        )

        yield AssessmentCandidate(
            category="sudo_configuration",
            title="Sudo policy path requires permission review",
            description=(
                "A sudo policy path has a world-writable "
                "permission indicator. Its effective security "
                "impact requires additional validation."
            ),
            affected_component=path,
            supporting_fact_ids=supporting_ids,
            relevant_paths=(path,),
            prerequisites=(
                "Verify the effective filesystem access controls.",
                "Review sudo policy ownership and integrity.",
                "Confirm how sudo loads the affected policy path.",
            ),
            impact=(
                "Unauthorized changes to privileged authorization "
                "policy could create significant security risk."
            ),
            limitations=(
                "Sudo policy contents were not read, modified, "
                "or executed."
            ),
            remediation=(
                "Restrict sudo policy write access to authorized "
                "administrators and audit configuration changes."
            ),
        )


def _process_restriction_candidates(
    facts: Mapping[str, tuple[Fact, ...]],
) -> Iterable[AssessmentCandidate]:
    """
    Report security restrictions relevant to later assessment.

    This is contextual assessment information, not a
    privilege-escalation vulnerability.
    """
    restrictions = facts.get(
        "multiple_process_restrictions",
        (),
    )

    for fact in restrictions:
        if fact.value is not True:
            continue

        yield AssessmentCandidate(
            category="process_security_controls",
            title="Multiple process security restrictions observed",
            description=(
                "The current process has multiple observed "
                "security restrictions. These controls must be "
                "considered before assessing privileged behavior."
            ),
            affected_component=fact.subject,
            supporting_fact_ids=(fact.identifier,),
            impact=(
                "Security restrictions may constrain process "
                "behavior and reduce some attack opportunities."
            ),
            limitations=(
                "The presence of these controls does not prove "
                "complete isolation or the absence of vulnerabilities."
            ),
            remediation=(
                "Maintain appropriate process isolation, "
                "least privilege, and security-control monitoring."
            ),
        )


def register_builtin_assessment_rules(
    registry: AssessmentRegistry,
) -> None:
    """
    Register EnvSight's initial Linux assessment rules.

    These rules produce conservative findings grounded in
    existing system and security collector observations.

    No rule authorizes or executes a privilege transition.
    """
    registry.register(
        AssessmentRule(
            identifier="assessment.root_suid_executable",
            description=(
                "Review root-owned SUID executable metadata."
            ),
            required_predicates=(
                "root_suid_review_candidate",
                "setuid",
                "owner_uid",
                "file_type",
            ),
            evaluator=_root_suid_candidates,
        )
    )

    registry.register(
        AssessmentRule(
            identifier="assessment.world_writable_executable",
            description=(
                "Review writable executable permissions."
            ),
            required_predicates=(
                "executable_permission_review_candidate",
                "world_writable",
                "file_type",
            ),
            evaluator=_writable_executable_candidates,
        )
    )

    registry.register(
        AssessmentRule(
            identifier="assessment.sudo_policy_permissions",
            description=(
                "Review sudo policy path permissions."
            ),
            required_predicates=(
                "world_writable",
                "file_type",
            ),
            evaluator=_sudo_configuration_candidates,
        )
    )

    registry.register(
        AssessmentRule(
            identifier="assessment.process_restrictions",
            description=(
                "Record process restrictions relevant to "
                "privilege assessment."
            ),
            required_predicates=(
                "multiple_process_restrictions",
            ),
            evaluator=_process_restriction_candidates,
        )
    )
