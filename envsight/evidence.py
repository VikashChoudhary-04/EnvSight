
"""
EnvSight — Evidence Normalization and Lifecycle Management.

This module maintains the evidence and fact records used by
EnvSight's recursive environment intelligence engine.

Responsibilities:

- Normalize collected observations into structured evidence.
- Deduplicate equivalent observations, evidence, and facts.
- Preserve source provenance and supporting evidence identifiers.
- Track observed, derived, and hypothetical facts separately.
- Maintain independent reasoning justifications.
- Retract unsupported conclusions when evidence is withdrawn.
- Detect contradictory active facts without hiding either side.
- Provide indexed lookups for incremental reasoning.
- Export a consistent snapshot for downstream reporting.

Security and correctness principles:

1. Collected data is never interpreted as executable code.
2. Evidence values must be JSON-compatible and bounded upstream.
3. Observed information is not automatically verified as true.
4. A derived conclusion requires an active, grounded justification.
5. Circular reasoning cannot establish a fact without an
   independently grounded observation.
6. Removing one justification must not remove a conclusion that
   remains supported by another valid justification.
7. Contradictory observations remain visible for investigation.
8. Retraction must propagate through dependent conclusions.
9. Provenance is retained even when evidence becomes inactive.
10. This module does not perform filesystem inspection, command
    execution, or privilege escalation.

The store uses in-memory indexes. It is intended for bounded
analysis runs, with resource limits enforced by the coordinating
application and its collection and reasoning subsystems.
"""

from __future__ import annotations

import json
import threading

from dataclasses import replace
from typing import Any

from .models import (
    Contradiction,
    Evidence,
    EvidenceSource,
    Fact,
    FactStatus,
    Observation,
    ReasoningJustification,
    ValidationState,
    stable_identifier,
    to_json_compatible,
)


# Evidence in these states cannot establish a grounded fact.
#
# Inconclusive evidence remains available for reporting but is
# not treated as proof of a conclusion.
_UNSUPPORTED_STATES = frozenset(
    {
        ValidationState.CONTRADICTED,
        ValidationState.STALE,
        ValidationState.BLOCKED,
        ValidationState.NOT_APPLICABLE,
        ValidationState.INCONCLUSIVE,
    }
)


def _normalize_value(value: Any) -> Any:
    """
    Normalize a value into an independent JSON-compatible object.

    JSON round-tripping also rejects unsupported Python objects
    and non-finite numeric values.

    This operation does not redact secrets. Collectors must
    sanitize sensitive information before calling the store.
    """
    converted = to_json_compatible(value)

    return json.loads(
        json.dumps(
            converted,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        )
    )


def _canonical_value(value: Any) -> str:
    """
    Return a deterministic representation for value comparison.

    Dictionary key order does not affect equality. Values with
    different JSON representations remain distinguishable.
    """
    return json.dumps(
        _normalize_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _validate_text(value: str, name: str) -> str:
    """
    Require a nonempty textual identifier or attribute.

    Whitespace-only identifiers are rejected, but meaningful
    leading and trailing whitespace is preserved in the value.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")

    return value


def _unique_ids(values: tuple[str, ...]) -> tuple[str, ...]:
    """
    Return a deterministic collection of unique identifiers.

    Identifiers are sorted so that their input order does not
    change the logical identity of a fact or justification.
    """
    if not all(
        isinstance(value, str) and bool(value.strip())
        for value in values
    ):
        raise ValueError("Supporting identifiers must be nonempty.")

    return tuple(sorted(set(values)))


class EvidenceStore:
    """
    Maintain normalized evidence and supported logical facts.

    The store separates retained records from their current
    active state. Withdrawing evidence changes its availability
    without destroying the original provenance record.

    Public operations use a reentrant lock so an individual
    update or snapshot does not observe partially changed indexes.

    The lock protects this store's internal structures; it does
    not make external collector or executor operations atomic.
    """

    def __init__(self) -> None:
        """Initialize empty record indexes and lifecycle state."""
        self._lock = threading.RLock()

        self._observations: dict[str, Observation] = {}
        self._evidence: dict[str, Evidence] = {}
        self._facts: dict[str, Fact] = {}
        self._justifications: dict[
            str, ReasoningJustification
        ] = {}

        # Withdrawn observations remain in the historical index.
        self._withdrawn_observations: set[str] = set()

        # Explicitly withdrawn evidence cannot be reactivated
        # merely because an unrelated record is updated.
        self._withdrawn_evidence: set[str] = set()

        # A withdrawn justification is retained for provenance.
        self._withdrawn_justifications: set[str] = set()

        # Index facts by subject and predicate for fast retrieval.
        self._fact_index: dict[
            tuple[str, str], set[str]
        ] = {}

        # Reverse indexes support provenance inspection and
        # dependency-aware reasoning in later modules.
        self._evidence_by_observation: dict[
            str, set[str]
        ] = {}

        self._justifications_by_premise: dict[
            str, set[str]
        ] = {}

        self._justifications_by_conclusion: dict[
            str, set[str]
        ] = {}

        self._active_evidence_ids: set[str] = set()

    def add_observation(
        self,
        *,
        category: str,
        subject: str,
        attribute: str,
        value: Any,
        source: EvidenceSource,
        validation: ValidationState = ValidationState.UNVERIFIED,
    ) -> Observation:
        """
        Add or deduplicate a collected observation.

        Equivalent observations from the same source receive
        the same identifier, regardless of collection timestamp.

        A separate observation from another source retains
        independent provenance.
        """
        _validate_text(category, "category")
        _validate_text(subject, "subject")
        _validate_text(attribute, "attribute")

        if not isinstance(source, EvidenceSource):
            raise TypeError("source must be an EvidenceSource.")

        if not isinstance(validation, ValidationState):
            raise TypeError("Invalid observation validation state.")

        normalized = _normalize_value(value)

        identifier = stable_identifier(
            "observation",
            category,
            subject,
            attribute,
            normalized,
            source.source_type,
            source.locator,
            source.collector,
            source.action_id,
            source.privilege_context_id,
        )

        with self._lock:
            existing = self._observations.get(identifier)

            if existing is not None:
                return existing

            observation = Observation(
                identifier=identifier,
                category=category,
                subject=subject,
                attribute=attribute,
                value=normalized,
                source=source,
                validation=validation,
            )

            self._observations[identifier] = observation
            return observation

    def normalize_observation(
        self,
        observation_id: str,
    ) -> Evidence:
        """
        Convert an observation into normalized evidence.

        The normalized evidence retains the observation ID and
        its source provenance.

        The original observation validation state is preserved;
        normalization does not imply independent verification.
        """
        with self._lock:
            observation = self._observations[observation_id]

            identifier = stable_identifier(
                "evidence",
                observation.subject,
                observation.attribute,
                observation.value,
            )

            existing = self._evidence.get(identifier)

            if existing is not None:
                observation_ids = _unique_ids(
                    existing.observation_ids
                    + (observation_id,)
                )

                updated = replace(
                    existing,
                    observation_ids=observation_ids,
                )

                self._evidence[identifier] = updated

            else:
                updated = Evidence(
                    identifier=identifier,
                    subject=observation.subject,
                    predicate=observation.attribute,
                    value=observation.value,
                    observation_ids=(observation_id,),
                    validation=observation.validation,
                )

                self._evidence[identifier] = updated

            self._evidence_by_observation.setdefault(
                observation_id, set()
            ).add(identifier)

            self._refresh_support()
            return self._evidence[identifier]

    def add_observed_fact(
        self,
        evidence_id: str,
    ) -> Fact:
        """
        Create or update a fact supported by normalized evidence.

        Equivalent observed facts are deduplicated by their
        subject, predicate, and value.

        Additional independent evidence can support the same fact.
        """
        with self._lock:
            evidence = self._evidence[evidence_id]

            identifier = stable_identifier(
                "fact",
                evidence.subject,
                evidence.predicate,
                evidence.value,
                FactStatus.OBSERVED.value,
            )

            existing = self._facts.get(identifier)

            if existing is not None:
                evidence_ids = _unique_ids(
                    existing.evidence_ids + (evidence_id,)
                )

                updated = replace(
                    existing,
                    evidence_ids=evidence_ids,
                )

            else:
                updated = Fact(
                    identifier=identifier,
                    subject=evidence.subject,
                    predicate=evidence.predicate,
                    value=evidence.value,
                    status=FactStatus.OBSERVED,
                    evidence_ids=(evidence_id,),
                )

            self._facts[identifier] = updated
            self._index_fact(updated)

            self._refresh_support()
            return self._facts[identifier]

    def add_hypothesis(
        self,
        *,
        subject: str,
        predicate: str,
        value: Any,
    ) -> Fact:
        """
        Record a hypothesis without treating it as established.

        Hypotheses are visible to analysis and reporting but
        cannot independently ground derived conclusions.
        """
        _validate_text(subject, "subject")
        _validate_text(predicate, "predicate")

        normalized = _normalize_value(value)

        identifier = stable_identifier(
            "fact",
            subject,
            predicate,
            normalized,
            FactStatus.HYPOTHESIS.value,
        )

        with self._lock:
            existing = self._facts.get(identifier)

            if existing is not None:
                return existing

            fact = Fact(
                identifier=identifier,
                subject=subject,
                predicate=predicate,
                value=normalized,
                status=FactStatus.HYPOTHESIS,
                validation=ValidationState.UNVERIFIED,
            )

            self._facts[identifier] = fact
            self._index_fact(fact)
            return fact

    def add_derived_fact(
        self,
        *,
        subject: str,
        predicate: str,
        value: Any,
        rule_id: str,
        premise_fact_ids: tuple[str, ...],
        evidence_ids: tuple[str, ...] = (),
    ) -> Fact:
        """
        Add a derived conclusion with one reasoning justification.

        All premises and explicitly referenced evidence must
        already exist.

        The justification is retained even if its prerequisites
        are currently inactive. The conclusion becomes active
        only when it has grounded support.

        Multiple independent justifications can support the
        same derived fact.
        """
        _validate_text(subject, "subject")
        _validate_text(predicate, "predicate")
        _validate_text(rule_id, "rule_id")

        premises = _unique_ids(premise_fact_ids)
        supports = _unique_ids(evidence_ids)

        if not premises and not supports:
            raise ValueError(
                "Derived facts require at least one supporting "
                "fact or evidence record."
            )

        normalized = _normalize_value(value)

        identifier = stable_identifier(
            "fact",
            subject,
            predicate,
            normalized,
            FactStatus.DERIVED.value,
        )

        justification_id = stable_identifier(
            "justification",
            rule_id,
            identifier,
            list(premises),
            list(supports),
        )

        with self._lock:
            missing_facts = [
                item for item in premises
                if item not in self._facts
            ]

            missing_evidence = [
                item for item in supports
                if item not in self._evidence
            ]

            if missing_facts or missing_evidence:
                raise ValueError(
                    "Derived fact references unknown supporting records."
                )

            # A conclusion cannot be its own direct premise.
            # Indirect cycles are handled by grounded support
            # recomputation below.
            if identifier in premises:
                raise ValueError(
                    "A derived fact cannot directly support itself."
                )

            justification = ReasoningJustification(
                identifier=justification_id,
                rule_id=rule_id,
                conclusion_id=identifier,
                premise_fact_ids=premises,
                evidence_ids=supports,
            )

            self._justifications[justification_id] = justification

            for premise_id in premises:
                self._justifications_by_premise.setdefault(
                    premise_id, set()
                ).add(justification_id)

            self._justifications_by_conclusion.setdefault(
                identifier, set()
            ).add(justification_id)

            existing = self._facts.get(identifier)

            if existing is None:
                updated = Fact(
                    identifier=identifier,
                    subject=subject,
                    predicate=predicate,
                    value=normalized,
                    status=FactStatus.DERIVED,
                    justification_ids=(justification_id,),
                    active=False,
                )
            else:
                updated = replace(
                    existing,
                    justification_ids=_unique_ids(
                        existing.justification_ids
                        + (justification_id,)
                    ),
                )

            self._facts[identifier] = updated
            self._index_fact(updated)

            self._refresh_support()
            return self._facts[identifier]

    def withdraw_observation(
        self,
        observation_id: str,
    ) -> None:
        """
        Withdraw an observation and propagate loss of support.

        The observation remains stored for provenance and
        historical reporting.
        """
        with self._lock:
            if observation_id not in self._observations:
                raise KeyError(observation_id)

            self._withdrawn_observations.add(observation_id)
            self._refresh_support()

    def withdraw_evidence(
        self,
        evidence_id: str,
    ) -> None:
        """
        Explicitly invalidate an evidence record.

        This can be used when a collector determines that a
        previously accepted observation is unreliable.
        """
        with self._lock:
            if evidence_id not in self._evidence:
                raise KeyError(evidence_id)

            self._withdrawn_evidence.add(evidence_id)
            self._refresh_support()

    def withdraw_justification(
        self,
        justification_id: str,
    ) -> None:
        """
        Withdraw one reasoning justification.

        Other independent justifications may continue to support
        the same conclusion.
        """
        with self._lock:
            if justification_id not in self._justifications:
                raise KeyError(justification_id)

            self._withdrawn_justifications.add(
                justification_id
            )

            self._refresh_support()

    def _index_fact(self, fact: Fact) -> None:
        """Add a fact to the subject-and-predicate lookup index."""
        self._fact_index.setdefault(
            (fact.subject, fact.predicate),
            set(),
        ).add(fact.identifier)

    def _refresh_support(self) -> None:
        """
        Recompute grounded support and propagate retractions.

        This algorithm starts with active observed evidence and
        repeatedly activates derived facts whose prerequisites
        are already grounded.

        Starting from observed facts prevents circular groups
        of derived conclusions from supporting themselves.

        The result is the least fixed point of the current
        justification graph.

        Full recomputation is used here for correctness and
        simplicity. The reasoning subsystem may later use the
        reverse indexes to schedule incremental updates.
        """
        active_evidence: set[str] = set()

        for identifier, evidence in self._evidence.items():
            if identifier in self._withdrawn_evidence:
                continue

            if evidence.validation in _UNSUPPORTED_STATES:
                continue

            usable_observations = [
                observation_id
                for observation_id in evidence.observation_ids
                if (
                    observation_id
                    not in self._withdrawn_observations
                    and self._observations[
                        observation_id
                    ].validation not in _UNSUPPORTED_STATES
                )
            ]

            if usable_observations:
                active_evidence.add(identifier)

        self._active_evidence_ids = active_evidence

        grounded_facts: set[str] = set()

        for identifier, fact in self._facts.items():
            if fact.status != FactStatus.OBSERVED:
                continue

            if any(
                evidence_id in active_evidence
                for evidence_id in fact.evidence_ids
            ):
                grounded_facts.add(identifier)

        # Every successful iteration adds at least one fact.
        # The number of iterations is therefore bounded by the
        # finite number of retained facts.
        changed = True

        while changed:
            changed = False

            for identifier, fact in self._facts.items():
                if (
                    fact.status != FactStatus.DERIVED
                    or identifier in grounded_facts
                ):
                    continue

                for justification_id in fact.justification_ids:
                    justification = self._justifications.get(
                        justification_id
                    )

                    if justification is None:
                        continue

                    if (
                        justification_id
                        in self._withdrawn_justifications
                    ):
                        continue

                    if not set(
                        justification.premise_fact_ids
                    ).issubset(grounded_facts):
                        continue

                    if not set(
                        justification.evidence_ids
                    ).issubset(active_evidence):
                        continue

                    grounded_facts.add(identifier)
                    changed = True
                    break

        for identifier, fact in tuple(self._facts.items()):
            if fact.status == FactStatus.HYPOTHESIS:
                # A hypothesis is retained as an unverified
                # possibility, not as an established fact.
                continue

            supported = identifier in grounded_facts

            if fact.active != supported:
                self._facts[identifier] = replace(
                    fact,
                    active=supported,
                    validation=(
                        fact.validation
                        if supported
                        else ValidationState.STALE
                    ),
                )

    def get_observation(
        self,
        identifier: str,
    ) -> Observation | None:
        """Retrieve an observation by its stable identifier."""
        with self._lock:
            return self._observations.get(identifier)

    def get_evidence(
        self,
        identifier: str,
    ) -> Evidence | None:
        """Retrieve normalized evidence by identifier."""
        with self._lock:
            return self._evidence.get(identifier)

    def get_fact(
        self,
        identifier: str,
    ) -> Fact | None:
        """Retrieve the current version of a fact."""
        with self._lock:
            return self._facts.get(identifier)

    def get_justification(
        self,
        identifier: str,
    ) -> ReasoningJustification | None:
        """Retrieve a reasoning justification."""
        with self._lock:
            return self._justifications.get(identifier)

    def find_facts(
        self,
        subject: str,
        predicate: str,
        active_only: bool = True,
        include_hypotheses: bool = False,
    ) -> tuple[Fact, ...]:
        """
        Find facts using the subject-and-predicate index.

        Subject and predicate accept positional or keyword arguments.
        Optional filters remain keyword arguments or positional
        arguments for backward compatibility.

        Results are ordered by stable identifier for
        reproducibility.
        """
        with self._lock:
            identifiers = self._fact_index.get(
                (subject, predicate),
                set(),
            )

            results = [
                self._facts[identifier]
                for identifier in sorted(identifiers)
                if (
                    (not active_only or self._facts[identifier].active)
                    and (
                        include_hypotheses
                        or self._facts[identifier].status
                        != FactStatus.HYPOTHESIS
                    )
                )
            ]

            return tuple(results)

    def dependent_justifications(
        self,
        fact_id: str,
    ) -> tuple[ReasoningJustification, ...]:
        """
        Retrieve justifications that depend on a particular fact.

        This reverse index supports incremental reasoning and
        dependency-aware retraction.
        """
        with self._lock:
            identifiers = self._justifications_by_premise.get(
                fact_id,
                set(),
            )

            return tuple(
                self._justifications[identifier]
                for identifier in sorted(identifiers)
            )

    def supporting_observations(
        self,
        evidence_id: str,
        *,
        active_only: bool = True,
    ) -> tuple[Observation, ...]:
        """
        Retrieve the original observations supporting evidence.

        Withdrawn observations remain available when
        active_only is False.
        """
        with self._lock:
            evidence = self._evidence[evidence_id]

            return tuple(
                self._observations[identifier]
                for identifier in evidence.observation_ids
                if (
                    not active_only
                    or identifier not in self._withdrawn_observations
                )
            )

    def is_evidence_active(
        self,
        evidence_id: str,
    ) -> bool:
        """Check whether evidence currently has usable support."""
        with self._lock:
            return evidence_id in self._active_evidence_ids

    def contradictions(self) -> tuple[Contradiction, ...]:
        """
        Detect conflicting active facts for the same property.

        Different values for the same subject and predicate
        are treated as potential contradictions.

        Some real-world properties are naturally multivalued,
        such as group memberships or network addresses. Later
        reasoning rules must distinguish these cases before
        assigning security significance to a conflict.

        This method reports conflicts without automatically
        invalidating either fact.
        """
        with self._lock:
            results: list[Contradiction] = []

            for (subject, predicate), identifiers in sorted(
                self._fact_index.items()
            ):
                active_facts = [
                    self._facts[identifier]
                    for identifier in sorted(identifiers)
                    if (
                        self._facts[identifier].active
                        and self._facts[identifier].status
                        != FactStatus.HYPOTHESIS
                    )
                ]

                values = {
                    _canonical_value(fact.value)
                    for fact in active_facts
                }

                if len(values) <= 1:
                    continue

                conflicting_ids = tuple(
                    fact.identifier for fact in active_facts
                )

                identifier = stable_identifier(
                    "contradiction",
                    subject,
                    predicate,
                    list(conflicting_ids),
                )

                results.append(
                    Contradiction(
                        identifier=identifier,
                        subject=subject,
                        predicate=predicate,
                        conflicting_fact_ids=conflicting_ids,
                        explanation=(
                            "Active facts contain different values "
                            "for the same subject and predicate."
                        ),
                    )
                )

            return tuple(results)

    def snapshot(self) -> dict[str, Any]:
        """
        Return a detached snapshot of the evidence store.

        The snapshot includes historical records and their
        current active or withdrawn state.

        It is structurally JSON-compatible, but it is not yet
        a publication-safe report.

        The reporting subsystem must apply redaction, escaping,
        output size limits, and its report schema before writing
        any files.
        """
        with self._lock:
            observations = [
                self._observations[identifier]
                for identifier in sorted(self._observations)
            ]

            evidence = [
                self._evidence[identifier]
                for identifier in sorted(self._evidence)
            ]

            facts = [
                self._facts[identifier]
                for identifier in sorted(self._facts)
            ]

            justifications = [
                self._justifications[identifier]
                for identifier in sorted(self._justifications)
            ]

            return to_json_compatible(
                {
                    "observations": observations,
                    "evidence": evidence,
                    "facts": facts,
                    "justifications": justifications,
                    "contradictions": self.contradictions(),
                    "active_evidence_ids": sorted(
                        self._active_evidence_ids
                    ),
                    "withdrawn_observation_ids": sorted(
                        self._withdrawn_observations
                    ),
                    "withdrawn_evidence_ids": sorted(
                        self._withdrawn_evidence
                    ),
                    "withdrawn_justification_ids": sorted(
                        self._withdrawn_justifications
                    ),
                }
            )
