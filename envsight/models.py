
"""
EnvSight — Structured Data Models.

This module defines the shared data structures used by EnvSight's
collection, evidence, reasoning, discovery, execution, privilege
assessment, and reporting subsystems.

Its responsibilities are:

- Represent observations collected from Linux environments.
- Distinguish observed facts, derived facts, and hypotheses.
- Represent relationships and reasoning justifications.
- Preserve evidence provenance and validation outcomes.
- Describe approved inspection actions and their results.
- Record actual privilege contexts and security findings.
- Represent collection coverage and operational limitations.
- Generate deterministic identifiers for equivalent records.
- Provide JSON-compatible representations of structured data.

The models deliberately contain no Linux enumeration commands,
privilege-escalation implementations, or report-writing logic.

Other modules import these types to exchange structured information
without depending on each other's internal implementations.

Security considerations:

- Records must not contain raw passwords, private keys, or tokens.
- Stable identifiers are not a substitute for data sanitization.
- Privilege claims require independent runtime verification.
- Derived conclusions must retain their supporting evidence.
- Unknown information must never be represented as verified.
"""

from __future__ import annotations

import hashlib
import json

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, TypeAlias


# JSON-compatible values are used throughout the evidence system.
#
# Keeping record payloads restricted to ordinary JSON types makes
# serialization predictable and avoids storing arbitrary Python
# objects inside reports or evidence records.
JSONValue: TypeAlias = (
    "None | bool | int | float | str | "
    "list[JSONValue] | dict[str, JSONValue]"
)


def utc_timestamp() -> str:
    """
    Return the current timestamp in UTC.

    Returns:
        An ISO 8601 timestamp with an explicit UTC offset.

    The timestamp records when an observation or action occurred.
    It does not prove that the underlying information is still valid.
    """
    return datetime.now(timezone.utc).isoformat()


def _validate_json_value(value: Any) -> None:
    """
    Reject values that cannot safely enter the JSON data model.

    Parameters:
        value: The value to validate.

    Raises:
        ValueError: If a number is not finite.
        TypeError: If a value or dictionary key is unsupported.

    This validation prevents arbitrary objects and non-standard
    floating-point values from entering structured records.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return

    if isinstance(value, float):
        import math

        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite.")
        return

    if isinstance(value, list):
        for item in value:
            _validate_json_value(item)
        return

    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON dictionary keys must be strings.")
            _validate_json_value(item)
        return

    raise TypeError(
        f"Unsupported JSON value type: {type(value).__name__}"
    )


def stable_identifier(
    record_type: str,
    *components: Any,
) -> str:
    """
    Create a deterministic identifier for a logical record.

    Parameters:
        record_type: The type of record being identified.
        components: Values defining the record's logical identity.

    Returns:
        A type-prefixed SHA-256 identifier.

    Raises:
        ValueError: If the record type is empty or invalid,
            or if a numeric component is not finite.
        TypeError: If identity components cannot be serialized.

    Identical canonical inputs produce identical identifiers.

    Tuples are normalized into JSON-compatible lists before
    hashing. This allows immutable action arguments and other
    structured identity components to be used safely.

    Unsupported Python objects remain rejected.

    Observation timestamps should not be included when
    identifying a persistent logical fact, because the same
    fact may be observed more than once.

    SHA-256 identifiers support deduplication; they do not
    provide secrecy or authentication.
    """
    if (
        not isinstance(record_type, str)
        or not record_type
        or not record_type.isascii()
        or not all(
            character.isalnum() or character in "_-"
            for character in record_type
        )
    ):
        raise ValueError("Invalid record type for identifier.")

    normalized_components = [
        to_json_compatible(component)
        for component in components
    ]

    canonical = json.dumps(
        [record_type, *normalized_components],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    digest = hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()

    return f"{record_type}:{digest}"


class FactStatus(str, Enum):
    """Identify whether a fact was observed or inferred."""

    OBSERVED = "observed"
    DERIVED = "derived"
    HYPOTHESIS = "hypothesis"


class ValidationState(str, Enum):
    """
    Describe the evidentiary state of a record or conclusion.

    A verified prerequisite does not prove that a privilege
    transition or security exploit succeeded.
    """

    UNVERIFIED = "unverified"
    VERIFIED = "verified"
    INCONCLUSIVE = "inconclusive"
    BLOCKED = "blocked"
    NOT_APPLICABLE = "not_applicable"
    CONTRADICTED = "contradicted"
    STALE = "stale"


class FindingState(str, Enum):
    """Describe the actual state of a security finding."""

    CANDIDATE = "candidate_opportunity"
    PREREQUISITES_VERIFIED = "prerequisites_verified"
    INCONCLUSIVE = "inconclusive"
    BLOCKED = "blocked"
    NOT_APPLICABLE = "not_applicable"
    AUTHORIZED_CAPABILITY = "authorized_privileged_capability"
    PRIVILEGED_CONTEXT_VERIFIED = "privileged_context_verified"
    TRANSITION_DEMONSTRATED = "separately_demonstrated_transition"


class ActionStatus(str, Enum):
    """Describe the execution lifecycle of an inspection action."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    PARTIAL = "partial"
    SKIPPED = "skipped"
    BLOCKED = "blocked"
    FAILED = "failed"
    TIMEOUT = "timeout"


class FailureCategory(str, Enum):
    """Classify execution failures without assuming their cause."""

    NONE = "none"
    PERMISSION_DENIED = "permission_denied"
    POLICY_RESTRICTED = "policy_restricted"
    EXECUTABLE_MISSING = "executable_missing"
    TIMEOUT = "timeout"
    TERMINATED = "terminated"
    INVALID_OUTPUT = "invalid_output"
    EMPTY_OUTPUT = "empty_output"
    RESOURCE_LIMIT = "resource_limit"
    SECURITY_CONTROL = "security_control"
    FILESYSTEM_RESTRICTED = "filesystem_restricted"
    UNKNOWN = "unknown"


class OperationalProfile(str, Enum):
    """Identify the selected EnvSight operational profile."""

    STANDALONE = "standalone"
    EXTENDED = "extended"


class ExtendedOperation(str, Enum):
    """Identify the explicitly selected Extended operation."""

    ASSESS_PRIVESC = "assess-privesc"
    COLLECT = "collect"


@dataclass(frozen=True, slots=True)
class EvidenceSource:
    """
    Describe where a collected observation originated.

    Attributes:
        source_type: File, command, procfs, sysfs, or other source.
        locator: Path or logical source identifier.
        collector: Name of the collector responsible.
        action_id: Optional originating inspection action.
        privilege_context_id: Verified or observed execution context.
        collected_at: UTC collection timestamp.
    """

    source_type: str
    locator: str
    collector: str
    action_id: str | None = None
    privilege_context_id: str | None = None
    collected_at: str = field(default_factory=utc_timestamp)


@dataclass(frozen=True, slots=True)
class Observation:
    """
    Represent an individual raw collection observation.

    The value should already exclude secrets and unnecessary
    sensitive content before being retained in this record.
    """

    identifier: str
    category: str
    subject: str
    attribute: str
    value: JSONValue
    source: EvidenceSource
    validation: ValidationState = ValidationState.UNVERIFIED


@dataclass(frozen=True, slots=True)
class Evidence:
    """
    Represent a normalized observation accepted for analysis.

    The observation identifiers preserve the connection to the
    underlying collected information.
    """

    identifier: str
    subject: str
    predicate: str
    value: JSONValue
    observation_ids: tuple[str, ...]
    recorded_at: str = field(default_factory=utc_timestamp)
    validation: ValidationState = ValidationState.UNVERIFIED


@dataclass(frozen=True, slots=True)
class Fact:
    """
    Represent an observed, derived, or hypothetical statement.

    A derived fact references its reasoning justifications.
    The evidence subsystem is responsible for checking whether
    those justifications remain valid over time.
    """

    identifier: str
    subject: str
    predicate: str
    value: JSONValue
    status: FactStatus
    evidence_ids: tuple[str, ...] = ()
    justification_ids: tuple[str, ...] = ()
    validation: ValidationState = ValidationState.UNVERIFIED
    active: bool = True
    recorded_at: str = field(default_factory=utc_timestamp)


@dataclass(frozen=True, slots=True)
class Relationship:
    """
    Represent a directed relationship between two entities.

    For example, a process may execute a particular binary,
    or a service may depend on a configuration file.
    """

    identifier: str
    subject: str
    predicate: str
    object: str
    evidence_ids: tuple[str, ...] = ()
    fact_ids: tuple[str, ...] = ()
    validation: ValidationState = ValidationState.UNVERIFIED


@dataclass(frozen=True, slots=True)
class ReasoningJustification:
    """
    Record one independent explanation for a derived fact.

    Multiple justifications may support the same conclusion.
    The reasoning engine must withdraw a conclusion only when
    no valid independent justification remains.
    """

    identifier: str
    rule_id: str
    conclusion_id: str
    premise_fact_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...] = ()
    active: bool = True


@dataclass(frozen=True, slots=True)
class PrivilegeContext:
    """
    Describe the actual identity of an execution context.

    Attributes:
        uid: Real user identifier.
        euid: Effective user identifier.
        gid: Real group identifier.
        egid: Effective group identifier.
        groups: Supplementary group identifiers.
        verification_method: Method used to inspect identity.
        verified: Whether the context was independently verified.
        parent_context_id: Context from which this one originated.

    An effective UID of zero must be observed in the relevant
    execution context, not inferred from a candidate finding.
    """

    identifier: str
    uid: int
    euid: int
    gid: int
    egid: int
    groups: tuple[int, ...] = ()
    verification_method: str = ""
    verified: bool = False
    parent_context_id: str | None = None
    observed_at: str = field(default_factory=utc_timestamp)


@dataclass(frozen=True, slots=True)
class InspectionAction:
    """
    Describe a predefined inspection action before execution.

    Arguments are stored separately rather than as a shell string.
    The policy and execution subsystems must validate the action
    before launching any process.

    An action identifier identifies the approved operation and
    its validated arguments, not an arbitrary command supplied
    by untrusted evidence.
    """

    identifier: str
    name: str
    executable: str
    arguments: tuple[str, ...] = ()
    purpose: str = ""
    prerequisite_fact_ids: tuple[str, ...] = ()
    dependency_action_ids: tuple[str, ...] = ()
    required_privilege_context_id: str | None = None
    timeout_seconds: float = 10.0
    max_output_bytes: int = 65536
    approved: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    """
    Preserve the outcome of an attempted inspection action.

    Standard output and standard error must be sanitized and
    bounded before being stored by the execution subsystem.

    Empty output alone does not prove that a command was blocked.
    """

    identifier: str
    action_id: str
    status: ActionStatus
    privilege_context_id: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    failure_category: FailureCategory = FailureCategory.NONE
    reason: str = ""
    output_truncated: bool = False


@dataclass(frozen=True, slots=True)
class SecurityFinding:
    """
    Represent an evidence-backed Linux security assessment.

    A candidate finding must not be described as an exploited
    vulnerability or successful privilege transition.

    Actual privilege changes require separate execution evidence
    and verification of the resulting privilege context.
    """

    identifier: str
    category: str
    title: str
    description: str
    affected_component: str
    state: FindingState = FindingState.CANDIDATE
    evidence_ids: tuple[str, ...] = ()
    fact_ids: tuple[str, ...] = ()
    relevant_paths: tuple[str, ...] = ()
    prerequisites: tuple[str, ...] = ()
    action_ids: tuple[str, ...] = ()
    impact: str = ""
    limitations: str = ""
    remediation: str = ""
    validation: ValidationState = ValidationState.UNVERIFIED


@dataclass(frozen=True, slots=True)
class CoverageRecord:
    """
    Describe the coverage achieved for one collection category.

    A category with inaccessible evidence must not automatically
    be classified as fully inspected or free of security issues.
    """

    category: str
    attempted: int = 0
    successful: int = 0
    skipped: int = 0
    blocked: int = 0
    failed: int = 0
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CoverageLimitation:
    """
    Represent an explicit gap in environmental visibility.

    This record distinguishes unknown information from a verified
    negative finding.
    """

    identifier: str
    category: str
    description: str
    reason: str
    action_id: str | None = None
    privilege_context_id: str | None = None


@dataclass(frozen=True, slots=True)
class Contradiction:
    """
    Describe conflicting evidence or facts.

    Contradictions remain visible for investigation rather than
    being silently resolved by choosing an arbitrary observation.
    """

    identifier: str
    subject: str
    predicate: str
    conflicting_fact_ids: tuple[str, ...]
    explanation: str = ""
    resolved: bool = False


@dataclass(slots=True)
class AnalysisDataset:
    """
    Hold the structured records produced by one EnvSight run.

    The evidence and reasoning subsystems populate these records.
    The reporting subsystem must create a sanitized snapshot
    before writing HTML and JSON.

    The lists intentionally preserve record types. They are not
    intended to replace the indexed stores required for efficient
    incremental reasoning.
    """

    schema_version: str
    run_id: str
    profile: OperationalProfile
    operation: str
    started_at: str = field(default_factory=utc_timestamp)
    finished_at: str | None = None

    observations: list[Observation] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    justifications: list[ReasoningJustification] = field(
        default_factory=list
    )
    privilege_contexts: list[PrivilegeContext] = field(
        default_factory=list
    )
    actions: list[InspectionAction] = field(default_factory=list)
    executions: list[ExecutionRecord] = field(default_factory=list)
    findings: list[SecurityFinding] = field(default_factory=list)
    coverage: list[CoverageRecord] = field(default_factory=list)
    limitations: list[CoverageLimitation] = field(
        default_factory=list
    )
    contradictions: list[Contradiction] = field(
        default_factory=list
    )

    metadata: dict[str, JSONValue] = field(default_factory=dict)


def to_json_compatible(value: Any) -> JSONValue:
    """
    Convert supported EnvSight records into ordinary JSON values.

    Parameters:
        value: A supported record, enumeration, or JSON-compatible
            collection.

    Returns:
        A JSON-compatible representation of the input.

    Raises:
        TypeError: If an unsupported value is encountered.
        ValueError: If a non-finite number is encountered.

    This function performs structural conversion only.

    It does not sanitize secrets. The reporting subsystem must
    apply its explicit redaction policy before serialization.
    """
    if isinstance(value, Enum):
        return to_json_compatible(value.value)

    if is_dataclass(value) and not isinstance(value, type):
        return to_json_compatible(asdict(value))

    if isinstance(value, tuple):
        return [to_json_compatible(item) for item in value]

    if isinstance(value, list):
        return [to_json_compatible(item) for item in value]

    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON dictionary keys must be strings.")

        return {
            key: to_json_compatible(item)
            for key, item in value.items()
        }

    _validate_json_value(value)
    return value
