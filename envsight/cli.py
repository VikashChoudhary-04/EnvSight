
"""
EnvSight — Command-Line Application.

Main entry point for the Recursive Environment Intelligence Engine.

Supported commands:

    envsight
    envsight --quiet
    envsight --profile extended --assess-privesc
    envsight --profile extended --assess-privesc --quiet
    envsight --profile extended --collect
    envsight --profile extended --collect --quiet

Standalone:
    Collect permitted local Linux evidence, derive facts,
    perform bounded discovery, and generate reports.

Extended assessment:
    Perform additional evidence-based security assessment.
    Privilege transitions are not attempted without a
    separately configured, explicitly authorized transition
    mechanism and independent child-context verification.

Extended collection:
    Collect permitted evidence in the current verified process
    context. This mode never assumes a previous command
    elevated the current process.

Every completed analysis generates exactly two report files:

    index.html
    report.json

Quiet mode suppresses application UI output but does not
disable analysis or reporting.

Security principles:

- No implicit authorization for privilege transitions.
- No arbitrary shell execution.
- No network dependency for core operation.
- No automatic interpretation of untrusted evidence as code.
- No unsupported privilege-escalation success claims.
- No replacement of previously generated reports.
- Bounded collection, reasoning, and discovery.
- Explicit reporting of incomplete processing.

The CLI coordinates existing components rather than
reimplementing their security and evidence policies.
"""

from __future__ import annotations

import argparse
import sys
import uuid

from dataclasses import fields
from typing import Any, Mapping, Sequence

from . import __version__
from .assessment import (
    AssessmentRegistry,
    PrivilegeAssessmentEngine,
    register_builtin_assessment_rules,
)
from .collectors import CollectionContext, CollectorRegistry
from .discovery import (
    DiscoveryEngine,
    DiscoveryRegistry,
    register_builtin_discovery_rules,
)
from .evidence import EvidenceStore
from .executor import SecureExecutor
from .linux_security import register_security_collectors
from .linux_system import register_system_collectors
from .models import (
    AnalysisDataset,
    Contradiction,
    Evidence,
    EvidenceSource,
    Fact,
    FactStatus,
    FindingState,
    Observation,
    OperationalProfile,
    ReasoningJustification,
    ValidationState,
    utc_timestamp,
)
from .policy import build_default_policy, PolicyEngine
from .privileges import capture_current_privilege_context
from .reasoning import (
    ReasoningEngine,
    RuleRegistry,
    register_builtin_rules,
)
from .reporting import ReportError, write_reports
from .terminal import (
    TerminalSummary,
    create_terminal,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the public command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="envsight",
        description=(
            "EnvSight — Recursive Environment Intelligence Engine. "
            "Assemble scattered pieces to reveal the bigger picture."
        ),
    )

    parser.add_argument(
        "--profile",
        choices=("standalone", "extended"),
        default="standalone",
        help=(
            "Execution profile. Extended requires an explicit "
            "operation."
        ),
    )

    operations = parser.add_mutually_exclusive_group()

    operations.add_argument(
        "--assess-privesc",
        action="store_true",
        help=(
            "Perform evidence-based Linux privilege assessment "
            "using the extended profile."
        ),
    )

    operations.add_argument(
        "--collect",
        action="store_true",
        help=(
            "Perform extended collection in the current "
            "verified execution context."
        ),
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help=(
            "Suppress EnvSight terminal UI while still "
            "generating reports."
        ),
    )

    parser.add_argument(
        "--output",
        default="reports",
        metavar="DIRECTORY",
        help=(
            "Parent directory for unique, non-overwriting "
            "report directories (default: reports)."
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"EnvSight {__version__}",
    )

    return parser


def _resolve_operation(
    parser: argparse.ArgumentParser,
    arguments: argparse.Namespace,
) -> tuple[OperationalProfile, str]:
    """
    Enforce EnvSight's supported profile/operation combinations.

    Bare extended mode is deliberately unsupported.
    """
    if arguments.profile == "standalone":
        if arguments.assess_privesc or arguments.collect:
            parser.error(
                "--assess-privesc and --collect require "
                "--profile extended."
            )

        return OperationalProfile.STANDALONE, "standalone"

    if arguments.assess_privesc:
        return OperationalProfile.EXTENDED, "assess-privesc"

    if arguments.collect:
        return OperationalProfile.EXTENDED, "collect"

    parser.error(
        "--profile extended requires either "
        "--assess-privesc or --collect."
    )

    raise AssertionError("Unreachable argument state.")


def _restore_record(
    model: type,
    record: Mapping[str, Any],
    *,
    enum_fields: Mapping[str, type] | None = None,
    tuple_fields: frozenset[str] = frozenset(),
) -> Any:
    """
    Reconstruct a typed model from a normalized store snapshot.

    Only fields declared on the destination dataclass are
    accepted. Unrecognized fields are ignored rather than
    becoming executable or dynamic object attributes.
    """
    enum_fields = enum_fields or {}
    names = {item.name for item in fields(model)}

    values = {
        key: value
        for key, value in record.items()
        if key in names
    }

    for name, enum_type in enum_fields.items():
        if name in values:
            values[name] = enum_type(values[name])

    for name in tuple_fields:
        if name in values:
            values[name] = tuple(values[name])

    return model(**values)


def _restore_evidence_source(
    value: Mapping[str, Any],
) -> EvidenceSource:
    """Reconstruct provenance for a collected observation."""
    return _restore_record(EvidenceSource, value)


def _restore_observation(
    record: Mapping[str, Any],
) -> Observation:
    """Reconstruct an observation and its evidence source."""
    values = dict(record)
    values["source"] = _restore_evidence_source(
        values["source"]
    )

    return _restore_record(
        Observation,
        values,
        enum_fields={
            "validation": ValidationState,
        },
    )


def _restore_evidence(
    record: Mapping[str, Any],
) -> Evidence:
    """Reconstruct normalized evidence."""
    return _restore_record(
        Evidence,
        record,
        enum_fields={
            "validation": ValidationState,
        },
        tuple_fields=frozenset({"observation_ids"}),
    )


def _restore_fact(
    record: Mapping[str, Any],
) -> Fact:
    """Reconstruct an observed or derived fact."""
    return _restore_record(
        Fact,
        record,
        enum_fields={
            "status": FactStatus,
            "validation": ValidationState,
        },
        tuple_fields=frozenset(
            {
                "evidence_ids",
                "justification_ids",
            }
        ),
    )


def _restore_justification(
    record: Mapping[str, Any],
) -> ReasoningJustification:
    """Reconstruct the provenance of a reasoning conclusion."""
    return _restore_record(
        ReasoningJustification,
        record,
        tuple_fields=frozenset(
            {
                "premise_fact_ids",
                "evidence_ids",
            }
        ),
    )


def _restore_contradiction(
    record: Mapping[str, Any],
) -> Contradiction:
    """Reconstruct a recorded evidence contradiction."""
    return _restore_record(
        Contradiction,
        record,
        tuple_fields=frozenset(
            {
                "conflicting_fact_ids",
            }
        ),
    )


def _snapshot_records(
    snapshot: Mapping[str, Any],
    key: str,
    restore: Any,
    limitations: list[str],
) -> list[Any]:
    """
    Restore a collection of typed records.

    Malformed records are excluded and reported as limitations.
    They are never silently converted into trusted facts.
    """
    records = snapshot.get(key, [])

    if not isinstance(records, (list, tuple)):
        limitations.append(
            f"The evidence snapshot contains an invalid {key} collection."
        )
        return []

    restored: list[Any] = []

    for record in records:
        if not isinstance(record, Mapping):
            limitations.append(
                f"A malformed {key} record was excluded."
            )
            continue

        try:
            restored.append(restore(record))
        except (KeyError, TypeError, ValueError, AttributeError):
            limitations.append(
                f"A malformed {key} record could not be restored."
            )

    return restored


def _build_dataset(
    *,
    run_id: str,
    profile: OperationalProfile,
    operation: str,
    started_at: str,
    evidence_store: EvidenceStore,
    collection_context: CollectionContext,
    privilege_context: Any,
    discovery_engine: DiscoveryEngine,
    assessment_engine: PrivilegeAssessmentEngine,
    limitations: list[str],
) -> AnalysisDataset:
    """
    Assemble the current analysis into the shared dataset model.

    The evidence store remains authoritative for observation,
    evidence, fact, and justification records.
    """
    snapshot = evidence_store.snapshot()

    dataset = AnalysisDataset(
        schema_version="1.0",
        run_id=run_id,
        profile=profile,
        operation=operation,
        started_at=started_at,
        finished_at=utc_timestamp(),
    )

    dataset.observations = _snapshot_records(
        snapshot,
        "observations",
        _restore_observation,
        limitations,
    )

    dataset.evidence = _snapshot_records(
        snapshot,
        "evidence",
        _restore_evidence,
        limitations,
    )

    dataset.facts = _snapshot_records(
        snapshot,
        "facts",
        _restore_fact,
        limitations,
    )

    dataset.justifications = _snapshot_records(
        snapshot,
        "justifications",
        _restore_justification,
        limitations,
    )

    dataset.contradictions = _snapshot_records(
        snapshot,
        "contradictions",
        _restore_contradiction,
        limitations,
    )

    dataset.privilege_contexts.append(privilege_context)

    dataset.actions.extend(discovery_engine.actions())
    dataset.executions.extend(discovery_engine.executions())
    dataset.findings.extend(assessment_engine.findings())

    dataset.coverage.extend(
        collection_context.coverage_snapshot()
    )

    dataset.limitations.extend(
        collection_context.limitations_snapshot()
    )

    dataset.metadata.update(
        {
            "engine": "EnvSight",
            "version": __version__,
            "offline_core": True,
            "privilege_context_verified": privilege_context.verified,
            "privilege_context_euid": privilege_context.euid,
            "privileged_transition_demonstrated": False,
            "privileged_child_session_available": False,
            "analysis_limitations": sorted(set(limitations)),
        }
    )

    return dataset


def _run_analysis(
    *,
    profile: OperationalProfile,
    operation: str,
    output_directory: str,
    quiet: bool,
) -> int:
    """
    Execute one bounded analysis and generate its two reports.

    Collection, reasoning, discovery, and assessment are
    coordinated sequentially.

    Failure of an individual collector should not prevent
    other permitted collectors from contributing evidence.

    A fatal reporting failure results in a nonzero exit code.
    """
    terminal = create_terminal(quiet=quiet)

    run_id = uuid.uuid4().hex
    started_at = utc_timestamp()

    terminal.banner(
        profile=profile.value,
        operation=operation,
    )

    terminal.stage(
        "INITIALIZE",
        "Preparing bounded evidence collection",
    )

    privilege_context = capture_current_privilege_context()

    policy = build_default_policy(
        profile=profile,
        operation=operation,
    )

    policy_engine = PolicyEngine(policy)
    executor = SecureExecutor(policy_engine)
    evidence_store = EvidenceStore()

    context = CollectionContext(
        policy=policy,
        evidence_store=evidence_store,
        privilege_context=privilege_context,
    )

    limitations: list[str] = []

    terminal.stage(
        "COLLECT",
        "Inspecting approved Linux evidence sources",
    )

    collectors = CollectorRegistry()
    register_system_collectors(collectors)
    register_security_collectors(collectors)

    # CollectorRegistry is responsible for recording
    # per-collector coverage and failures.
    try:
        collectors.run_all(context)
    except Exception:
        limitations.append(
            "The collector registry encountered an unexpected "
            "error; collection may be incomplete."
        )
        terminal.warning(
            "Collection was interrupted; continuing with "
            "available evidence."
        )

    terminal.stage(
        "REASON",
        "Deriving evidence-grounded conclusions",
    )

    reasoning_rules = RuleRegistry()
    register_builtin_rules(reasoning_rules)

    reasoning_engine = ReasoningEngine(
        evidence_store=evidence_store,
        registry=reasoning_rules,
        limits=policy.limits,
    )

    reasoning_result = reasoning_engine.run()

    limitations.extend(reasoning_result.limitations)

    if reasoning_result.resource_limit_reached:
        limitations.append(
            "Recursive reasoning was limited by configured "
            "resource boundaries."
        )

    terminal.stage(
        "DISCOVER",
        "Evaluating fact-driven inspection opportunities",
    )

    discovery_rules = DiscoveryRegistry()
    register_builtin_discovery_rules(discovery_rules)

    discovery_engine = DiscoveryEngine(
        evidence_store=evidence_store,
        reasoning_engine=reasoning_engine,
        registry=discovery_rules,
        policy_engine=policy_engine,
        executor=executor,
        privilege_context=privilege_context,
        limits=policy.limits,
    )

    discovery_result = discovery_engine.run()

    limitations.extend(discovery_result.limitations)

    if discovery_result.resource_limit_reached:
        limitations.append(
            "Adaptive discovery reached a configured resource limit."
        )

    # The initial discovery rules can execute read-only
    # corroboration commands. No execution consumer has
    # yet been installed to normalize their output.
    #
    # Therefore, these executions are recorded as inspection
    # results, not as additional observations or verified facts.
    if discovery_result.actions_executed:
        limitations.append(
            "Discovery command results were recorded, but "
            "their output was not normalized into new evidence."
        )

    terminal.stage(
        "ASSESS",
        "Evaluating Linux security evidence",
    )

    assessment_rules = AssessmentRegistry()
    register_builtin_assessment_rules(assessment_rules)

    assessment_engine = PrivilegeAssessmentEngine(
        evidence_store=evidence_store,
        registry=assessment_rules,
        limits=policy.limits,
    )

    assessment_result = assessment_engine.assess()
    limitations.extend(assessment_result.limitations)

    if assessment_result.resource_limit_reached:
        limitations.append(
            "Security assessment reached a configured resource limit."
        )

    if operation == "assess-privesc":
        limitations.append(
            "This assessment does not execute automatic privilege "
            "transitions. No privileged child session or independent "
            "transition verifier is currently configured."
        )

    if operation == "collect" and privilege_context.euid != 0:
        limitations.append(
            "Extended collection ran under the current "
            "non-root process identity. No elevation was assumed."
        )

    terminal.stage(
        "REPORT",
        "Generating self-contained HTML and JSON reports",
    )

    dataset = _build_dataset(
        run_id=run_id,
        profile=profile,
        operation=operation,
        started_at=started_at,
        evidence_store=evidence_store,
        collection_context=context,
        privilege_context=privilege_context,
        discovery_engine=discovery_engine,
        assessment_engine=assessment_engine,
        limitations=limitations,
    )

    try:
        paths = write_reports(
            dataset,
            output_root=output_directory,
        )
    except (ReportError, OSError, ValueError, TypeError):
        terminal.error(
            "Report generation failed. No successful "
            "analysis output can be confirmed."
        )
        return 1

    active_facts = [
        fact
        for fact in dataset.facts
        if fact.active
    ]

    derived_facts = sum(
        1
        for fact in active_facts
        if fact.status == FactStatus.DERIVED
    )

    terminal.summary(
        TerminalSummary(
            profile=profile.value,
            operation=operation,
            observations=len(dataset.observations),
            facts=len(active_facts),
            derived_facts=derived_facts,
            findings=len(dataset.findings),
            limitations=(
                len(dataset.limitations)
                + len(set(limitations))
            ),
            html_report=paths.html_path,
            json_report=paths.json_path,
            completed=not (
                reasoning_result.resource_limit_reached
                or discovery_result.resource_limit_reached
                or assessment_result.resource_limit_reached
            ),
        )
    )

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run EnvSight's command-line application.

    Returns:
        0: Analysis completed and reports were generated.
        1: Analysis or report generation failed.
        2: Invalid command-line arguments (argparse).

    Quiet mode suppresses EnvSight's presentation output.
    Argument-parser errors and interpreter-level failures
    are not presentation messages.
    """
    parser = build_parser()
    arguments = parser.parse_args(argv)

    profile, operation = _resolve_operation(
        parser,
        arguments,
    )

    try:
        return _run_analysis(
            profile=profile,
            operation=operation,
            output_directory=arguments.output,
            quiet=arguments.quiet,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        # Avoid exposing raw exception strings that could
        # contain sensitive environmental information.
        terminal = create_terminal(
            quiet=arguments.quiet
        )

        terminal.error(
            "EnvSight encountered an unexpected error. "
            "The analysis could not be completed."
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
