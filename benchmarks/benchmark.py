"""Reproducible, offline, synthetic EnvSight performance benchmark.

Stages: evidence ingestion, recursive reasoning, security assessment, and
self-contained HTML/JSON reporting. No host inspection or privilege transitions.
Python-tracked peak allocations are measured with tracemalloc, not process RSS.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, TypeVar

from envsight.assessment import (
    AssessmentCandidate, AssessmentRegistry, AssessmentRule,
    PrivilegeAssessmentEngine,
)
from envsight.evidence import EvidenceStore
from envsight.models import (
    AnalysisDataset, EvidenceSource, Fact, OperationalProfile, ValidationState,
)
from envsight.reasoning import (
    FactCondition, InferenceRule, ReasoningEngine, RuleConclusion, RuleRegistry,
)
from envsight.reporting import ReportWriter

T = TypeVar("T")
BENCHMARK_VERSION = "1.0"
DEFAULT_RECORDS = 1000
DEFAULT_ROUNDS = 3
MAX_RECORDS = 50000
MAX_ROUNDS = 20


@dataclass
class StageMeasurement:
    name: str
    duration_seconds: float
    peak_python_bytes: int
    operations: int
    operations_per_second: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoundResult:
    round_number: int
    records_requested: int
    stages: list[StageMeasurement]
    observations: int
    evidence: int
    facts: int
    justifications: int
    findings: int
    html_bytes: int
    json_bytes: int


@dataclass
class BenchmarkResult:
    benchmark_version: str
    python_version: str
    platform: str
    records_per_round: int
    rounds: int
    results: list[RoundResult]
    summary: dict[str, dict[str, float]]


def measure(
    name: str, operation: Callable[[], T], *, operations: int,
    metadata: dict[str, Any] | None = None,
) -> tuple[T, StageMeasurement]:
    """Measure a stage with independent wall-time and allocation tracking."""
    if operations < 0:
        raise ValueError("Operation count cannot be negative.")
    tracemalloc.start()
    start = time.perf_counter()
    try:
        result = operation()
        duration = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, StageMeasurement(
        name=name,
        duration_seconds=duration,
        peak_python_bytes=peak,
        operations=operations,
        operations_per_second=operations / duration if duration > 0 else 0.0,
        metadata=metadata or {},
    )


def ingest_synthetic_evidence(store: EvidenceStore, record_count: int) -> list[Fact]:
    """Create distinct, verified synthetic observations and observed facts."""
    facts: list[Fact] = []
    for index in range(record_count):
        subject = f"synthetic-process-{index:06d}"
        source = EvidenceSource(
            source_type="benchmark_fixture",
            locator=f"fixture://process/{index:06d}",
            collector="envsight_benchmark",
            collected_at="2026-01-01T00:00:00+00:00",
        )
        observation = store.add_observation(
            category="benchmark", subject=subject,
            attribute="synthetic_restriction", value=True,
            source=source, validation=ValidationState.VERIFIED,
        )
        evidence = store.normalize_observation(observation.identifier)
        facts.append(store.add_observed_fact(evidence.identifier))
    if len(facts) != record_count:
        raise RuntimeError("Evidence ingestion produced an unexpected fact count.")
    return facts


def build_reasoning_registry() -> RuleRegistry:
    """Create two linked rules to exercise recursive inference."""
    registry = RuleRegistry()

    def first_evaluator(bindings):
        premise = bindings["premise"]
        if premise.value is not True:
            return ()
        return (RuleConclusion(
            subject=premise.subject,
            predicate="synthetic_review_required", value=True,
        ),)

    def second_evaluator(bindings):
        premise = bindings["premise"]
        if premise.value is not True:
            return ()
        return (RuleConclusion(
            subject=premise.subject,
            predicate="synthetic_assessment_ready", value=True,
        ),)

    registry.register(InferenceRule(
        identifier="benchmark.restriction_review",
        description="A synthetic restriction requires review.",
        conditions=(FactCondition(
            variable="premise", predicate="synthetic_restriction",
        ),), evaluator=first_evaluator,
    ))
    registry.register(InferenceRule(
        identifier="benchmark.assessment_ready",
        description="A reviewed synthetic restriction becomes assessment-ready.",
        conditions=(FactCondition(
            variable="premise", predicate="synthetic_review_required",
        ),), evaluator=second_evaluator,
    ))
    return registry


def run_reasoning(store: EvidenceStore, record_count: int) -> None:
    """Verify that both inference levels generated all expected facts."""
    ReasoningEngine(
        evidence_store=store, registry=build_reasoning_registry(),
    ).run()
    facts = store.snapshot()["facts"]  # Serialized dictionaries, not Fact objects.
    for predicate, level in (
        ("synthetic_review_required", "First"),
        ("synthetic_assessment_ready", "Second"),
    ):
        count = sum(
            1 for fact in facts
            if fact.get("active") is True and fact.get("predicate") == predicate
        )
        if count != record_count:
            raise RuntimeError(
                f"{level}-level reasoning produced {count} facts; "
                f"expected {record_count}."
            )


def build_assessment_registry() -> AssessmentRegistry:
    """Create a bounded rule producing synthetic review candidates only."""
    registry = AssessmentRegistry()

    def evaluator(facts_by_predicate):
        # Assessment evaluators receive predicate -> tuple[Fact, ...].
        # Unlike reasoning evaluators, they do NOT receive a single bound Fact.
        for premise in facts_by_predicate.get("synthetic_assessment_ready", ()):
            if premise.value is not True:
                continue
            yield AssessmentCandidate(
                category="benchmark_configuration",
                title="Synthetic security review",
                description=(
                    "Synthetic evidence indicates a condition that requires "
                    "configuration review."
                ),
                affected_component=premise.subject,
                supporting_fact_ids=(premise.identifier,),
                relevant_paths=(),
                prerequisites=("Verify the affected configuration.",),
                impact="Potential configuration exposure; not demonstrated.",
                limitations="Synthetic benchmark evidence only.",
                remediation="Review configuration and enforce least privilege.",
            )

    registry.register(AssessmentRule(
        identifier="benchmark.security_review",
        description="Create synthetic evidence-grounded review findings.",
        required_predicates=("synthetic_assessment_ready",),
        evaluator=evaluator,
    ))
    return registry


def run_assessment(store: EvidenceStore, record_count: int):
    """Run assessment and require one distinct finding per synthetic subject."""
    engine = PrivilegeAssessmentEngine(
        evidence_store=store,
        registry=build_assessment_registry(),
        max_candidates_per_rule=max(256, record_count),
        max_findings=max(2048, record_count),
    )
    stats = engine.assess()
    findings = engine.findings()
    if len(findings) != record_count:
        raise RuntimeError(
            f"Assessment produced {len(findings)} findings; "
            f"expected {record_count}. "
            f"Rule limitations: {stats.limitations}"
        )
    return findings


def assemble_dataset(
    store: EvidenceStore, findings: Any, *, round_number: int,
) -> AnalysisDataset:
    """Assemble a self-contained report from the evidence snapshot."""
    snapshot = store.snapshot()
    dataset = AnalysisDataset(
        schema_version="1.0", run_id=f"benchmark-round-{round_number}",
        profile=OperationalProfile.STANDALONE, operation="standalone",
        metadata={
            "benchmark": True,
            "benchmark_version": BENCHMARK_VERSION,
            "synthetic_data": True,
        },
    )
    dataset.observations.extend(snapshot["observations"])
    dataset.evidence.extend(snapshot["evidence"])
    dataset.facts.extend(snapshot["facts"])
    dataset.justifications.extend(snapshot["justifications"])
    dataset.contradictions.extend(snapshot["contradictions"])
    dataset.findings.extend(findings)
    return dataset


def generate_reports(dataset: AnalysisDataset, output_root: Path) -> tuple[int, int]:
    """Write both reports and verify that JSON parses successfully."""
    paths = ReportWriter(
        output_root=output_root, max_json_bytes=256 * 1024 * 1024,
    ).write(dataset)
    if not paths.html_path.is_file():
        raise RuntimeError("HTML report was not generated.")
    if not paths.json_path.is_file():
        raise RuntimeError("JSON report was not generated.")
    with paths.json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise RuntimeError("JSON report does not contain an object.")
    html_bytes = paths.html_path.stat().st_size
    json_bytes = paths.json_path.stat().st_size
    if html_bytes <= 0 or json_bytes <= 0:
        raise RuntimeError("Generated report unexpectedly contains no data.")
    return html_bytes, json_bytes


def benchmark_round(
    *, record_count: int, round_number: int, output_root: Path,
) -> RoundResult:
    """Execute one full benchmark round with independently measured stages."""
    store = EvidenceStore()
    stages: list[StageMeasurement] = []
    _, ingestion = measure(
        "evidence_ingestion",
        lambda: ingest_synthetic_evidence(store, record_count),
        operations=record_count,
    )
    stages.append(ingestion)
    _, reasoning = measure(
        "recursive_reasoning", lambda: run_reasoning(store, record_count),
        operations=record_count * 2,
    )
    stages.append(reasoning)
    findings, assessment = measure(
        "security_assessment", lambda: run_assessment(store, record_count),
        operations=record_count,
    )
    stages.append(assessment)
    dataset = assemble_dataset(store, findings, round_number=round_number)
    report_sizes, reporting = measure(
        "report_generation", lambda: generate_reports(dataset, output_root),
        operations=1,
    )
    stages.append(reporting)
    html_bytes, json_bytes = report_sizes
    return RoundResult(
        round_number=round_number, records_requested=record_count,
        stages=stages, observations=len(dataset.observations),
        evidence=len(dataset.evidence), facts=len(dataset.facts),
        justifications=len(dataset.justifications), findings=len(dataset.findings),
        html_bytes=html_bytes, json_bytes=json_bytes,
    )


def summarize(results: list[RoundResult]) -> dict[str, dict[str, float]]:
    """Aggregate median throughput/time and maximum tracked peak memory."""
    summary: dict[str, dict[str, float]] = {}
    if not results:
        return summary
    for name in (stage.name for stage in results[0].stages):
        stages = [
            stage for result in results for stage in result.stages
            if stage.name == name
        ]
        durations = [stage.duration_seconds for stage in stages]
        throughputs = [stage.operations_per_second for stage in stages]
        summary[name] = {
            "median_seconds": statistics.median(durations),
            "minimum_seconds": min(durations),
            "maximum_seconds": max(durations),
            "median_operations_per_second": statistics.median(throughputs),
            "maximum_peak_python_bytes": max(
                stage.peak_python_bytes for stage in stages
            ),
        }
    return summary


def print_summary(result: BenchmarkResult) -> None:
    """Print compact human-readable stage measurements."""
    print("\nEnvSight Performance Benchmark")
    print("=" * 72)
    print(f"Python:       {result.python_version}")
    print(f"Platform:     {result.platform}")
    print(f"Records:      {result.records_per_round:,}")
    print(f"Rounds:       {result.rounds}\n")
    print(f"{'Stage':<24}{'Median (s)':>13}{'Ops/sec':>15}{'Peak MiB':>13}")
    print("-" * 72)
    for name, metrics in result.summary.items():
        peak_mib = metrics["maximum_peak_python_bytes"] / (1024 * 1024)
        print(
            f"{name:<24}{metrics['median_seconds']:>13.4f}"
            f"{metrics['median_operations_per_second']:>15,.1f}"
            f"{peak_mib:>13.2f}"
        )
    latest = result.results[-1]
    print("\nLast Round Output")
    print("-" * 72)
    print(f"Observations:   {latest.observations:,}")
    print(f"Evidence:       {latest.evidence:,}")
    print(f"Facts:          {latest.facts:,}")
    print(f"Justifications: {latest.justifications:,}")
    print(f"Findings:       {latest.findings:,}")
    print(f"HTML bytes:     {latest.html_bytes:,}")
    print(f"JSON bytes:     {latest.json_bytes:,}")
    print("\nNote: Results describe synthetic workloads, not live host performance.")


def positive_integer(value: str) -> int:
    """Parse a strictly positive integer argument."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a positive integer.") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("Value must be greater than zero.")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Build the benchmark CLI."""
    parser = argparse.ArgumentParser(
        description="Benchmark EnvSight using deterministic synthetic evidence.",
    )
    parser.add_argument(
        "--records", type=positive_integer, default=DEFAULT_RECORDS,
        help=f"Synthetic evidence records per round (default: {DEFAULT_RECORDS}).",
    )
    parser.add_argument(
        "--rounds", type=positive_integer, default=DEFAULT_ROUNDS,
        help=f"Benchmark rounds (default: {DEFAULT_ROUNDS}).",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print benchmark results as JSON.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Optionally write results to a new JSON file.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and return an appropriate exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.records > MAX_RECORDS:
        parser.error(f"--records cannot exceed {MAX_RECORDS:,}.")
    if args.rounds > MAX_ROUNDS:
        parser.error(f"--rounds cannot exceed {MAX_ROUNDS}.")
    try:
        results: list[RoundResult] = []
        with tempfile.TemporaryDirectory(
            prefix="envsight-benchmark-",
        ) as temporary_directory:
            output_root = Path(temporary_directory)
            for round_number in range(1, args.rounds + 1):
                results.append(benchmark_round(
                    record_count=args.records,
                    round_number=round_number,
                    output_root=output_root,
                ))
        benchmark = BenchmarkResult(
            benchmark_version=BENCHMARK_VERSION,
            python_version=platform.python_version(),
            platform=platform.platform(),
            records_per_round=args.records,
            rounds=args.rounds,
            results=results,
            summary=summarize(results),
        )
        serialized = json.dumps(asdict(benchmark), indent=2, sort_keys=True)
        if args.output is not None:
            with args.output.expanduser().open("x", encoding="utf-8") as handle:
                handle.write(serialized + "\n")
        if args.json:
            print(serialized)
        else:
            print_summary(benchmark)
            if args.output is not None:
                print(f"\nSaved results: {args.output}")
        return 0
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
