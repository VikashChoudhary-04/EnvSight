
#!/usr/bin/env python3
"""
EnvSight — Reproducible Performance Benchmark.

Measures the performance of core EnvSight components using
synthetic, in-memory environmental evidence.

Benchmark stages:

    1. Evidence ingestion and normalization
    2. Recursive reasoning
    3. Security assessment
    4. HTML and JSON report generation

Measurements:

- Wall-clock execution time.
- Operations per second where applicable.
- Peak Python memory allocation.
- Generated report sizes.
- Number of observations, evidence records, facts,
  justifications, and findings.

Design principles:

- Standard library only.
- No real Linux system inspection.
- No network activity.
- No privilege transitions.
- No subprocess execution.
- Deterministic synthetic input values.
- Isolated temporary report directories.
- Machine-readable optional benchmark output.
- Explicit correctness checks.
- No artificial performance claims.

Example commands:

    python benchmarks/benchmark.py

    python benchmarks/benchmark.py --records 1000

    python benchmarks/benchmark.py --records 5000 --rounds 3

    python benchmarks/benchmark.py --records 1000 --json

    python benchmarks/benchmark.py --records 1000 --output results.json

Run from the EnvSight repository root after installation:

    python -m pip install -e .

Important:

The benchmark measures synthetic workloads. It does not
establish real-world collection speed, vulnerability detection
accuracy, or privilege-escalation capability.

Wall-clock measurements depend on hardware, operating-system
load, Python version, filesystem performance, and other factors.

Peak memory is measured with tracemalloc. This measures
Python-tracked allocations, not complete process RSS.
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
    AssessmentCandidate,
    AssessmentRegistry,
    AssessmentRule,
    PrivilegeAssessmentEngine,
)
from envsight.evidence import EvidenceStore
from envsight.models import (
    AnalysisDataset,
    EvidenceSource,
    Fact,
    OperationalProfile,
    ValidationState,
)
from envsight.reasoning import (
    FactCondition,
    InferenceRule,
    ReasoningEngine,
    RuleConclusion,
    RuleRegistry,
)
from envsight.reporting import ReportWriter


T = TypeVar("T")

BENCHMARK_VERSION = "1.0"
DEFAULT_RECORDS = 1000
DEFAULT_ROUNDS = 3
MAX_RECORDS = 50000
MAX_ROUNDS = 20


# ---------------------------------------------------------------------
# Measurement models
# ---------------------------------------------------------------------

@dataclass
class StageMeasurement:
    """Performance measurement for one benchmark stage."""

    name: str
    duration_seconds: float
    peak_python_bytes: int
    operations: int
    operations_per_second: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RoundResult:
    """Results from one complete benchmark iteration."""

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
    """Serializable summary of the complete benchmark."""

    benchmark_version: str
    python_version: str
    platform: str
    records_per_round: int
    rounds: int
    results: list[RoundResult]
    summary: dict[str, dict[str, float]]


# ---------------------------------------------------------------------
# Safe timing and memory measurement
# ---------------------------------------------------------------------

def measure(
    name: str,
    operation: Callable[[], T],
    *,
    operations: int,
    metadata: dict[str, Any] | None = None,
) -> tuple[T, StageMeasurement]:
    """
    Measure one operation using perf_counter and tracemalloc.

    Each stage is measured independently.

    tracemalloc adds overhead, so these numbers should be used
    for comparisons under consistent conditions rather than
    treated as raw, uninstrumented execution speed.
    """
    if operations < 0:
        raise ValueError("Operation count cannot be negative.")

    tracemalloc.start()

    started = time.perf_counter()

    try:
        result = operation()
        duration = time.perf_counter() - started
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    throughput = (
        operations / duration
        if duration > 0
        else 0.0
    )

    measurement = StageMeasurement(
        name=name,
        duration_seconds=duration,
        peak_python_bytes=peak_bytes,
        operations=operations,
        operations_per_second=throughput,
        metadata=metadata or {},
    )

    return result, measurement


# ---------------------------------------------------------------------
# Synthetic evidence generation
# ---------------------------------------------------------------------

def ingest_synthetic_evidence(
    store: EvidenceStore,
    record_count: int,
) -> list[Fact]:
    """
    Generate deterministic observed facts.

    Every record has a distinct subject and source locator,
    preventing accidental deduplication from reducing the
    requested workload.

    Values are synthetic and contain no real credentials,
    system configuration, or host-identifying information.
    """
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
            category="benchmark",
            subject=subject,
            attribute="synthetic_restriction",
            value=True,
            source=source,
            validation=ValidationState.VERIFIED,
        )

        evidence = store.normalize_observation(
            observation.identifier
        )

        fact = store.add_observed_fact(
            evidence.identifier
        )

        facts.append(fact)

    if len(facts) != record_count:
        raise RuntimeError(
            "Evidence ingestion produced an unexpected fact count."
        )

    return facts


# ---------------------------------------------------------------------
# Recursive reasoning benchmark
# ---------------------------------------------------------------------

def build_reasoning_registry() -> RuleRegistry:
    """
    Create a two-stage recursive inference chain.

    synthetic_restriction
        -> synthetic_review_required
        -> synthetic_assessment_ready

    This verifies that a derived fact can trigger a second
    inference rule.
    """
    registry = RuleRegistry()

    def first_evaluator(bindings):
        premise = bindings["premise"]

        if premise.value is not True:
            return ()

        return (
            RuleConclusion(
                subject=premise.subject,
                predicate="synthetic_review_required",
                value=True,
            ),
        )

    def second_evaluator(bindings):
        premise = bindings["premise"]

        if premise.value is not True:
            return ()

        return (
            RuleConclusion(
                subject=premise.subject,
                predicate="synthetic_assessment_ready",
                value=True,
            ),
        )

    registry.register(
        InferenceRule(
            identifier="benchmark.restriction_review",
            description=(
                "A synthetic restriction requires review."
            ),
            conditions=(
                FactCondition(
                    variable="premise",
                    predicate="synthetic_restriction",
                ),
            ),
            evaluator=first_evaluator,
        )
    )

    registry.register(
        InferenceRule(
            identifier="benchmark.assessment_ready",
            description=(
                "A reviewed synthetic restriction becomes "
                "an assessment candidate."
            ),
            conditions=(
                FactCondition(
                    variable="premise",
                    predicate="synthetic_review_required",
                ),
            ),
            evaluator=second_evaluator,
        )
    )

    return registry


def run_reasoning(
    store: EvidenceStore,
    record_count: int,
) -> None:
    """
    Run reasoning and verify both recursive inference levels.

    EvidenceStore.snapshot() returns JSON-compatible dictionaries,
    not Fact instances. Snapshot fields must therefore be read
    using dictionary keys rather than object attributes.
    """
    engine = ReasoningEngine(
        evidence_store=store,
        registry=build_reasoning_registry(),
    )

    engine.run()

    snapshot = store.snapshot()

    first_level = sum(
        1
        for fact in snapshot["facts"]
        if fact.get("active") is True
        and fact.get("predicate") == "synthetic_review_required"
    )

    second_level = sum(
        1
        for fact in snapshot["facts"]
        if fact.get("active") is True
        and fact.get("predicate") == "synthetic_assessment_ready"
    )

    if first_level != record_count:
        raise RuntimeError(
            "First-level reasoning produced "
            f"{first_level} facts; expected {record_count}."
        )

    if second_level != record_count:
        raise RuntimeError(
            "Second-level reasoning produced "
            f"{second_level} facts; expected {record_count}."
        )


# ---------------------------------------------------------------------
# Security assessment benchmark
# ---------------------------------------------------------------------

def build_assessment_registry() -> AssessmentRegistry:
    """
    Create a conservative synthetic assessment rule.

    The rule produces review candidates only. It does not
    claim exploitability or demonstrated privilege escalation.
    """
    registry = AssessmentRegistry()

    def evaluator(bindings):
        premise = bindings["premise"]

        if premise.value is not True:
            return ()

        return (
            AssessmentCandidate(
                category="benchmark_configuration",
                title="Synthetic security review",
                description=(
                    "Synthetic evidence indicates a condition "
                    "that requires configuration review."
                ),
                affected_component=premise.subject,
                supporting_fact_ids=(premise.identifier,),
                relevant_paths=(),
                prerequisites=(
                    "Verify the affected configuration.",
                ),
                impact=(
                    "Potential configuration exposure; "
                    "not demonstrated."
                ),
                limitations=(
                    "Synthetic benchmark evidence only."
                ),
                remediation=(
                    "Review configuration and enforce "
                    "least privilege."
                ),
            ),
        )

    registry.register(
        AssessmentRule(
            identifier="benchmark.security_review",
            description=(
                "Create a synthetic evidence-grounded finding."
            ),
            required_predicates=(
                "synthetic_assessment_ready",
            ),
            evaluator=evaluator,
        )
    )

    return registry


def run_assessment(
    store: EvidenceStore,
    record_count: int,
):
    """Generate and validate synthetic security findings."""
    engine = PrivilegeAssessmentEngine(
        evidence_store=store,
        registry=build_assessment_registry(),
        max_candidates_per_rule=max(256, record_count),
        max_findings=max(2048, record_count),
    )

    engine.assess()

    findings = engine.findings()

    if len(findings) != record_count:
        raise RuntimeError(
            "Assessment produced "
            f"{len(findings)} findings; "
            f"expected {record_count}."
        )

    return findings


# ---------------------------------------------------------------------
# Dataset assembly and reporting
# ---------------------------------------------------------------------

def assemble_dataset(
    store: EvidenceStore,
    findings: Any,
    *,
    round_number: int,
) -> AnalysisDataset:
    """Assemble a self-contained report dataset."""
    snapshot = store.snapshot()

    dataset = AnalysisDataset(
        schema_version="1.0",
        run_id=f"benchmark-round-{round_number}",
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
        metadata={
            "benchmark": True,
            "benchmark_version": BENCHMARK_VERSION,
            "synthetic_data": True,
        },
    )

    dataset.observations.extend(
        snapshot["observations"]
    )
    dataset.evidence.extend(
        snapshot["evidence"]
    )
    dataset.facts.extend(
        snapshot["facts"]
    )
    dataset.justifications.extend(
        snapshot["justifications"]
    )
    dataset.contradictions.extend(
        snapshot["contradictions"]
    )
    dataset.findings.extend(findings)

    return dataset


def generate_reports(
    dataset: AnalysisDataset,
    output_root: Path,
) -> tuple[int, int]:
    """
    Generate reports in a temporary directory.

    The benchmark verifies both report files exist and that
    the JSON document can be parsed successfully.
    """
    writer = ReportWriter(
        output_root=output_root,
        max_json_bytes=256 * 1024 * 1024,
    )

    paths = writer.write(dataset)

    if not paths.html_path.is_file():
        raise RuntimeError("HTML report was not generated.")

    if not paths.json_path.is_file():
        raise RuntimeError("JSON report was not generated.")

    with paths.json_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise RuntimeError(
            "JSON report does not contain an object."
        )

    html_bytes = paths.html_path.stat().st_size
    json_bytes = paths.json_path.stat().st_size

    if html_bytes <= 0 or json_bytes <= 0:
        raise RuntimeError(
            "Generated report unexpectedly contains no data."
        )

    return html_bytes, json_bytes


# ---------------------------------------------------------------------
# Complete benchmark round
# ---------------------------------------------------------------------

def benchmark_round(
    *,
    record_count: int,
    round_number: int,
    output_root: Path,
) -> RoundResult:
    """Execute one complete synthetic benchmark round."""
    store = EvidenceStore()
    stages: list[StageMeasurement] = []

    _, ingestion = measure(
        "evidence_ingestion",
        lambda: ingest_synthetic_evidence(
            store,
            record_count,
        ),
        operations=record_count,
    )
    stages.append(ingestion)

    _, reasoning = measure(
        "recursive_reasoning",
        lambda: run_reasoning(
            store,
            record_count,
        ),
        operations=record_count * 2,
    )
    stages.append(reasoning)

    findings, assessment = measure(
        "security_assessment",
        lambda: run_assessment(
            store,
            record_count,
        ),
        operations=record_count,
    )
    stages.append(assessment)

    dataset = assemble_dataset(
        store,
        findings,
        round_number=round_number,
    )

    report_sizes, reporting = measure(
        "report_generation",
        lambda: generate_reports(
            dataset,
            output_root,
        ),
        operations=1,
    )
    stages.append(reporting)

    html_bytes, json_bytes = report_sizes

    return RoundResult(
        round_number=round_number,
        records_requested=record_count,
        stages=stages,
        observations=len(dataset.observations),
        evidence=len(dataset.evidence),
        facts=len(dataset.facts),
        justifications=len(dataset.justifications),
        findings=len(dataset.findings),
        html_bytes=html_bytes,
        json_bytes=json_bytes,
    )


# ---------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------

def summarize(
    results: list[RoundResult],
) -> dict[str, dict[str, float]]:
    """
    Aggregate stage measurements across benchmark rounds.

    Median duration reduces sensitivity to occasional
    scheduling and filesystem delays.
    """
    summary: dict[str, dict[str, float]] = {}

    if not results:
        return summary

    stage_names = [
        stage.name
        for stage in results[0].stages
    ]

    for name in stage_names:
        measurements = [
            stage
            for result in results
            for stage in result.stages
            if stage.name == name
        ]

        durations = [
            stage.duration_seconds
            for stage in measurements
        ]

        throughputs = [
            stage.operations_per_second
            for stage in measurements
        ]

        memory = [
            stage.peak_python_bytes
            for stage in measurements
        ]

        summary[name] = {
            "median_seconds": statistics.median(durations),
            "minimum_seconds": min(durations),
            "maximum_seconds": max(durations),
            "median_operations_per_second": (
                statistics.median(throughputs)
            ),
            "maximum_peak_python_bytes": max(memory),
        }

    return summary


# ---------------------------------------------------------------------
# Human-readable output
# ---------------------------------------------------------------------

def print_summary(result: BenchmarkResult) -> None:
    """Display a compact, readable benchmark summary."""
    print()
    print("EnvSight Performance Benchmark")
    print("=" * 72)

    print(f"Python:       {result.python_version}")
    print(f"Platform:     {result.platform}")
    print(f"Records:      {result.records_per_round:,}")
    print(f"Rounds:       {result.rounds}")
    print()

    print(
        f"{'Stage':<24}"
        f"{'Median (s)':>13}"
        f"{'Ops/sec':>15}"
        f"{'Peak MiB':>13}"
    )

    print("-" * 72)

    for name, metrics in result.summary.items():
        peak_mib = (
            metrics["maximum_peak_python_bytes"]
            / (1024 * 1024)
        )

        print(
            f"{name:<24}"
            f"{metrics['median_seconds']:>13.4f}"
            f"{metrics['median_operations_per_second']:>15,.1f}"
            f"{peak_mib:>13.2f}"
        )

    print()

    latest = result.results[-1]

    print("Last Round Output")
    print("-" * 72)

    print(f"Observations:   {latest.observations:,}")
    print(f"Evidence:       {latest.evidence:,}")
    print(f"Facts:          {latest.facts:,}")
    print(f"Justifications: {latest.justifications:,}")
    print(f"Findings:       {latest.findings:,}")
    print(f"HTML bytes:     {latest.html_bytes:,}")
    print(f"JSON bytes:     {latest.json_bytes:,}")

    print()
    print(
        "Note: Results describe synthetic workloads, "
        "not live host performance."
    )


# ---------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------

def positive_integer(value: str) -> int:
    """Parse a strictly positive integer."""
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected a positive integer."
        ) from exc

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero."
        )

    return number


def build_parser() -> argparse.ArgumentParser:
    """Create the benchmark command-line interface."""
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark EnvSight using deterministic "
            "synthetic environmental evidence."
        ),
    )

    parser.add_argument(
        "--records",
        type=positive_integer,
        default=DEFAULT_RECORDS,
        help=(
            "Synthetic evidence records per round "
            f"(default: {DEFAULT_RECORDS})."
        ),
    )

    parser.add_argument(
        "--rounds",
        type=positive_integer,
        default=DEFAULT_ROUNDS,
        help=(
            "Number of benchmark rounds "
            f"(default: {DEFAULT_ROUNDS})."
        ),
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full benchmark result as JSON.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optionally save benchmark results to a JSON file.",
    )

    return parser


# ---------------------------------------------------------------------
# Main benchmark entry point
# ---------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """Execute the benchmark and return a process exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.records > MAX_RECORDS:
        parser.error(
            f"--records cannot exceed {MAX_RECORDS:,}."
        )

    if args.rounds > MAX_ROUNDS:
        parser.error(
            f"--rounds cannot exceed {MAX_ROUNDS}."
        )

    results: list[RoundResult] = []

    try:
        with tempfile.TemporaryDirectory(
            prefix="envsight-benchmark-"
        ) as temporary_directory:
            output_root = Path(temporary_directory)

            for round_number in range(1, args.rounds + 1):
                results.append(
                    benchmark_round(
                        record_count=args.records,
                        round_number=round_number,
                        output_root=output_root,
                    )
                )

        benchmark = BenchmarkResult(
            benchmark_version=BENCHMARK_VERSION,
            python_version=platform.python_version(),
            platform=platform.platform(),
            records_per_round=args.records,
            rounds=args.rounds,
            results=results,
            summary=summarize(results),
        )

        serialized = json.dumps(
            asdict(benchmark),
            indent=2,
            sort_keys=True,
        )

        if args.output is not None:
            output_path = args.output.expanduser()

            # Exclusive creation prevents silently replacing
            # an existing benchmark result.
            with output_path.open(
                "x",
                encoding="utf-8",
            ) as handle:
                handle.write(serialized)
                handle.write("\n")

        if args.json:
            print(serialized)
        else:
            print_summary(benchmark)

            if args.output is not None:
                print(
                    f"\nSaved results: {args.output}"
                )

        return 0

    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
    ) as exc:
        print(
            f"Benchmark failed: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
