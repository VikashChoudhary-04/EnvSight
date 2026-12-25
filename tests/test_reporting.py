"""
EnvSight — Report Generation and Output Integrity Tests.

Tests the offline reporting subsystem, including:

- Exactly two report files per successful analysis.
- Self-contained HTML and structured JSON.
- Report directory isolation.
- Non-overwriting output behavior.
- Valid JSON serialization.
- Evidence and finding provenance.
- HTML escaping of untrusted evidence.
- Sensitive information redaction.
- Output size limits.
- Reporting error handling.
- No network or subprocess dependencies.

Security contracts:

1. Never overwrite an existing report.
2. Never interpret evidence as executable HTML.
3. Never include remote scripts or stylesheets.
4. Never silently omit required provenance.
5. Never report a failed write as successful.
6. Never exceed configured JSON output limits.
7. Never execute collected evidence.
8. Never expose raw credential values.
9. Never require an internet connection.
10. Never modify source evidence while reporting.

All tests use synthetic datasets and temporary directories.

Some tests intentionally establish strict release requirements.
Failures must be investigated against the implementation
before relaxing a security assertion.
"""

from __future__ import annotations

import json
import re
import subprocess

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from envsight.models import (
    AnalysisDataset,
    Evidence,
    EvidenceSource,
    Fact,
    FactStatus,
    FindingState,
    Observation,
    OperationalProfile,
    SecurityFinding,
    ValidationState,
    stable_identifier,
    to_json_compatible,
)
from envsight.reporting import (
    ReportError,
    ReportPaths,
    ReportWriter,
    write_reports,
)


# ---------------------------------------------------------------------
# Synthetic dataset helpers
# ---------------------------------------------------------------------

def make_dataset(
    *,
    run_id: str = "synthetic-report-run",
    profile: OperationalProfile = OperationalProfile.STANDALONE,
    operation: str = "standalone",
) -> AnalysisDataset:
    """Construct an isolated analysis dataset."""
    return AnalysisDataset(
        schema_version="1.0",
        run_id=run_id,
        profile=profile,
        operation=operation,
        metadata={
            "test_fixture": True,
            "environment": "synthetic",
        },
    )


def add_evidence(
    dataset: AnalysisDataset,
    *,
    subject: str = "synthetic-host",
    predicate: str = "kernel_release",
    value: Any = "6.1-test",
    locator: str = "fixture://system/kernel",
) -> tuple[Observation, Evidence, Fact]:
    """Add a complete synthetic observation-to-fact chain."""
    source = EvidenceSource(
        source_type="test_fixture",
        locator=locator,
        collector="pytest_reporting",
        collected_at="2026-01-01T00:00:00+00:00",
    )

    observation = Observation(
        identifier=stable_identifier(
            "observation",
            subject,
            predicate,
            value,
            locator,
        ),
        category="system",
        subject=subject,
        attribute=predicate,
        value=value,
        source=source,
        validation=ValidationState.VERIFIED,
    )

    evidence = Evidence(
        identifier=stable_identifier(
            "evidence",
            subject,
            predicate,
            value,
        ),
        subject=subject,
        predicate=predicate,
        value=value,
        observation_ids=(observation.identifier,),
        validation=ValidationState.VERIFIED,
    )

    fact = Fact(
        identifier=stable_identifier(
            "fact",
            subject,
            predicate,
            value,
        ),
        subject=subject,
        predicate=predicate,
        value=value,
        status=FactStatus.OBSERVED,
        evidence_ids=(evidence.identifier,),
        validation=ValidationState.VERIFIED,
    )

    dataset.observations.append(observation)
    dataset.evidence.append(evidence)
    dataset.facts.append(fact)

    return observation, evidence, fact


def add_finding(
    dataset: AnalysisDataset,
    fact: Fact,
    evidence: Evidence,
    *,
    title: str = "Synthetic configuration review",
    description: str = "Synthetic evidence requires review.",
    affected_component: str = "/synthetic/config",
) -> SecurityFinding:
    """Attach a conservative, evidence-grounded finding."""
    finding = SecurityFinding(
        identifier=stable_identifier(
            "finding",
            title,
            affected_component,
        ),
        category="configuration",
        title=title,
        description=description,
        affected_component=affected_component,
        state=FindingState.CANDIDATE,
        evidence_ids=(evidence.identifier,),
        fact_ids=(fact.identifier,),
        relevant_paths=(affected_component,),
        impact="Potential exposure; not demonstrated.",
        limitations="Synthetic evidence only.",
        remediation="Review and harden the configuration.",
        validation=ValidationState.UNVERIFIED,
    )

    dataset.findings.append(finding)
    return finding


def write_dataset(
    dataset: AnalysisDataset,
    output_root: Path,
    *,
    max_json_bytes: int = 32 * 1024 * 1024,
) -> ReportPaths:
    """Write reports using the real production writer."""
    writer = ReportWriter(
        output_root=output_root,
        max_json_bytes=max_json_bytes,
    )

    return writer.write(dataset)


def read_json(paths: ReportPaths) -> dict[str, Any]:
    """Parse the generated machine-readable report."""
    with paths.json_path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        result = json.load(handle)

    assert isinstance(result, dict)
    return result


def read_html(paths: ReportPaths) -> str:
    """Read the generated offline HTML report."""
    return paths.html_path.read_text(
        encoding="utf-8",
    )


def nested_values(value: Any):
    """Walk a JSON-compatible structure without assuming its layout."""
    yield value

    if isinstance(value, dict):
        for item in value.values():
            yield from nested_values(item)

    elif isinstance(value, list):
        for item in value:
            yield from nested_values(item)


def records_named(
    payload: dict[str, Any],
    name: str,
) -> list[dict[str, Any]]:
    """Locate a named record collection in a JSON report."""
    matches: list[dict[str, Any]] = []

    for value in nested_values(payload):
        if isinstance(value, dict):
            candidate = value.get(name)

            if isinstance(candidate, list):
                matches.extend(
                    item
                    for item in candidate
                    if isinstance(item, dict)
                )

    return matches


@pytest.fixture
def reporting_dataset() -> AnalysisDataset:
    """Provide a populated synthetic analysis dataset."""
    dataset = make_dataset()

    _, evidence, fact = add_evidence(dataset)

    add_finding(
        dataset,
        fact,
        evidence,
    )

    return dataset


# ---------------------------------------------------------------------
# Report creation
# ---------------------------------------------------------------------

def test_empty_dataset_generates_both_reports(
    report_output_directory: Path,
) -> None:
    """An empty valid analysis must still generate both reports."""
    paths = write_dataset(
        make_dataset(),
        report_output_directory,
    )

    assert paths.html_path.is_file()
    assert paths.json_path.is_file()


def test_populated_dataset_generates_both_reports(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """A populated analysis must generate HTML and JSON."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    assert paths.html_path.is_file()
    assert paths.json_path.is_file()


def test_report_filenames_are_exact(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The public reporting contract uses fixed filenames."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    assert paths.html_path.name == "index.html"
    assert paths.json_path.name == "report.json"


def test_successful_run_creates_exactly_two_report_files(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """A successful report directory must contain two files."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    files = {
        path.name
        for path in paths.directory.iterdir()
        if path.is_file()
    }

    assert files == {
        "index.html",
        "report.json",
    }


def test_report_paths_share_same_directory(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The HTML and JSON files must belong to one analysis run."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    assert paths.html_path.parent == paths.directory
    assert paths.json_path.parent == paths.directory


def test_report_directory_is_inside_output_root(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """Reports must remain within the configured output root."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    assert paths.directory.resolve().is_relative_to(
        report_output_directory.resolve()
    )


# ---------------------------------------------------------------------
# JSON structure and serialization
# ---------------------------------------------------------------------

def test_report_json_is_valid(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The JSON report must parse successfully."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    payload = read_json(paths)

    assert payload


def test_json_preserves_run_identifier(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The run identifier must remain available for traceability."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    payload = read_json(paths)
    serialized = json.dumps(payload)

    assert reporting_dataset.run_id in serialized


def test_json_preserves_profile_and_operation(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """A report must identify the analysis mode that produced it."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    payload = read_json(paths)

    assert "standalone" in json.dumps(payload)


def test_json_preserves_observation_identifier(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """Observation identifiers must survive report serialization."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    observations = records_named(
        read_json(paths),
        "observations",
    )

    identifiers = {
        record.get("identifier")
        for record in observations
    }

    assert (
        reporting_dataset.observations[0].identifier
        in identifiers
    )


def test_json_preserves_evidence_identifier(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """Evidence identifiers must remain available to consumers."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    evidence_records = records_named(
        read_json(paths),
        "evidence",
    )

    identifiers = {
        record.get("identifier")
        for record in evidence_records
    }

    assert (
        reporting_dataset.evidence[0].identifier
        in identifiers
    )


def test_json_preserves_fact_identifier(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """Fact identifiers must survive JSON serialization."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    facts = records_named(
        read_json(paths),
        "facts",
    )

    assert any(
        record.get("identifier")
        == reporting_dataset.facts[0].identifier
        for record in facts
    )


def test_json_preserves_finding_identifier(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """Finding identifiers must survive JSON serialization."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    findings = records_named(
        read_json(paths),
        "findings",
    )

    assert any(
        record.get("identifier")
        == reporting_dataset.findings[0].identifier
        for record in findings
    )


def test_json_preserves_evidence_relationships(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """A finding must retain references to supporting evidence."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    payload = read_json(paths)

    findings = records_named(
        payload,
        "findings",
    )

    matching = [
        record
        for record in findings
        if record.get("identifier")
        == reporting_dataset.findings[0].identifier
    ]

    assert matching

    assert (
        reporting_dataset.evidence[0].identifier
        in matching[0].get("evidence_ids", [])
    )

    assert (
        reporting_dataset.facts[0].identifier
        in matching[0].get("fact_ids", [])
    )


def test_json_serialization_handles_enums() -> None:
    """Model serialization must convert enums to JSON values."""
    dataset = make_dataset()

    converted = to_json_compatible(dataset)

    json.dumps(converted)

    assert isinstance(converted, dict)


def test_json_serialization_preserves_boolean_values() -> None:
    """Boolean observations must not become misleading strings."""
    dataset = make_dataset()

    add_evidence(
        dataset,
        predicate="no_new_privileges",
        value=True,
    )

    converted = to_json_compatible(dataset)

    observations = converted["observations"]

    assert observations[0]["value"] is True


# ---------------------------------------------------------------------
# HTML report integrity
# ---------------------------------------------------------------------

def test_html_contains_document_structure(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The generated report must be a complete HTML document."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    html = read_html(paths).lower()

    assert "<html" in html
    assert "</html>" in html
    assert "<body" in html
    assert "</body>" in html


def test_html_identifies_envsight(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The human-readable report must identify its producer."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    assert "EnvSight" in read_html(paths)


def test_html_includes_finding_title(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """Security findings must be visible in the HTML report."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    assert (
        reporting_dataset.findings[0].title
        in read_html(paths)
    )


def test_html_escapes_untrusted_markup(
    report_output_directory: Path,
) -> None:
    """Collected text must not become executable HTML markup."""
    dataset = make_dataset()

    malicious = (
        '<img src=x onerror="alert(1)">'
    )

    add_evidence(
        dataset,
        predicate="untrusted_value",
        value=malicious,
    )

    paths = write_dataset(
        dataset,
        report_output_directory,
    )

    html = read_html(paths)

    assert malicious not in html
    assert "&lt;img" in html or malicious not in html


def test_html_escapes_finding_titles(
    report_output_directory: Path,
) -> None:
    """Finding titles must be treated as untrusted text."""
    dataset = make_dataset()

    _, evidence, fact = add_evidence(dataset)

    title = '<script>alert("synthetic")</script>'

    add_finding(
        dataset,
        fact,
        evidence,
        title=title,
    )

    paths = write_dataset(
        dataset,
        report_output_directory,
    )

    html = read_html(paths)

    assert title not in html
    assert "<script>alert" not in html


def test_html_contains_no_remote_script_dependencies(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The report must work without loading external JavaScript."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    html = read_html(paths)

    assert not re.search(
        r"<script\b[^>]*\bsrc\s*=",
        html,
        flags=re.IGNORECASE,
    )


def test_html_contains_no_remote_stylesheet_dependencies(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The report must not depend on externally hosted CSS."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    html = read_html(paths)

    assert not re.search(
        r"<link\b[^>]*\brel\s*=\s*['\"]?stylesheet",
        html,
        flags=re.IGNORECASE,
    )


def test_html_contains_no_external_iframes(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """Untrusted report data must not introduce embedded frames."""
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    html = read_html(paths).lower()

    assert "<iframe" not in html


# ---------------------------------------------------------------------
# Sensitive-data handling
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "secret_value",
    [
        "password=synthetic-private-credential",
        "api_key=synthetic-private-credential",
        "access_token=synthetic-private-credential",
        "Authorization: Bearer synthetic-private-credential",
    ],
)
def test_sensitive_values_are_not_exposed(
    report_output_directory: Path,
    secret_value: str,
) -> None:
    """
    Common credential patterns must not leak into either
    generated report.
    """
    dataset = make_dataset()

    add_evidence(
        dataset,
        predicate="synthetic_configuration",
        value=secret_value,
    )

    paths = write_dataset(
        dataset,
        report_output_directory,
    )

    assert "synthetic-private-credential" not in (
        read_html(paths)
    )

    assert "synthetic-private-credential" not in (
        paths.json_path.read_text(encoding="utf-8")
    )


def test_redaction_does_not_remove_unrelated_evidence(
    report_output_directory: Path,
) -> None:
    """Redaction must not erase ordinary non-sensitive evidence."""
    dataset = make_dataset()

    add_evidence(
        dataset,
        predicate="kernel_release",
        value="6.1-synthetic-kernel",
    )

    paths = write_dataset(
        dataset,
        report_output_directory,
    )

    payload = json.dumps(read_json(paths))

    assert "6.1-synthetic-kernel" in payload


# ---------------------------------------------------------------------
# Report directory isolation and non-overwriting
# ---------------------------------------------------------------------

def test_consecutive_runs_use_distinct_directories(
    report_output_directory: Path,
) -> None:
    """Two successful runs must not share the same report directory."""
    first = write_dataset(
        make_dataset(run_id="first-run"),
        report_output_directory,
    )

    second = write_dataset(
        make_dataset(run_id="second-run"),
        report_output_directory,
    )

    assert first.directory != second.directory


def test_same_run_identifier_does_not_overwrite(
    report_output_directory: Path,
) -> None:
    """Repeated run identifiers must not overwrite earlier results."""
    dataset = make_dataset(run_id="repeated-run")

    first = write_dataset(
        dataset,
        report_output_directory,
    )

    original_html = first.html_path.read_bytes()
    original_json = first.json_path.read_bytes()

    second = write_dataset(
        dataset,
        report_output_directory,
    )

    assert first.directory != second.directory
    assert first.html_path.read_bytes() == original_html
    assert first.json_path.read_bytes() == original_json


def test_report_writer_does_not_modify_dataset(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """Reporting must not mutate the analysis being serialized."""
    before = to_json_compatible(reporting_dataset)

    write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    after = to_json_compatible(reporting_dataset)

    assert before == after


# ---------------------------------------------------------------------
# Output limits and failure handling
# ---------------------------------------------------------------------

def test_json_size_limit_is_enforced(
    report_output_directory: Path,
) -> None:
    """The writer must reject JSON exceeding its configured limit."""
    dataset = make_dataset()

    add_evidence(
        dataset,
        predicate="large_synthetic_value",
        value="X" * 8192,
    )

    writer = ReportWriter(
        output_root=report_output_directory,
        max_json_bytes=128,
    )

    with pytest.raises(ReportError):
        writer.write(dataset)


def test_unwritable_output_target_is_reported(
    tmp_path: Path,
) -> None:
    """
    A regular file cannot serve as the report directory root.

    The writer must report failure rather than claim success.
    """
    output_file = tmp_path / "not-a-directory"
    output_file.write_text(
        "synthetic",
        encoding="utf-8",
    )

    writer = ReportWriter(
        output_root=output_file,
    )

    with pytest.raises((ReportError, OSError)):
        writer.write(make_dataset())


def test_report_generation_does_not_launch_subprocesses(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report generation must be purely local and data-driven."""

    def forbidden_process(*args: Any, **kwargs: Any):
        raise AssertionError(
            "Report generation attempted subprocess execution."
        )

    monkeypatch.setattr(
        subprocess,
        "Popen",
        forbidden_process,
    )

    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    assert paths.html_path.is_file()
    assert paths.json_path.is_file()


def test_write_reports_convenience_function(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """The public convenience function must return usable paths."""
    paths = write_reports(
        reporting_dataset,
        output_root=report_output_directory,
    )

    assert isinstance(paths, ReportPaths)
    assert paths.html_path.exists()
    assert paths.json_path.exists()


def test_report_does_not_claim_candidate_is_exploited(
    reporting_dataset: AnalysisDataset,
    report_output_directory: Path,
) -> None:
    """
    Candidate findings must retain their conservative state.

    A potential issue must not be reported as a demonstrated
    privilege transition.
    """
    paths = write_dataset(
        reporting_dataset,
        report_output_directory,
    )

    findings = records_named(
        read_json(paths),
        "findings",
    )

    assert findings

    assert findings[0]["state"] == FindingState.CANDIDATE.value

# ---------------------------------------------------------------------
# Human-readable environment intelligence regression tests
# ---------------------------------------------------------------------

def test_html_groups_observations_and_explains_kernel_setting(
    report_output_directory: Path,
) -> None:
    dataset = make_dataset()
    add_evidence(dataset, predicate="kernel_pointer_restriction", value=0)
    rendered = read_html(write_dataset(dataset, report_output_directory))
    assert "Machine Configuration" in rendered
    assert "System Information" in rendered
    assert "Kernel pointer restriction" in rendered
    assert "kernel pointer addresses" in rendered
    assert "Source and validation details" in rendered


def test_html_derived_conclusions_are_separate_from_observations(
    report_output_directory: Path,
) -> None:
    dataset = make_dataset()
    _, evidence, fact = add_evidence(dataset)
    dataset.facts.append(replace(
        fact,
        identifier=stable_identifier("fact", "derived", "synthetic"),
        status=FactStatus.DERIVED,
        predicate="synthetic_derived_conclusion",
        evidence_ids=(evidence.identifier,),
    ))
    rendered = read_html(write_dataset(dataset, report_output_directory))
    assert "Derived Intelligence" in rendered
    assert "Synthetic derived conclusion" in rendered
    assert "Fact and supporting evidence IDs" in rendered
    assert "Fact Records (Technical Appendix)" in rendered


def test_html_human_inventory_still_escapes_untrusted_values(
    report_output_directory: Path,
) -> None:
    dataset = make_dataset()
    add_evidence(dataset, predicate="test_markup", value='<svg onload="alert(1)">')
    rendered = read_html(write_dataset(dataset, report_output_directory))
    assert '<svg onload="alert(1)">' not in rendered
    assert '&lt;svg' in rendered


def test_html_human_inventory_does_not_add_scripts(
    report_output_directory: Path,
) -> None:
    dataset = make_dataset()
    add_evidence(dataset)
    rendered = read_html(write_dataset(dataset, report_output_directory))
    assert '<script' not in rendered.lower()
    assert "script-src 'none'" in rendered
