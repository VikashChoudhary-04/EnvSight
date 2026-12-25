"""
EnvSight — End-to-End Integration Tests.

Integration coverage:

1. Evidence normalization into observed facts.
2. Multi-stage recursive reasoning.
3. Derived fact provenance.
4. Recursive evidence withdrawal.
5. Alternative evidence support.
6. Adaptive discovery policy enforcement.
7. Simulated discovery execution.
8. Security assessment classification.
9. Evidence and finding serialization.
10. Offline HTML and JSON generation.
11. Repeated report isolation.
12. Standalone and extended report metadata.
13. CLI argument routing.
14. Quiet-mode propagation.
15. Reporting failure propagation.
16. Restricted filesystem collection.

No real privilege transitions, network requests, or
host-inspection subprocesses are performed.

The integration tests distinguish simulated execution from
verified operating-system capabilities. Passing these tests
does not establish that automatic privileged child collection
is implemented or secure.

All filesystem operations use pytest temporary directories.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from envsight import cli
from envsight.assessment import (
    AssessmentCandidate,
    AssessmentRegistry,
    AssessmentRule,
    PrivilegeAssessmentEngine,
)
from envsight.collectors import CollectionContext
from envsight.discovery import (
    DiscoveryEngine,
    DiscoveryRegistry,
    DiscoveryRule,
)
from envsight.evidence import EvidenceStore
from envsight.models import (
    ActionStatus,
    AnalysisDataset,
    EvidenceSource,
    FactStatus,
    FindingState,
    InspectionAction,
    OperationalProfile,
    ValidationState,
    stable_identifier,
)
from envsight.policy import (
    PolicyEngine,
    build_default_policy,
)
from envsight.reasoning import (
    FactCondition,
    InferenceRule,
    ReasoningEngine,
    RuleConclusion,
    RuleRegistry,
)
from envsight.reporting import (
    ReportWriter,
    write_reports,
)


# ---------------------------------------------------------------------
# Shared synthetic helpers
# ---------------------------------------------------------------------

def add_observed(
    store: EvidenceStore,
    *,
    predicate: str,
    value: object,
    subject: str = "integration-host",
    source_name: str = "primary",
):
    """Create a grounded fact and return its observation and fact."""
    source = EvidenceSource(
        source_type="test_fixture",
        locator=f"fixture://integration/{source_name}/{predicate}",
        collector="integration_test",
        collected_at="2026-01-01T00:00:00+00:00",
    )

    observation = store.add_observation(
        category="integration",
        subject=subject,
        attribute=predicate,
        value=value,
        source=source,
        validation=ValidationState.VERIFIED,
    )

    evidence = store.normalize_observation(
        observation.identifier
    )

    fact = store.add_observed_fact(
        evidence.identifier
    )

    return observation, fact


def inference_rule(
    identifier: str,
    source_predicate: str,
    target_predicate: str,
) -> InferenceRule:
    """Create one deterministic inference rule."""

    def evaluate(bindings):
        premise = bindings["premise"]

        if premise.value is not True:
            return ()

        return (
            RuleConclusion(
                subject=premise.subject,
                predicate=target_predicate,
                value=True,
            ),
        )

    return InferenceRule(
        identifier=identifier,
        description=(
            f"{source_predicate} implies {target_predicate}"
        ),
        conditions=(
            FactCondition(
                variable="premise",
                predicate=source_predicate,
            ),
        ),
        evaluator=evaluate,
    )


def make_reasoning_engine(
    store: EvidenceStore,
) -> ReasoningEngine:
    """Create an engine with a two-stage inference chain."""
    registry = RuleRegistry()

    registry.register(
        inference_rule(
            "integration.first",
            "initial_restriction",
            "restriction_detected",
        )
    )

    registry.register(
        inference_rule(
            "integration.second",
            "restriction_detected",
            "security_review_required",
        )
    )

    return ReasoningEngine(
        evidence_store=store,
        registry=registry,
    )


def build_dataset(
    store: EvidenceStore,
    *,
    profile: OperationalProfile = OperationalProfile.STANDALONE,
    operation: str = "standalone",
    run_id: str = "integration-run",
) -> AnalysisDataset:
    """
    Assemble a report dataset from the evidence store.

    This is a test helper, not a replacement for the
    production CLI's complete dataset assembly.
    """
    snapshot = store.snapshot()

    dataset = AnalysisDataset(
        schema_version="1.0",
        run_id=run_id,
        profile=profile,
        operation=operation,
        metadata={
            "source": "synthetic_integration_test",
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

    return dataset


def report_payload(path: Path) -> dict[str, Any]:
    """Load a generated JSON report."""
    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert isinstance(payload, dict)
    return payload


def find_collection(
    value: Any,
    collection_name: str,
) -> list[dict[str, Any]]:
    """Find a named record collection within a report payload."""
    if isinstance(value, dict):
        results = []

        for key, item in value.items():
            if key == collection_name and isinstance(item, list):
                results.extend(
                    record
                    for record in item
                    if isinstance(record, dict)
                )
            else:
                results.extend(
                    find_collection(item, collection_name)
                )

        return results

    if isinstance(value, list):
        results = []

        for item in value:
            results.extend(
                find_collection(item, collection_name)
            )

        return results

    return []


# ---------------------------------------------------------------------
# Evidence and recursive reasoning integration
# ---------------------------------------------------------------------

def test_observation_to_recursive_conclusion() -> None:
    """A grounded observation must support multi-stage reasoning."""
    store = EvidenceStore()

    _, original = add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    engine = make_reasoning_engine(store)
    engine.run()

    intermediate = store.find_facts(
        "integration-host",
        "restriction_detected",
    )

    conclusions = store.find_facts(
        "integration-host",
        "security_review_required",
    )

    assert original.status == FactStatus.OBSERVED
    assert intermediate
    assert conclusions

    assert intermediate[0].status == FactStatus.DERIVED
    assert conclusions[0].status == FactStatus.DERIVED


def test_recursive_conclusion_retains_dependency_chain() -> None:
    """A final conclusion must trace back through its premises."""
    store = EvidenceStore()

    _, original = add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    make_reasoning_engine(store).run()

    intermediate = store.find_facts(
        "integration-host",
        "restriction_detected",
    )[0]

    conclusion = store.find_facts(
        "integration-host",
        "security_review_required",
    )[0]

    first_justification = store.get_justification(
        intermediate.justification_ids[0]
    )

    second_justification = store.get_justification(
        conclusion.justification_ids[0]
    )

    assert original.identifier in (
        first_justification.premise_fact_ids
    )

    assert intermediate.identifier in (
        second_justification.premise_fact_ids
    )


def test_evidence_withdrawal_retracts_recursive_result() -> None:
    """Removing the only source must retract dependent conclusions."""
    store = EvidenceStore()

    observation, _ = add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    make_reasoning_engine(store).run()

    conclusion = store.find_facts(
        "integration-host",
        "security_review_required",
    )[0]

    store.withdraw_observation(
        observation.identifier
    )

    assert store.get_fact(
        conclusion.identifier
    ).active is False


def test_independent_evidence_preserves_observed_fact() -> None:
    """Withdrawing one of two sources must preserve the other."""
    store = EvidenceStore()

    first, fact = add_observed(
        store,
        predicate="initial_restriction",
        value=True,
        source_name="first",
    )

    second, second_fact = add_observed(
        store,
        predicate="initial_restriction",
        value=True,
        source_name="second",
    )

    assert fact.identifier == second_fact.identifier

    store.withdraw_observation(
        first.identifier
    )

    assert store.get_fact(fact.identifier).active is True

    supporting = store.supporting_observations(
        fact.evidence_ids[0],
        active_only=True,
    )

    assert second.identifier in {
        item.identifier
        for item in supporting
    }


def test_hypothesis_cannot_bootstrap_recursive_chain() -> None:
    """Unsupported hypotheses must not activate grounded rules."""
    store = EvidenceStore()

    store.add_hypothesis(
        subject="integration-host",
        predicate="initial_restriction",
        value=True,
    )

    make_reasoning_engine(store).run()

    assert not store.find_facts(
        "integration-host",
        "security_review_required",
    )


# ---------------------------------------------------------------------
# Adaptive discovery and policy integration
# ---------------------------------------------------------------------

def make_discovery_action(
    *,
    approved: bool = True,
    name: str = "kernel",
    executable: str = "/usr/bin/uname",
) -> InspectionAction:
    """Construct a deterministic synthetic inspection action."""
    return InspectionAction(
        identifier=stable_identifier(
            "integration_action",
            name,
            executable,
            ("-r",),
        ),
        name=name,
        executable=executable,
        arguments=("-r",),
        purpose="Synthetic read-only kernel inspection.",
        approved=approved,
        timeout_seconds=1.0,
        max_output_bytes=1024,
    )


def discovery_rule(
    action: InspectionAction,
) -> DiscoveryRule:
    """Propose an action when a grounded trigger exists."""

    def evaluate(*args: Any, **kwargs: Any):
        return (action,)

    return DiscoveryRule(
        identifier="integration.discovery",
        description="Synthetic inspection proposal.",
        required_predicates=("discovery_trigger",),
        evaluator=evaluate,
    )


def run_discovery(
    *,
    action: InspectionAction,
    executor: Any,
) -> DiscoveryEngine:
    """Execute discovery with a synthetic executor."""
    store = EvidenceStore()

    add_observed(
        store,
        predicate="discovery_trigger",
        value=True,
    )

    registry = DiscoveryRegistry()
    registry.register(discovery_rule(action))

    engine = DiscoveryEngine(
        evidence_store=store,
        reasoning_engine=ReasoningEngine(
            evidence_store=store,
            registry=RuleRegistry(),
        ),
        registry=registry,
        policy_engine=PolicyEngine(
            build_default_policy()
        ),
        executor=executor,
    )

    engine.run()

    return engine


def test_registered_approved_discovery_action(
    fake_executor: Any,
) -> None:
    """A policy-approved read-only proposal can be executed."""
    engine = run_discovery(
        action=make_discovery_action(),
        executor=fake_executor,
    )

    assert len(fake_executor.actions) == 1
    assert len(engine.executions()) == 1


def test_unapproved_discovery_action_is_blocked(
    fake_executor: Any,
) -> None:
    """Discovery must not execute an unapproved action."""
    run_discovery(
        action=make_discovery_action(approved=False),
        executor=fake_executor,
    )

    assert not fake_executor.actions


def test_unregistered_discovery_action_is_blocked(
    fake_executor: Any,
) -> None:
    """An unknown executable must not bypass the policy registry."""
    run_discovery(
        action=make_discovery_action(
            name="unknown_action",
            executable="/usr/bin/unknown-action",
        ),
        executor=fake_executor,
    )

    assert not fake_executor.actions


def test_failed_discovery_execution_is_recorded(
    failed_executor: Any,
) -> None:
    """Failed synthetic inspections must remain auditable."""
    engine = run_discovery(
        action=make_discovery_action(),
        executor=failed_executor,
    )

    assert engine.executions()
    assert engine.executions()[0].status == ActionStatus.FAILED


# ---------------------------------------------------------------------
# Security assessment integration
# ---------------------------------------------------------------------

def make_assessment_engine(
    store: EvidenceStore,
) -> PrivilegeAssessmentEngine:
    """Create a synthetic security assessment rule."""

    def evaluate(bindings):
        facts = store.find_facts(
            "integration-host",
            "security_review_required",
        )

        if not facts:
            return ()

        fact = facts[0]

        return (
            AssessmentCandidate(
                category="security_configuration",
                title="Synthetic security review",
                description=(
                    "Grounded evidence indicates a condition "
                    "requiring security review."
                ),
                affected_component="integration-host",
                supporting_fact_ids=(fact.identifier,),
                relevant_paths=(),
                prerequisites=(
                    "Verify the affected configuration.",
                ),
                impact="Potential exposure; not demonstrated.",
                limitations=(
                    "No privilege transition was attempted."
                ),
                remediation=(
                    "Review configuration and apply least privilege."
                ),
            ),
        )

    registry = AssessmentRegistry()

    registry.register(
        AssessmentRule(
            identifier="integration.assessment",
            description="Synthetic grounded security assessment.",
            required_predicates=("security_review_required",),
            evaluator=evaluate,
        )
    )

    return PrivilegeAssessmentEngine(
        evidence_store=store,
        registry=registry,
    )


def test_recursive_reasoning_feeds_security_assessment() -> None:
    """A derived fact must be usable by the assessment engine."""
    store = EvidenceStore()

    add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    make_reasoning_engine(store).run()

    assessment = make_assessment_engine(store)
    assessment.assess()

    findings = assessment.findings()

    assert findings
    assert any(
        finding.category == "security_configuration"
        for finding in findings
    )


def test_assessment_does_not_claim_privilege_transition() -> None:
    """A security candidate is not proof of successful elevation."""
    store = EvidenceStore()

    add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    make_reasoning_engine(store).run()

    assessment = make_assessment_engine(store)
    assessment.assess()

    assert assessment.findings()

    assert all(
        finding.state != FindingState.TRANSITION_DEMONSTRATED
        for finding in assessment.findings()
    )

    assert all(
        finding.state != FindingState.PRIVILEGED_CONTEXT_VERIFIED
        for finding in assessment.findings()
    )


# ---------------------------------------------------------------------
# Complete analysis-to-report integration
# ---------------------------------------------------------------------

def test_reasoning_and_assessment_generate_reports(
    report_output_directory: Path,
) -> None:
    """
    Combine observed evidence, recursive reasoning, assessment,
    and the production report writer.
    """
    store = EvidenceStore()

    add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    make_reasoning_engine(store).run()

    assessment = make_assessment_engine(store)
    assessment.assess()

    dataset = build_dataset(store)

    dataset.findings.extend(
        assessment.findings()
    )

    paths = write_reports(
        dataset,
        output_root=report_output_directory,
    )

    assert paths.html_path.is_file()
    assert paths.json_path.is_file()

    payload = report_payload(paths.json_path)

    facts = find_collection(payload, "facts")
    findings = find_collection(payload, "findings")

    assert any(
        item.get("predicate") == "security_review_required"
        for item in facts
    )

    assert any(
        item.get("category") == "security_configuration"
        for item in findings
    )


def test_report_preserves_derived_fact_provenance(
    report_output_directory: Path,
) -> None:
    """JSON output must retain recursive justification records."""
    store = EvidenceStore()

    add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    make_reasoning_engine(store).run()

    dataset = build_dataset(store)

    paths = write_reports(
        dataset,
        output_root=report_output_directory,
    )

    payload = report_payload(paths.json_path)

    justifications = find_collection(
        payload,
        "justifications",
    )

    assert any(
        item.get("rule_id") == "integration.first"
        for item in justifications
    )

    assert any(
        item.get("rule_id") == "integration.second"
        for item in justifications
    )


def test_extended_report_identifies_requested_operation(
    report_output_directory: Path,
) -> None:
    """
    Extended metadata must survive serialization.

    This does not claim that a privilege transition occurred.
    """
    store = EvidenceStore()

    add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    dataset = build_dataset(
        store,
        profile=OperationalProfile.EXTENDED,
        operation="assess-privesc",
        run_id="extended-integration-run",
    )

    paths = write_reports(
        dataset,
        output_root=report_output_directory,
    )

    serialized = json.dumps(
        report_payload(paths.json_path)
    )

    assert "extended" in serialized
    assert "assess-privesc" in serialized


def test_repeated_integrated_reports_do_not_overwrite(
    report_output_directory: Path,
) -> None:
    """Repeated analyses must preserve previous output files."""
    store = EvidenceStore()

    add_observed(
        store,
        predicate="initial_restriction",
        value=True,
    )

    dataset = build_dataset(store)

    writer = ReportWriter(
        output_root=report_output_directory,
    )

    first = writer.write(dataset)

    original_html = first.html_path.read_bytes()
    original_json = first.json_path.read_bytes()

    second = writer.write(dataset)

    assert first.directory != second.directory
    assert first.html_path.read_bytes() == original_html
    assert first.json_path.read_bytes() == original_json


# ---------------------------------------------------------------------
# Restricted filesystem integration
# ---------------------------------------------------------------------

def test_restricted_file_is_not_collected(
    isolated_workspace: Path,
    tmp_path: Path,
) -> None:
    """A collection policy must block files outside approved roots."""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"synthetic-restricted-value")

    policy = build_default_policy()

    from dataclasses import replace

    policy = replace(
        policy,
        allowed_read_roots=(str(isolated_workspace),),
    )

    context = CollectionContext(
        policy=policy,
        evidence_store=EvidenceStore(),
    )

    result = context.read_file(
        outside,
        category="integration",
    )

    assert result.success is False
    assert result.content == b""


def test_restricted_collection_can_continue_with_allowed_file(
    isolated_workspace: Path,
    tmp_path: Path,
) -> None:
    """A blocked read must not prevent later authorized collection."""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"restricted")

    inside = isolated_workspace / "allowed.txt"
    inside.write_bytes(b"authorized-evidence")

    from dataclasses import replace

    policy = replace(
        build_default_policy(),
        allowed_read_roots=(str(isolated_workspace),),
    )

    context = CollectionContext(
        policy=policy,
        evidence_store=EvidenceStore(),
    )

    blocked = context.read_file(
        outside,
        category="integration",
    )

    allowed = context.read_file(
        inside,
        category="integration",
    )

    assert blocked.success is False
    assert allowed.success is True
    assert allowed.content == b"authorized-evidence"


# ---------------------------------------------------------------------
# CLI routing integration
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("arguments", "expected_profile", "expected_operation"),
    [
        ([], OperationalProfile.STANDALONE, "standalone"),
        (
            ["--profile", "extended", "--collect"],
            OperationalProfile.EXTENDED,
            "collect",
        ),
        (
            ["--profile", "extended", "--assess-privesc"],
            OperationalProfile.EXTENDED,
            "assess-privesc",
        ),
    ],
)
def test_cli_routes_analysis_modes(
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    expected_profile: OperationalProfile,
    expected_operation: str,
) -> None:
    """The CLI must route supported modes to its analysis runner."""
    calls: list[dict[str, Any]] = []

    def synthetic_runner(**kwargs: Any) -> int:
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        synthetic_runner,
    )

    result = cli.main(arguments)

    assert result == 0
    assert len(calls) == 1
    assert calls[0]["profile"] == expected_profile
    assert calls[0]["operation"] == expected_operation


def test_cli_quiet_mode_reaches_analysis_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quiet mode must be propagated rather than ignored."""
    calls: list[dict[str, Any]] = []

    def synthetic_runner(**kwargs: Any) -> int:
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        synthetic_runner,
    )

    result = cli.main(["--quiet"])

    assert result == 0
    assert calls
    assert calls[0]["quiet"] is True


def test_cli_rejects_extended_operation_without_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Extended-only operations must not run in standalone mode."""
    calls: list[dict[str, Any]] = []

    def synthetic_runner(**kwargs: Any) -> int:
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        synthetic_runner,
    )

    with pytest.raises(SystemExit) as exc:
        cli.main(["--assess-privesc"])

    assert exc.value.code != 0
    assert not calls


def test_cli_rejects_conflicting_extended_operations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI must reject simultaneous incompatible operations."""
    calls: list[dict[str, Any]] = []

    def synthetic_runner(**kwargs: Any) -> int:
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        synthetic_runner,
    )

    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "--profile",
                "extended",
                "--collect",
                "--assess-privesc",
            ]
        )

    assert exc.value.code != 0
    assert not calls


def test_cli_propagates_nonzero_analysis_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An analysis failure must not be reported as success."""
    monkeypatch.setattr(
        cli,
        "_run_analysis",
        lambda **kwargs: 3,
    )

    assert cli.main([]) == 3


# ---------------------------------------------------------------------
# Trusted discovery-result normalization integration
# ---------------------------------------------------------------------


def _inspection_test_context() -> tuple[EvidenceStore, CollectionContext]:
    """Build an isolated collection context without host inspection."""
    store = EvidenceStore()
    context = CollectionContext(
        policy=build_default_policy(),
        evidence_store=store,
    )
    return store, context


def _inspection_execution(
    action: InspectionAction,
    *,
    stdout: str = "6.8.0-integration\n",
    status: ActionStatus = ActionStatus.SUCCESS,
    truncated: bool = False,
):
    """Return a synthetic execution record; no command is launched."""
    from envsight.models import ExecutionRecord

    return ExecutionRecord(
        identifier=stable_identifier(
            "integration_inspection_execution",
            action.identifier,
            stdout,
            status.value,
        ),
        action_id=action.identifier,
        status=status,
        stdout=stdout,
        output_truncated=truncated,
    )


def test_inspection_consumer_normalizes_successful_kernel_result() -> None:
    """An approved successful kernel inspection creates grounded facts."""
    from envsight.inspection_results import InspectionResultConsumer

    store, context = _inspection_test_context()
    action = make_discovery_action()
    execution = _inspection_execution(action)

    InspectionResultConsumer(context)(action, execution)

    facts = store.find_facts("local-host", "kernel_release")
    assert len(facts) == 1
    assert facts[0].value == "6.8.0-integration"
    assert facts[0].status == FactStatus.OBSERVED
    assert facts[0].evidence_ids

    snapshot = store.snapshot()
    assert any(
        record.get("source", {}).get("action_id") == action.identifier
        for record in snapshot["observations"]
    )


def test_inspection_result_drives_recursive_reasoning() -> None:
    """Newly normalized inspection evidence can activate an inference."""
    from envsight.inspection_results import InspectionResultConsumer

    store, context = _inspection_test_context()
    action = make_discovery_action()
    InspectionResultConsumer(context)(action, _inspection_execution(action))

    def derive(bindings):
        premise = bindings["kernel"]
        if premise.value != "6.8.0-integration":
            return ()
        return (
            RuleConclusion(
                subject=premise.subject,
                predicate="kernel_inspection_reviewed",
                value=True,
            ),
        )

    registry = RuleRegistry()
    registry.register(
        InferenceRule(
            identifier="integration.inspection_result_reasoning",
            description="Derive a review marker from inspected kernel metadata.",
            conditions=(
                FactCondition(variable="kernel", predicate="kernel_release"),
            ),
            evaluator=derive,
        )
    )
    ReasoningEngine(evidence_store=store, registry=registry).run()

    conclusions = store.find_facts("local-host", "kernel_inspection_reviewed")
    assert len(conclusions) == 1
    assert conclusions[0].status == FactStatus.DERIVED
    assert conclusions[0].justification_ids


@pytest.mark.parametrize(
    ("status", "stdout", "truncated"),
    [
        (ActionStatus.FAILED, "6.8.0-integration\n", False),
        (ActionStatus.SUCCESS, "invalid kernel release with spaces\n", False),
        (ActionStatus.SUCCESS, "6.8.0-integration\n", True),
        (ActionStatus.SUCCESS, "", False),
    ],
)
def test_inspection_consumer_rejects_unusable_results(
    status: ActionStatus,
    stdout: str,
    truncated: bool,
) -> None:
    """Failed, malformed, and truncated outputs create no facts."""
    from envsight.inspection_results import InspectionResultConsumer

    store, context = _inspection_test_context()
    action = make_discovery_action()
    execution = _inspection_execution(
        action, stdout=stdout, status=status, truncated=truncated
    )

    InspectionResultConsumer(context)(action, execution)

    assert not store.find_facts("local-host", "kernel_release")
    assert not store.snapshot()["observations"]


def test_inspection_consumer_rejects_action_execution_mismatch() -> None:
    """An execution record cannot be attributed to a different action."""
    from dataclasses import replace
    from envsight.inspection_results import InspectionResultConsumer

    store, context = _inspection_test_context()
    action = make_discovery_action()
    execution = replace(
        _inspection_execution(action),
        action_id="different-action",
    )

    InspectionResultConsumer(context)(action, execution)
    assert not store.snapshot()["observations"]


def test_inspection_evidence_is_preserved_in_json_report(
    report_output_directory: Path,
) -> None:
    """Report serialization retains inspected facts and action provenance."""
    from envsight.inspection_results import InspectionResultConsumer

    store, context = _inspection_test_context()
    action = make_discovery_action()
    InspectionResultConsumer(context)(action, _inspection_execution(action))

    dataset = build_dataset(store, run_id="inspection-integration-run")
    paths = write_reports(dataset, output_root=report_output_directory)
    payload = report_payload(paths.json_path)

    facts = find_collection(payload, "facts")
    observations = find_collection(payload, "observations")

    assert any(
        record.get("predicate") == "kernel_release"
        and record.get("value") == "6.8.0-integration"
        for record in facts
    )
    assert any(
        record.get("source", {}).get("action_id") == action.identifier
        for record in observations
    )

# ---------------------------------------------------------------------
# Child workflow default-deny integration (no subprocesses)
# ---------------------------------------------------------------------


def test_child_workflow_blocks_unregistered_transition_without_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verified prerequisites cannot authorize an unregistered executable."""
    from envsight import child_orchestration
    from envsight.child_launcher import ChildLaunchConfig
    from envsight.child_orchestration import (
        ChildWorkflowState,
        collect_authorized_child_evidence,
    )
    from envsight.models import PrivilegeContext

    config = ChildLaunchConfig(
        executable="/usr/bin/python3",
        arguments=("-m", "envsight.child_helper"),
    )
    source = PrivilegeContext(
        identifier="synthetic-parent",
        uid=1000,
        euid=1000,
        gid=1000,
        egid=1000,
        verified=True,
        verification_method="kernel_process_identity",
    )
    action = InspectionAction(
        identifier="synthetic-transition",
        name="unregistered_child_transition",
        executable=config.executable,
        arguments=config.arguments,
        prerequisite_fact_ids=("verified-synthetic-prerequisite",),
        required_privilege_context_id=source.identifier,
        approved=True,
    )
    monkeypatch.setattr(
        child_orchestration, "current_process_matches", lambda context: True
    )

    def forbidden_launch(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A default-denied child workflow attempted to launch a process")

    monkeypatch.setattr(child_orchestration, "launch_child", forbidden_launch)
    result = collect_authorized_child_evidence(
        policy_engine=PolicyEngine(
            build_default_policy(
                profile=OperationalProfile.EXTENDED,
                operation="assess-privesc",
            )
        ),
        transition_action=action,
        source_context=source,
        verified_prerequisite_ids=frozenset({"verified-synthetic-prerequisite"}),
        helper_config=config,
    )
    assert result.state == ChildWorkflowState.BLOCKED
    assert result.evidence_store is None
    assert result.evidence_result is None
    assert result.privilege_transition_demonstrated is False


def test_child_workflow_rejects_unverified_parent_before_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unverified source identity must block before policy or launch."""
    from envsight import child_orchestration
    from envsight.child_launcher import ChildLaunchConfig
    from envsight.child_orchestration import (
        ChildWorkflowState,
        collect_authorized_child_evidence,
    )
    from envsight.models import PrivilegeContext

    source = PrivilegeContext(
        identifier="unverified-parent",
        uid=1000,
        euid=1000,
        gid=1000,
        egid=1000,
        verified=False,
    )
    config = ChildLaunchConfig(executable="/usr/bin/python3")
    action = InspectionAction(
        identifier="synthetic-transition",
        name="unregistered_child_transition",
        executable=config.executable,
        prerequisite_fact_ids=("synthetic-prerequisite",),
        approved=True,
    )

    def forbidden_launch(*args: Any, **kwargs: Any) -> None:
        pytest.fail("An unverified parent caused a child launch")

    monkeypatch.setattr(child_orchestration, "launch_child", forbidden_launch)
    result = collect_authorized_child_evidence(
        policy_engine=PolicyEngine(build_default_policy()),
        transition_action=action,
        source_context=source,
        verified_prerequisite_ids=frozenset({"synthetic-prerequisite"}),
        helper_config=config,
    )
    assert result.state == ChildWorkflowState.BLOCKED
    assert result.evidence_store is None
    assert result.privilege_transition_demonstrated is False

# ---------------------------------------------------------------------
# Production CLI dataset assembly -> offline reports
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("profile", "operation", "expected_status"),
    [
        (OperationalProfile.STANDALONE, "standalone", "not_applicable"),
        (OperationalProfile.EXTENDED, "collect", "not_applicable"),
        (OperationalProfile.EXTENDED, "assess-privesc", "not_configured"),
    ],
)
def test_production_dataset_assembly_to_reports_preserves_child_default_deny(
    tmp_path: Path,
    profile: OperationalProfile,
    operation: str,
    expected_status: str,
) -> None:
    """The real CLI dataset builder and report writer agree on child status.

    Synthetic dependencies replace collection and execution; no host inspection,
    subprocess, or privilege transition is performed.
    """
    from envsight.models import PrivilegeContext

    store = EvidenceStore()
    observation, fact = add_observed(
        store,
        predicate="integration_identity_marker",
        value="synthetic",
    )

    class SyntheticCollectionContext:
        def coverage_snapshot(self):
            return ()

        def limitations_snapshot(self):
            return ()

    class SyntheticDiscovery:
        def actions(self):
            return ()

        def executions(self):
            return ()

    class SyntheticAssessment:
        def findings(self):
            return ()

    parent = PrivilegeContext(
        identifier="synthetic-verified-parent",
        uid=1000,
        euid=1000,
        gid=1000,
        egid=1000,
        verified=True,
        verification_method="synthetic_test_fixture",
    )
    limitations: list[str] = []

    dataset = cli._build_dataset(
        run_id=f"synthetic-{operation}",
        profile=profile,
        operation=operation,
        started_at="2026-01-01T00:00:00+00:00",
        evidence_store=store,
        collection_context=SyntheticCollectionContext(),
        privilege_context=parent,
        discovery_engine=SyntheticDiscovery(),
        assessment_engine=SyntheticAssessment(),
        limitations=limitations,
    )

    # Production assembly must restore typed evidence and retain provenance.
    assert any(item.identifier == observation.identifier for item in dataset.observations)
    assert any(item.identifier == fact.identifier for item in dataset.facts)
    assert len(dataset.privilege_contexts) == 1
    assert dataset.privilege_contexts[0].identifier == parent.identifier

    paths = write_reports(dataset, output_root=tmp_path)
    payload = report_payload(paths.json_path)
    workflow = payload["metadata"]["child_workflow"]

    assert workflow["status"] == expected_status
    assert workflow["attempted"] is False
    assert workflow["privileged_child_verified"] is False
    assert workflow["privilege_transition_demonstrated"] is False
    assert payload["metadata"]["privileged_transition_demonstrated"] is False
    assert payload["metadata"]["privileged_child_session_available"] is False
    assert len(payload["privilege_contexts"]) == 1
    assert payload["privilege_contexts"][0]["identifier"] == parent.identifier
    assert any(item["identifier"] == observation.identifier for item in payload["observations"])
    assert any(item["identifier"] == fact.identifier for item in payload["facts"])

    html_report = paths.html_path.read_text(encoding="utf-8")
    assert "Privilege Contexts" in html_report
    assert "Child Workflow" in html_report
    assert parent.identifier in html_report
    assert "<script" not in html_report.lower()
    assert "https://" not in html_report
    assert "http://" not in html_report


def test_production_dataset_builder_does_not_modify_source_evidence() -> None:
    """Dataset assembly must not mutate the primary evidence store."""
    from envsight.models import PrivilegeContext

    store = EvidenceStore()
    add_observed(store, predicate="source_unchanged", value=True)
    before = store.snapshot()

    class EmptyContext:
        def coverage_snapshot(self):
            return ()

        def limitations_snapshot(self):
            return ()

    class EmptyDiscovery:
        def actions(self):
            return ()

        def executions(self):
            return ()

    class EmptyAssessment:
        def findings(self):
            return ()

    cli._build_dataset(
        run_id="immutable-source-test",
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
        started_at="2026-01-01T00:00:00+00:00",
        evidence_store=store,
        collection_context=EmptyContext(),
        privilege_context=PrivilegeContext(
            identifier="test-parent", uid=1000, euid=1000,
            gid=1000, egid=1000, verified=True,
            verification_method="synthetic_test_fixture",
        ),
        discovery_engine=EmptyDiscovery(),
        assessment_engine=EmptyAssessment(),
        limitations=[],
    )

    assert store.snapshot() == before

