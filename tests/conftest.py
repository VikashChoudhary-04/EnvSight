
"""
EnvSight — Shared Pytest Fixtures.

Reusable, isolated test foundations for the Recursive
Environment Intelligence Engine.

Testing principles:

1. Tests must not require root privileges.
2. Tests must not modify real Linux security settings.
3. Tests must not execute privilege-escalation payloads.
4. Tests must not depend on external network access.
5. Tests must not depend on the host's installed services.
6. Tests must not overwrite existing report files.
7. Test evidence must be deterministic and reproducible.
8. Filesystem fixtures must remain inside pytest-managed
   temporary directories.
9. Mock execution results must not launch subprocesses.
10. Privilege-context fixtures must not imply that a real
    privilege transition occurred.

The fixtures cover:

- Temporary output directories.
- Deterministic evidence sources.
- Empty and populated evidence stores.
- Observed and derived facts.
- Verified and unverified process contexts.
- Standalone and extended inspection policies.
- Registered collector and reasoning components.
- Discovery and assessment rule registries.
- Simulated execution results.
- Structured analysis datasets.
- Captured terminal streams.

Only Python's standard library and pytest are required.

Security-sensitive integration tests should mock the
operating-system boundary rather than changing the identity
or permissions of the actual test runner.
"""

from __future__ import annotations

import io

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import pytest

from envsight.assessment import (
    AssessmentRegistry,
    register_builtin_assessment_rules,
)
from envsight.collectors import (
    CollectionContext,
    CollectorRegistry,
)
from envsight.discovery import (
    DiscoveryRegistry,
    register_builtin_discovery_rules,
)
from envsight.evidence import EvidenceStore
from envsight.linux_security import register_security_collectors
from envsight.linux_system import register_system_collectors
from envsight.models import (
    ActionStatus,
    AnalysisDataset,
    EvidenceSource,
    ExecutionRecord,
    Fact,
    FactStatus,
    InspectionAction,
    OperationalProfile,
    PrivilegeContext,
    ValidationState,
    stable_identifier,
)
from envsight.policy import (
    Authorization,
    InspectionPolicy,
    PolicyEngine,
    ResourceLimits,
    build_default_policy,
)
from envsight.reasoning import (
    ReasoningEngine,
    RuleRegistry,
    register_builtin_rules,
)
from envsight.terminal import (
    TerminalConfig,
    TerminalUI,
)


# ---------------------------------------------------------------------
# Deterministic test identifiers
# ---------------------------------------------------------------------

TEST_RUN_ID = "envsight-test-run-001"
TEST_TIMESTAMP = "2026-01-01T00:00:00+00:00"

TEST_SOURCE_LOCATOR = "fixture://linux/security"
TEST_SOURCE_COLLECTOR = "pytest_fixture"


def test_identifier(
    record_type: str,
    *components: object,
) -> str:
    """
    Generate stable identifiers for controlled test records.

    Tests should use deterministic identifiers when checking
    provenance, deduplication, and recursive reasoning.
    """
    return stable_identifier(
        record_type,
        "envsight-tests",
        *components,
    )


# Prevent pytest from treating this helper as a test case.
test_identifier.__test__ = False


# ---------------------------------------------------------------------
# Temporary filesystem fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def isolated_workspace(
    tmp_path: Path,
) -> Path:
    """
    Return an isolated workspace managed by pytest.

    Tests must create their own files beneath this directory.
    No real Linux configuration files should be modified.
    """
    workspace = tmp_path / "envsight-workspace"
    workspace.mkdir(mode=0o700)

    return workspace


@pytest.fixture
def report_output_directory(
    isolated_workspace: Path,
) -> Path:
    """
    Provide a dedicated destination for generated reports.

    The reporting engine should create a new run directory
    beneath this location for every report invocation.
    """
    directory = isolated_workspace / "reports"
    directory.mkdir(mode=0o700)

    return directory


@pytest.fixture
def sample_text_file(
    isolated_workspace: Path,
) -> Path:
    """
    Create a harmless Linux-style configuration sample.

    The contents are deliberately synthetic and contain no
    credentials or host-specific security information.
    """
    config_directory = isolated_workspace / "etc"
    config_directory.mkdir()

    path = config_directory / "os-release"

    path.write_text(
        'NAME="EnvSight Test Linux"\n'
        'ID=envsight-test\n'
        'VERSION_ID="1.0"\n'
        'PRETTY_NAME="EnvSight Test Linux 1.0"\n',
        encoding="utf-8",
    )

    return path


@pytest.fixture
def sample_security_file(
    isolated_workspace: Path,
) -> Path:
    """
    Create a synthetic security configuration sample.

    The sample is not a real sudo policy and cannot grant
    privileges to any process.
    """
    security_directory = isolated_workspace / "security"
    security_directory.mkdir()

    path = security_directory / "security.conf"

    path.write_text(
        "test_mode=true\n"
        "allow_privilege_transition=false\n"
        "audit_enabled=true\n",
        encoding="utf-8",
    )

    return path


@pytest.fixture
def sample_directory_tree(
    isolated_workspace: Path,
) -> Path:
    """
    Create a small, bounded directory hierarchy.

    Useful for testing recursive traversal limits, file
    budgets, and predictable directory enumeration.
    """
    root = isolated_workspace / "sample-tree"

    directories = (
        root,
        root / "level-one",
        root / "level-one" / "level-two",
    )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    (root / "README.txt").write_text(
        "Synthetic EnvSight test directory.\n",
        encoding="utf-8",
    )

    (
        root / "level-one" / "configuration.txt"
    ).write_text(
        "feature_enabled=true\n",
        encoding="utf-8",
    )

    (
        root / "level-one" / "level-two" / "service.txt"
    ).write_text(
        "service=test-service\n",
        encoding="utf-8",
    )

    return root


# ---------------------------------------------------------------------
# Evidence and provenance fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def evidence_source() -> EvidenceSource:
    """
    Provide a deterministic, synthetic evidence source.

    The source points to a fixture URI, not a real host file.
    """
    return EvidenceSource(
        source_type="test_fixture",
        locator=TEST_SOURCE_LOCATOR,
        collector=TEST_SOURCE_COLLECTOR,
        collected_at=TEST_TIMESTAMP,
    )


@pytest.fixture
def evidence_store() -> EvidenceStore:
    """Provide a fresh evidence store for every test."""
    return EvidenceStore()


@pytest.fixture
def observed_fact_factory(
    evidence_store: EvidenceStore,
    evidence_source: EvidenceSource,
) -> Callable[..., Fact]:
    """
    Create grounded observed facts through the evidence store.

    This factory uses the production evidence lifecycle:

        Observation -> Evidence -> Observed Fact

    Tests should avoid constructing unsupported facts when
    testing the behavior of the evidence store itself.
    """

    def create(
        subject: str,
        predicate: str,
        value: object,
        *,
        category: str = "test",
        validation: ValidationState = (
            ValidationState.UNVERIFIED
        ),
    ) -> Fact:
        observation = evidence_store.add_observation(
            category=category,
            subject=subject,
            attribute=predicate,
            value=value,
            source=evidence_source,
            validation=validation,
        )

        evidence = evidence_store.normalize_observation(
            observation.identifier
        )

        return evidence_store.add_observed_fact(
            evidence.identifier
        )

    return create


@pytest.fixture
def populated_evidence_store(
    observed_fact_factory: Callable[..., Fact],
    evidence_store: EvidenceStore,
) -> EvidenceStore:
    """
    Provide a store with a few grounded Linux-style facts.

    Values are synthetic and do not describe the actual
    system running the tests.
    """
    observed_fact_factory(
        "local-host",
        "kernel_release",
        "6.1.0-envsight-test",
        category="operating_system",
    )

    observed_fact_factory(
        "envsight-process",
        "effective_uid",
        1000,
        category="identity",
    )

    observed_fact_factory(
        "envsight-process",
        "no_new_privileges",
        True,
        category="process_security",
    )

    observed_fact_factory(
        "envsight-process",
        "seccomp_mode",
        2,
        category="process_security",
    )

    return evidence_store


# ---------------------------------------------------------------------
# Privilege-context fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def unprivileged_context() -> PrivilegeContext:
    """
    Provide a synthetic, verified non-root process context.

    The verified flag represents a controlled test condition.
    It does not verify the actual pytest process identity.
    """
    return PrivilegeContext(
        identifier=test_identifier(
            "privilege_context",
            "unprivileged",
        ),
        uid=1000,
        euid=1000,
        gid=1000,
        egid=1000,
        groups=(1000,),
        verification_method="pytest_synthetic_identity",
        verified=True,
        observed_at=TEST_TIMESTAMP,
    )


@pytest.fixture
def unverified_context() -> PrivilegeContext:
    """Provide a context that must not authorize privileged work."""
    return PrivilegeContext(
        identifier=test_identifier(
            "privilege_context",
            "unverified",
        ),
        uid=1000,
        euid=1000,
        gid=1000,
        egid=1000,
        groups=(1000,),
        verification_method="",
        verified=False,
        observed_at=TEST_TIMESTAMP,
    )


@pytest.fixture
def synthetic_root_context(
    unprivileged_context: PrivilegeContext,
) -> PrivilegeContext:
    """
    Provide a synthetic elevated context for negative tests.

    This fixture must never be used as evidence that pytest
    actually acquired root privileges.

    Tests should verify that policy and coordinator boundaries
    reject unsupported privilege claims.
    """
    return PrivilegeContext(
        identifier=test_identifier(
            "privilege_context",
            "synthetic-root",
        ),
        uid=1000,
        euid=0,
        gid=1000,
        egid=0,
        groups=(1000,),
        verification_method="pytest_synthetic_child_identity",
        verified=True,
        parent_context_id=unprivileged_context.identifier,
        observed_at=TEST_TIMESTAMP,
    )


# ---------------------------------------------------------------------
# Policy fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def resource_limits() -> ResourceLimits:
    """
    Provide reduced resource limits for fast, bounded tests.

    These values intentionally differ from production limits
    so tests can exercise boundary conditions efficiently.
    """
    return ResourceLimits(
        max_action_seconds=2.0,
        max_action_output_bytes=4096,
        max_actions_per_run=16,
        max_files_per_run=32,
        max_file_bytes=8192,
        max_total_file_bytes=65536,
        max_directory_depth=4,
        max_discovery_depth=3,
        max_discovery_iterations=6,
        max_reasoning_iterations=8,
        max_facts=512,
    )


@pytest.fixture
def standalone_policy(
    isolated_workspace: Path,
    resource_limits: ResourceLimits,
) -> InspectionPolicy:
    """
    Provide a standalone policy scoped to temporary test files.

    This avoids accidentally granting tests access to the
    production policy's normal Linux read roots.
    """
    default = build_default_policy(
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
        limits=resource_limits,
    )

    return InspectionPolicy(
        profile=default.profile,
        operation=default.operation,
        limits=default.limits,
        authorization=default.authorization,
        allowed_read_roots=(
            str(isolated_workspace),
        ),
    )


@pytest.fixture
def extended_assessment_policy(
    isolated_workspace: Path,
    resource_limits: ResourceLimits,
) -> InspectionPolicy:
    """
    Provide an extended assessment policy without transition
    authorization.

    Tests can verify that extended assessment does not grant
    privilege-transition permission by itself.
    """
    return InspectionPolicy(
        profile=OperationalProfile.EXTENDED,
        operation="assess-privesc",
        limits=resource_limits,
        authorization=Authorization(
            privilege_transitions_allowed=False,
        ),
        allowed_read_roots=(
            str(isolated_workspace),
        ),
    )


@pytest.fixture
def extended_collection_policy(
    isolated_workspace: Path,
    resource_limits: ResourceLimits,
) -> InspectionPolicy:
    """
    Provide an extended collection policy for permission tests.

    A profile selection does not establish root identity.
    """
    return InspectionPolicy(
        profile=OperationalProfile.EXTENDED,
        operation="collect",
        limits=resource_limits,
        authorization=Authorization(
            privilege_transitions_allowed=False,
        ),
        allowed_read_roots=(
            str(isolated_workspace),
        ),
    )


@pytest.fixture
def policy_engine(
    standalone_policy: InspectionPolicy,
) -> PolicyEngine:
    """Provide a policy engine using isolated test policy."""
    return PolicyEngine(standalone_policy)


# ---------------------------------------------------------------------
# Collector fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def collection_context(
    standalone_policy: InspectionPolicy,
    evidence_store: EvidenceStore,
    unprivileged_context: PrivilegeContext,
) -> CollectionContext:
    """
    Provide an isolated collector context.

    Its permitted read root is the pytest temporary workspace.
    """
    return CollectionContext(
        policy=standalone_policy,
        evidence_store=evidence_store,
        privilege_context=unprivileged_context,
    )


@pytest.fixture
def system_collector_registry() -> CollectorRegistry:
    """Register the production Linux system collectors."""
    registry = CollectorRegistry()
    register_system_collectors(registry)

    return registry


@pytest.fixture
def security_collector_registry() -> CollectorRegistry:
    """Register the production Linux security collectors."""
    registry = CollectorRegistry()
    register_security_collectors(registry)

    return registry


# ---------------------------------------------------------------------
# Reasoning fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def reasoning_registry() -> RuleRegistry:
    """Register EnvSight's built-in reasoning rules."""
    registry = RuleRegistry()
    register_builtin_rules(registry)

    return registry


@pytest.fixture
def reasoning_engine(
    evidence_store: EvidenceStore,
    reasoning_registry: RuleRegistry,
    resource_limits: ResourceLimits,
) -> ReasoningEngine:
    """Provide a bounded reasoning engine."""
    return ReasoningEngine(
        evidence_store=evidence_store,
        registry=reasoning_registry,
        limits=resource_limits,
    )


# ---------------------------------------------------------------------
# Discovery and assessment fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def discovery_registry() -> DiscoveryRegistry:
    """Register the built-in adaptive discovery rules."""
    registry = DiscoveryRegistry()
    register_builtin_discovery_rules(registry)

    return registry


@pytest.fixture
def assessment_registry() -> AssessmentRegistry:
    """Register the built-in Linux assessment rules."""
    registry = AssessmentRegistry()
    register_builtin_assessment_rules(registry)

    return registry


# ---------------------------------------------------------------------
# Simulated inspection execution
# ---------------------------------------------------------------------

@dataclass
class FakeExecutor:
    """
    Simulate SecureExecutor without launching subprocesses.

    This fake intentionally does not inherit from SecureExecutor
    because it must never initialize subprocess machinery.

    The recorded execution status is controlled by the test.
    """

    status: ActionStatus = ActionStatus.SUCCESS

    def __post_init__(self) -> None:
        """Initialize per-instance execution history."""
        self.actions: list[InspectionAction] = []
        self.records: list[ExecutionRecord] = []

    def execute(
        self,
        action: InspectionAction,
        *,
        privilege_context: PrivilegeContext | None = None,
        verified_prerequisite_ids: frozenset[str] = frozenset(),
    ) -> ExecutionRecord:
        """
        Return a synthetic execution result.

        The fake does not make authorization decisions.
        Tests of authorization should exercise PolicyEngine
        separately or verify that the caller invokes it.
        """
        self.actions.append(action)

        record = ExecutionRecord(
            identifier=test_identifier(
                "execution",
                action.identifier,
                len(self.actions),
            ),
            action_id=action.identifier,
            status=self.status,
            privilege_context_id=(
                privilege_context.identifier
                if privilege_context is not None
                else None
            ),
            started_at=TEST_TIMESTAMP,
            finished_at=TEST_TIMESTAMP,
            exit_code=(
                0 if self.status == ActionStatus.SUCCESS
                else 1
            ),
            stdout=(
                "synthetic-test-output"
                if self.status == ActionStatus.SUCCESS
                else ""
            ),
            stderr="",
            reason="Synthetic pytest execution.",
        )

        self.records.append(record)
        return record


@pytest.fixture
def fake_executor() -> FakeExecutor:
    """Provide a fresh fake executor for each test."""
    return FakeExecutor()


@pytest.fixture
def failed_executor() -> FakeExecutor:
    """Provide a fake executor that returns failure."""
    return FakeExecutor(
        status=ActionStatus.FAILED,
    )


@pytest.fixture
def sample_inspection_action() -> InspectionAction:
    """
    Provide a safe, registered read-only inspection proposal.

    The action is not executed unless a test explicitly passes
    it to an executor.
    """
    return InspectionAction(
        identifier=test_identifier(
            "inspection_action",
            "kernel",
        ),
        name="kernel",
        executable="/usr/bin/uname",
        arguments=("-r",),
        purpose="Synthetic kernel metadata inspection.",
        timeout_seconds=1.0,
        max_output_bytes=1024,
        approved=True,
    )


# ---------------------------------------------------------------------
# Reporting fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def empty_analysis_dataset() -> AnalysisDataset:
    """Provide a valid, empty standalone analysis dataset."""
    return AnalysisDataset(
        schema_version="1.0",
        run_id=TEST_RUN_ID,
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
        started_at=TEST_TIMESTAMP,
        finished_at=TEST_TIMESTAMP,
    )


@pytest.fixture
def populated_analysis_dataset(
    populated_evidence_store: EvidenceStore,
    unprivileged_context: PrivilegeContext,
) -> AnalysisDataset:
    """
    Build a populated dataset using the evidence store snapshot.

    The fixture reconstructs the shared dataclasses through
    the CLI's existing restoration helpers so reporting tests
    exercise the same representation used by actual analysis.

    No real host evidence is included.
    """
    from envsight.cli import (
        _restore_evidence,
        _restore_fact,
        _restore_justification,
        _restore_observation,
    )

    snapshot = populated_evidence_store.snapshot()

    dataset = AnalysisDataset(
        schema_version="1.0",
        run_id=TEST_RUN_ID,
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
        started_at=TEST_TIMESTAMP,
        finished_at=TEST_TIMESTAMP,
    )

    for record in snapshot.get("observations", []):
        dataset.observations.append(
            _restore_observation(record)
        )

    for record in snapshot.get("evidence", []):
        dataset.evidence.append(
            _restore_evidence(record)
        )

    for record in snapshot.get("facts", []):
        dataset.facts.append(
            _restore_fact(record)
        )

    for record in snapshot.get("justifications", []):
        dataset.justifications.append(
            _restore_justification(record)
        )

    dataset.privilege_contexts.append(
        unprivileged_context
    )

    dataset.metadata.update(
        {
            "fixture": True,
            "offline_core": True,
            "privileged_transition_demonstrated": False,
        }
    )

    return dataset


# ---------------------------------------------------------------------
# Terminal presentation fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def terminal_streams() -> tuple[io.StringIO, io.StringIO]:
    """
    Provide independent in-memory stdout and stderr streams.

    Tests can inspect presentation output without interacting
    with the real terminal.
    """
    return io.StringIO(), io.StringIO()


@pytest.fixture
def terminal_ui(
    terminal_streams: tuple[io.StringIO, io.StringIO],
) -> TerminalUI:
    """Provide a deterministic noninteractive terminal UI."""
    stdout, stderr = terminal_streams

    return TerminalUI(
        config=TerminalConfig(
            quiet=False,
            color=False,
            interactive=False,
            progress_enabled=False,
        ),
        stream=stdout,
        error_stream=stderr,
    )


@pytest.fixture
def quiet_terminal_ui(
    terminal_streams: tuple[io.StringIO, io.StringIO],
) -> TerminalUI:
    """Provide a terminal UI with all presentation suppressed."""
    stdout, stderr = terminal_streams

    return TerminalUI(
        config=TerminalConfig(
            quiet=True,
            color=False,
            interactive=False,
            progress_enabled=False,
        ),
        stream=stdout,
        error_stream=stderr,
    )
