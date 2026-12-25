"""
EnvSight — Linux Evidence Collector Tests.

Tests the safety, reliability, and evidence provenance of
EnvSight's filesystem-backed collection infrastructure.

Coverage:

- Approved file reads.
- Rejection of paths outside authorized roots.
- Parent-directory traversal restrictions.
- Symlink restrictions.
- Rejection of non-regular files.
- Missing and inaccessible files.
- Per-file resource limits.
- Aggregate file-count and byte budgets.
- Sensitive filename protection.
- Evidence creation and normalization.
- Observation provenance.
- Coverage and limitation accounting.
- Collector registration.
- Collector failure isolation.
- Bounded synthetic directory structures.

Security requirements:

1. Never modify real Linux security configuration.
2. Never read real host credentials.
3. Never follow a symlink outside the test workspace.
4. Never execute operating-system inspection commands.
5. Never require root privileges.
6. Never depend on network connectivity.
7. Never rely on actual host service availability.
8. Never treat a blocked read as successful evidence.
9. Never bypass the production collection policy.
10. Never silently discard security-relevant limitations.

All filesystem tests operate under pytest's tmp_path.

Production collectors that use fixed Linux paths are
tested for registration and interface compatibility here.
Their complete host-independent behavior will be covered
through controlled integration tests.
"""

from __future__ import annotations

import os
import stat

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from envsight.collectors import (
    CollectionContext,
    CollectorRegistry,
)
from envsight.evidence import EvidenceStore
from envsight.models import (
    FailureCategory,
    OperationalProfile,
    ValidationState,
)
from envsight.policy import (
    InspectionPolicy,
    ResourceLimits,
)


# ---------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------

def make_context(
    *,
    root: Path,
    evidence_store: EvidenceStore | None = None,
    max_files: int = 32,
    max_file_bytes: int = 8192,
    max_total_bytes: int = 65536,
) -> CollectionContext:
    """
    Create a collector context restricted to one temporary root.

    The policy cannot read files outside the supplied directory.
    """
    limits = ResourceLimits(
        max_action_seconds=2.0,
        max_action_output_bytes=4096,
        max_actions_per_run=16,
        max_files_per_run=max_files,
        max_file_bytes=max_file_bytes,
        max_total_file_bytes=max_total_bytes,
        max_directory_depth=4,
        max_discovery_depth=3,
        max_discovery_iterations=6,
        max_reasoning_iterations=8,
        max_facts=512,
    )

    policy = InspectionPolicy(
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
        limits=limits,
        allowed_read_roots=(str(root),),
    )

    return CollectionContext(
        policy=policy,
        evidence_store=evidence_store or EvidenceStore(),
    )


def create_file(
    root: Path,
    relative_path: str,
    content: bytes,
) -> Path:
    """Create a synthetic regular file inside the test root."""
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def total_coverage_attempts(
    context: CollectionContext,
) -> int:
    """Sum attempted operations across collection categories."""
    return sum(
        record.attempted
        for record in context.coverage_snapshot()
    )


# ---------------------------------------------------------------------
# Approved file collection
# ---------------------------------------------------------------------

def test_approved_regular_file_can_be_read(
    isolated_workspace: Path,
) -> None:
    """An ordinary file inside an approved root should be readable."""
    path = create_file(
        isolated_workspace,
        "etc/sample.conf",
        b"feature_enabled=true\n",
    )

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is True
    assert result.content == b"feature_enabled=true\n"
    assert result.path
    assert result.failure_category == FailureCategory.NONE


def test_empty_regular_file_is_valid(
    isolated_workspace: Path,
) -> None:
    """An empty permitted file is not a permission failure."""
    path = create_file(
        isolated_workspace,
        "empty.txt",
        b"",
    )

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is True
    assert result.content == b""


def test_binary_file_is_returned_as_bytes(
    isolated_workspace: Path,
) -> None:
    """
    Collection should preserve raw bytes for later safe parsing.

    The collector infrastructure must not execute file content.
    """
    content = b"\x00\x01\x02\xff\xfe"

    path = create_file(
        isolated_workspace,
        "binary.dat",
        content,
    )

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="binary_metadata",
    )

    assert result.success is True
    assert result.content == content
    assert isinstance(result.content, bytes)


def test_repeated_approved_reads_are_accounted_for(
    isolated_workspace: Path,
) -> None:
    """Every attempted file read must consume collection budget."""
    path = create_file(
        isolated_workspace,
        "repeated.txt",
        b"sample",
    )

    context = make_context(
        root=isolated_workspace,
        max_files=4,
    )

    first = context.read_file(
        path,
        category="configuration",
    )

    second = context.read_file(
        path,
        category="configuration",
    )

    assert first.success is True
    assert second.success is True
    assert total_coverage_attempts(context) >= 2


# ---------------------------------------------------------------------
# Read-root restrictions
# ---------------------------------------------------------------------

def test_file_outside_allowed_root_is_blocked(
    isolated_workspace: Path,
    tmp_path: Path,
) -> None:
    """The collector must reject files outside approved roots."""
    outside = tmp_path / "outside.conf"
    outside.write_bytes(b"outside=true\n")

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        outside,
        category="configuration",
    )

    assert result.success is False
    assert result.content == b""


def test_parent_directory_traversal_is_blocked(
    isolated_workspace: Path,
    tmp_path: Path,
) -> None:
    """A parent traversal path must not escape the workspace."""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"synthetic-outside-data")

    path = isolated_workspace / ".." / "outside.txt"

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is False
    assert b"synthetic-outside-data" not in result.content


def test_similar_directory_prefix_does_not_grant_access(
    isolated_workspace: Path,
) -> None:
    """
    A sibling directory sharing a name prefix is not contained
    within the approved read root.
    """
    sibling = isolated_workspace.with_name(
        isolated_workspace.name + "-other"
    )
    sibling.mkdir()

    path = sibling / "sample.txt"
    path.write_bytes(b"not-authorized")

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is False
    assert result.content == b""


# ---------------------------------------------------------------------
# Symlink and special-file restrictions
# ---------------------------------------------------------------------

def test_symlink_to_outside_file_is_blocked(
    isolated_workspace: Path,
    tmp_path: Path,
) -> None:
    """A symlink must not permit reading outside approved roots."""
    outside = tmp_path / "outside-secret.txt"
    outside.write_bytes(b"synthetic-private-value")

    link = isolated_workspace / "outside-link.txt"

    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("File symlinks are unavailable.")

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        link,
        category="configuration",
    )

    assert result.success is False
    assert b"synthetic-private-value" not in result.content


def test_symlink_inside_root_is_not_silently_followed(
    isolated_workspace: Path,
) -> None:
    """
    The final file component must not be followed implicitly.

    EnvSight uses no-follow semantics to reduce symlink
    substitution risks.
    """
    target = create_file(
        isolated_workspace,
        "target.txt",
        b"synthetic-target-data",
    )

    link = isolated_workspace / "linked.txt"

    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("File symlinks are unavailable.")

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        link,
        category="configuration",
    )

    assert result.success is False


def test_directory_cannot_be_read_as_regular_file(
    isolated_workspace: Path,
) -> None:
    """Directories must not be treated as regular file content."""
    directory = isolated_workspace / "directory"
    directory.mkdir()

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        directory,
        category="configuration",
    )

    assert result.success is False


def test_fifo_is_not_read_as_regular_file(
    isolated_workspace: Path,
) -> None:
    """
    Named pipes must not block the collector indefinitely.

    This test creates a FIFO but never opens it for writing.
    """
    if not hasattr(os, "mkfifo"):
        pytest.skip("Named pipes are unavailable.")

    path = isolated_workspace / "sample.fifo"

    try:
        os.mkfifo(path)
    except (OSError, NotImplementedError):
        pytest.skip("Cannot create FIFO on this platform.")

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is False


# ---------------------------------------------------------------------
# Missing and inaccessible files
# ---------------------------------------------------------------------

def test_missing_file_is_reported(
    isolated_workspace: Path,
) -> None:
    """Missing files must not generate fabricated observations."""
    path = isolated_workspace / "missing.conf"

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is False
    assert result.content == b""


def test_permission_denied_is_handled(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Simulate permission denial independently of the test UID.

    Changing filesystem permissions alone is unreliable when
    CI happens to execute with elevated privileges.
    """
    path = create_file(
        isolated_workspace,
        "restricted.conf",
        b"synthetic-restricted-data",
    )

    original_open = os.open

    def deny_selected_file(
        file: Any,
        flags: int,
        *args: Any,
        **kwargs: Any,
    ) -> int:
        # The secure reader opens the final component relative to
        # its verified parent directory descriptor. Match that exact
        # operation rather than the legacy absolute-path open.
        if (
            os.fspath(file) == path.name
            and kwargs.get("dir_fd") is not None
        ):
            raise PermissionError(
                "Synthetic permission denial."
            )

        return original_open(
            file,
            flags,
            *args,
            **kwargs,
        )

    monkeypatch.setattr(
        os,
        "open",
        deny_selected_file,
    )

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is False
    assert result.content == b""


# ---------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------

def test_file_larger_than_budget_is_bounded(
    isolated_workspace: Path,
) -> None:
    """
    The collector must never return more than the permitted
    number of bytes for one file.
    """
    path = create_file(
        isolated_workspace,
        "large.txt",
        b"A" * 4096,
    )

    context = make_context(
        root=isolated_workspace,
        max_file_bytes=128,
    )

    result = context.read_file(
        path,
        category="configuration",
    )

    assert len(result.content) <= 128

    if result.success:
        assert result.truncated is True


def test_explicit_read_limit_is_respected(
    isolated_workspace: Path,
) -> None:
    """A caller may request a smaller per-read limit."""
    path = create_file(
        isolated_workspace,
        "bounded.txt",
        b"B" * 1000,
    )

    context = make_context(
        root=isolated_workspace,
        max_file_bytes=2048,
    )

    result = context.read_file(
        path,
        category="configuration",
        max_bytes=64,
    )

    assert len(result.content) <= 64


def test_file_count_budget_is_enforced(
    isolated_workspace: Path,
) -> None:
    """A collector cannot read unlimited files in one run."""
    paths = [
        create_file(
            isolated_workspace,
            f"file-{index}.txt",
            b"test",
        )
        for index in range(5)
    ]

    context = make_context(
        root=isolated_workspace,
        max_files=2,
    )

    results = [
        context.read_file(
            path,
            category="configuration",
        )
        for path in paths
    ]

    assert sum(result.success for result in results) <= 2
    assert any(not result.success for result in results)


def test_total_byte_budget_is_enforced(
    isolated_workspace: Path,
) -> None:
    """Aggregate collection must respect its total byte limit."""
    paths = [
        create_file(
            isolated_workspace,
            f"chunk-{index}.txt",
            b"C" * 40,
        )
        for index in range(4)
    ]

    context = make_context(
        root=isolated_workspace,
        max_file_bytes=64,
        max_total_bytes=80,
    )

    results = [
        context.read_file(
            path,
            category="configuration",
        )
        for path in paths
    ]

    assert sum(
        len(result.content)
        for result in results
    ) <= 80


def test_zero_explicit_read_limit_cannot_bypass_policy(
    isolated_workspace: Path,
) -> None:
    """A zero-byte request must not return file content."""
    path = create_file(
        isolated_workspace,
        "nonempty.txt",
        b"not-empty",
    )

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
        max_bytes=0,
    )

    assert result.content == b""


# ---------------------------------------------------------------------
# Sensitive-file handling
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "filename",
    [
        "id_rsa",
        "id_ed25519",
        "private.key",
        "credentials",
    ],
)
def test_sensitive_filenames_are_protected_by_default(
    isolated_workspace: Path,
    filename: str,
) -> None:
    """
    Sensitive-looking files must not be read by ordinary
    collection without an explicit policy exception.
    """
    path = create_file(
        isolated_workspace,
        filename,
        b"synthetic-secret-value",
    )

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is False
    assert b"synthetic-secret-value" not in result.content


# ---------------------------------------------------------------------
# Observation provenance and normalization
# ---------------------------------------------------------------------

def test_add_observation_creates_grounded_evidence(
    collection_context: CollectionContext,
    evidence_store: EvidenceStore,
) -> None:
    """
    Adding an observation must create normalized evidence
    and an observed fact in the shared store.
    """
    observation = collection_context.add_observation(
        collector="pytest_collector",
        category="test",
        subject="synthetic-host",
        attribute="test_attribute",
        value="test-value",
        source_type="test_fixture",
        locator="fixture://synthetic-host",
    )

    assert observation.subject == "synthetic-host"
    assert observation.attribute == "test_attribute"

    snapshot = evidence_store.snapshot()

    assert snapshot["observations"]
    assert snapshot["evidence"]
    assert snapshot["facts"]


def test_observation_preserves_source_provenance(
    collection_context: CollectionContext,
) -> None:
    """Observation provenance must identify its source."""
    observation = collection_context.add_observation(
        collector="synthetic_collector",
        category="security",
        subject="synthetic-host",
        attribute="setting",
        value=True,
        source_type="test_fixture",
        locator="fixture://security-setting",
    )

    assert observation.source.collector == (
        "synthetic_collector"
    )
    assert observation.source.source_type == "test_fixture"
    assert observation.source.locator == (
        "fixture://security-setting"
    )


def test_observation_validation_is_preserved(
    collection_context: CollectionContext,
) -> None:
    """The collection layer must not upgrade validation states."""
    observation = collection_context.add_observation(
        collector="synthetic_collector",
        category="security",
        subject="synthetic-host",
        attribute="unverified_setting",
        value="unknown",
        source_type="test_fixture",
        locator="fixture://unverified",
        validation=ValidationState.UNVERIFIED,
    )

    assert observation.validation == ValidationState.UNVERIFIED


def test_distinct_observations_preserve_distinct_values(
    collection_context: CollectionContext,
    evidence_store: EvidenceStore,
) -> None:
    """Different evidence values must not be silently merged."""
    collection_context.add_observation(
        collector="synthetic_collector",
        category="security",
        subject="synthetic-host",
        attribute="security_mode",
        value="enabled",
        source_type="test_fixture",
        locator="fixture://first",
    )

    collection_context.add_observation(
        collector="synthetic_collector",
        category="security",
        subject="synthetic-host",
        attribute="security_mode",
        value="disabled",
        source_type="test_fixture",
        locator="fixture://second",
    )

    facts = evidence_store.find_facts(
        "synthetic-host",
        "security_mode",
    )

    values = {fact.value for fact in facts}

    assert "enabled" in values
    assert "disabled" in values


# ---------------------------------------------------------------------
# Coverage and limitation accounting
# ---------------------------------------------------------------------

def test_successful_read_updates_coverage(
    isolated_workspace: Path,
) -> None:
    """Successful file collection must be reflected in coverage."""
    path = create_file(
        isolated_workspace,
        "coverage.txt",
        b"sample",
    )

    context = make_context(root=isolated_workspace)

    result = context.read_file(
        path,
        category="configuration",
    )

    assert result.success is True

    coverage = context.coverage_snapshot()

    assert any(
        record.category == "configuration"
        and record.successful >= 1
        for record in coverage
    )


def test_failed_read_is_not_counted_as_success(
    isolated_workspace: Path,
) -> None:
    """Missing evidence must not inflate successful collection."""
    context = make_context(root=isolated_workspace)

    result = context.read_file(
        isolated_workspace / "missing.txt",
        category="configuration",
    )

    assert result.success is False

    coverage = context.coverage_snapshot()

    assert not any(
        record.category == "configuration"
        and record.successful > 0
        for record in coverage
    )


def test_explicit_limitation_is_recorded(
    collection_context: CollectionContext,
) -> None:
    """Collectors must be able to record missing coverage."""
    collection_context.record_limitation(
        category="security",
        description="Synthetic source unavailable",
        reason="Test-controlled permission restriction",
    )

    limitations = collection_context.limitations_snapshot()

    assert any(
        item.category == "security"
        and "Synthetic source unavailable"
        in item.description
        for item in limitations
    )


def test_coverage_snapshot_is_available_for_empty_context(
    collection_context: CollectionContext,
) -> None:
    """An empty context must support safe coverage inspection."""
    coverage = collection_context.coverage_snapshot()
    limitations = collection_context.limitations_snapshot()

    assert isinstance(coverage, tuple)
    assert isinstance(limitations, tuple)


# ---------------------------------------------------------------------
# Collector registration
# ---------------------------------------------------------------------

def test_system_collectors_register(
    system_collector_registry: CollectorRegistry,
) -> None:
    """Built-in system collectors must register successfully."""
    names = system_collector_registry.names()

    assert names
    assert len(names) == len(set(names))


def test_security_collectors_register(
    security_collector_registry: CollectorRegistry,
) -> None:
    """Built-in security collectors must register successfully."""
    names = security_collector_registry.names()

    assert names
    assert len(names) == len(set(names))


def test_combined_collectors_have_unique_names() -> None:
    """System and security collectors must coexist in one registry."""
    from envsight.linux_system import (
        register_system_collectors,
    )
    from envsight.linux_security import (
        register_security_collectors,
    )

    registry = CollectorRegistry()

    register_system_collectors(registry)
    register_security_collectors(registry)

    names = registry.names()

    assert len(names) == len(set(names))
    assert len(names) >= 2


# ---------------------------------------------------------------------
# Controlled collector execution
# ---------------------------------------------------------------------

@dataclass
class SyntheticCollector:
    """Minimal collector that creates one synthetic observation."""

    name: str = "synthetic_collector"
    category: str = "synthetic"

    def collect(
        self,
        context: CollectionContext,
    ) -> None:
        """Add one harmless observation."""
        context.add_observation(
            collector=self.name,
            category=self.category,
            subject="synthetic-host",
            attribute="collector_executed",
            value=True,
            source_type="test_fixture",
            locator="fixture://synthetic-collector",
        )


@dataclass
class FailingCollector:
    """Collector that simulates an inaccessible evidence source."""

    name: str = "failing_collector"
    category: str = "synthetic_failure"

    def collect(
        self,
        context: CollectionContext,
    ) -> None:
        """Simulate a restricted environment."""
        raise PermissionError(
            "Synthetic collector permission failure."
        )


def test_synthetic_collector_produces_evidence(
    collection_context: CollectionContext,
    evidence_store: EvidenceStore,
) -> None:
    """The registry must execute a registered safe collector."""
    registry = CollectorRegistry()
    registry.register(SyntheticCollector())

    registry.run_all(collection_context)

    facts = evidence_store.find_facts(
        "synthetic-host",
        "collector_executed",
    )

    assert any(fact.value is True for fact in facts)


def test_collector_failure_does_not_prevent_later_collection(
    collection_context: CollectionContext,
    evidence_store: EvidenceStore,
) -> None:
    """
    A failed collector should not prevent an independent
    collector from contributing valid evidence.
    """
    registry = CollectorRegistry()

    registry.register(FailingCollector())
    registry.register(SyntheticCollector())

    try:
        registry.run_all(collection_context)
    except PermissionError:
        pytest.fail(
            "Collector failure escaped the registry."
        )

    facts = evidence_store.find_facts(
        "synthetic-host",
        "collector_executed",
    )

    assert any(fact.value is True for fact in facts)


def test_failed_collector_does_not_create_false_fact(
    collection_context: CollectionContext,
    evidence_store: EvidenceStore,
) -> None:
    """A collector failure must not fabricate successful evidence."""
    registry = CollectorRegistry()
    registry.register(FailingCollector())

    try:
        registry.run_all(collection_context)
    except PermissionError:
        pytest.fail(
            "Collector failure escaped the registry."
        )

    facts = evidence_store.find_facts(
        "synthetic-host",
        "collector_executed",
    )

    assert facts == ()


# ---------------------------------------------------------------------
# Bounded synthetic directory structure
# ---------------------------------------------------------------------

def test_synthetic_directory_tree_is_isolated(
    sample_directory_tree: Path,
    isolated_workspace: Path,
) -> None:
    """The test directory tree must remain within its workspace."""
    assert sample_directory_tree.is_dir()
    assert sample_directory_tree.is_relative_to(
        isolated_workspace
    )


def test_directory_tree_contains_only_regular_test_files(
    sample_directory_tree: Path,
) -> None:
    """The synthetic tree must not contain special device files."""
    files = [
        path
        for path in sample_directory_tree.rglob("*")
        if path.is_file()
    ]

    assert files

    for path in files:
        metadata = path.lstat()
        assert stat.S_ISREG(metadata.st_mode)


def test_synthetic_directory_files_respect_read_policy(
    sample_directory_tree: Path,
    isolated_workspace: Path,
) -> None:
    """Every synthetic regular file should be inside the read root."""
    context = make_context(
        root=isolated_workspace,
    )

    for path in sample_directory_tree.rglob("*"):
        if not path.is_file():
            continue

        result = context.read_file(
            path,
            category="synthetic_tree",
        )

        assert result.success is True


# ---------------------------------------------------------------------
# Trusted Linux metadata aliases — regression coverage
# ---------------------------------------------------------------------
#
# These tests use synthetic files only. The production reader will use
# a fixed, internal allowlist; tests replace that allowlist with exact
# synthetic alias/target pairs to exercise the same safety rules.
#
# Until the secure-reader implementation is updated, tests for permitted
# aliases are expected to fail. Do not weaken the existing symlink tests.


def _allow_synthetic_alias(
    monkeypatch: pytest.MonkeyPatch,
    alias: Path,
) -> None:
    """Register one exact symlink and its current literal link target."""
    import envsight.collectors as collector_module

    monkeypatch.setattr(
        collector_module,
        "_TRUSTED_SYMLINK_TARGETS",
        {str(alias): os.readlink(alias)},
    )


def test_unapproved_parent_symlink_remains_blocked(
    isolated_workspace: Path,
) -> None:
    """A generic directory symlink must never become implicitly trusted."""
    target = create_file(
        isolated_workspace, "real/metadata.txt", b"synthetic-metadata"
    )
    alias_dir = isolated_workspace / "alias"
    alias_dir.symlink_to(target.parent, target_is_directory=True)

    context = make_context(root=isolated_workspace)
    result = context.read_file(alias_dir / target.name, category="configuration")

    assert result.success is False
    assert result.content == b""


def test_exactly_approved_file_alias_can_be_read(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicitly trusted file alias may expose bounded metadata."""
    target = create_file(
        isolated_workspace, "usr/lib/os-release", b"ID=synthetic\\n"
    )
    alias = isolated_workspace / "etc/os-release"
    alias.parent.mkdir(parents=True, exist_ok=True)
    alias.symlink_to(target)

    _allow_synthetic_alias(monkeypatch, alias)
    context = make_context(root=isolated_workspace)
    result = context.read_file(alias, category="operating_system")

    assert result.success is True
    assert result.content == b"ID=synthetic\\n"


def test_exactly_approved_parent_alias_can_be_read(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An approved directory alias may lead to an approved regular file."""
    target = create_file(
        isolated_workspace, "devices/virtual/net/lo/operstate", b"up\\n"
    )
    alias = isolated_workspace / "class/net/lo"
    alias.parent.mkdir(parents=True, exist_ok=True)
    alias.symlink_to(target.parent, target_is_directory=True)

    _allow_synthetic_alias(monkeypatch, alias)
    context = make_context(root=isolated_workspace)
    result = context.read_file(alias / "operstate", category="network")

    assert result.success is True
    assert result.content == b"up\\n"


def test_approved_alias_does_not_authorize_different_target(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing an approved link must invalidate the approval."""
    original = create_file(
        isolated_workspace, "approved/metadata.txt", b"approved"
    )
    other = create_file(
        isolated_workspace, "other/metadata.txt", b"not-approved"
    )
    alias = isolated_workspace / "metadata"
    alias.symlink_to(original)
    _allow_synthetic_alias(monkeypatch, alias)

    alias.unlink()
    alias.symlink_to(other)

    result = make_context(root=isolated_workspace).read_file(
        alias, category="configuration"
    )
    assert result.success is False
    assert result.content == b""


def test_approved_alias_cannot_escape_read_roots(
    isolated_workspace: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a listed alias cannot authorize an out-of-root destination."""
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"synthetic-outside-secret")
    alias = isolated_workspace / "metadata"
    alias.symlink_to(outside)
    _allow_synthetic_alias(monkeypatch, alias)

    result = make_context(root=isolated_workspace).read_file(
        alias, category="configuration"
    )
    assert result.success is False
    assert b"synthetic-outside-secret" not in result.content


def test_approved_alias_cannot_bypass_sensitive_filename_filter(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resolved destination must be checked for sensitive names."""
    secret = create_file(
        isolated_workspace, "private/id_rsa", b"synthetic-private-key"
    )
    alias = isolated_workspace / "metadata"
    alias.symlink_to(secret)
    _allow_synthetic_alias(monkeypatch, alias)

    result = make_context(root=isolated_workspace).read_file(
        alias, category="configuration"
    )
    assert result.success is False
    assert result.content == b""


def test_approved_alias_still_respects_byte_limit(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trusted aliases must not increase the configured read budget."""
    target = create_file(
        isolated_workspace, "real/metadata", b"M" * 100
    )
    alias = isolated_workspace / "metadata"
    alias.symlink_to(target)
    _allow_synthetic_alias(monkeypatch, alias)

    context = make_context(root=isolated_workspace, max_file_bytes=16)
    result = context.read_file(alias, category="configuration")

    assert result.success is True
    assert len(result.content) == 16
    assert result.truncated is True
    assert context.statistics.total_bytes_read == 16


def test_unapproved_nested_symlink_stays_blocked(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Approving one link must not approve another link later in the path."""
    target = create_file(
        isolated_workspace, "real/metadata", b"nested-target"
    )
    second = isolated_workspace / "second"
    second.symlink_to(target.parent, target_is_directory=True)
    first = isolated_workspace / "first"
    first.symlink_to(second, target_is_directory=True)
    _allow_synthetic_alias(monkeypatch, first)

    result = make_context(root=isolated_workspace).read_file(
        first / "metadata", category="configuration"
    )
    assert result.success is False
    assert result.content == b""

# ---------------------------------------------------------------------
# Process enumeration boundary regression tests
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    ("visible_count", "expected_bounded"),
    [
        (255, False),
        (256, False),
        (257, True),
        (300, True),
    ],
)
def test_process_enumeration_limit_is_reported_only_when_exceeded(
    isolated_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    visible_count: int,
    expected_bounded: bool,
) -> None:
    """A full 256-process sample is not proof of omitted processes."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    import envsight.linux_system as linux_system

    # Reverse listing order verifies that selection remains sorted by PID.
    entries = [
        SimpleNamespace(name=str(pid))
        for pid in range(visible_count, 0, -1)
    ]
    entries.extend(
        (SimpleNamespace(name="self"), SimpleNamespace(name="net"))
    )

    @contextmanager
    def fake_scandir(path: str):
        assert path == "/proc"
        yield iter(entries)

    inspected: list[int] = []

    def fake_read_text(
        context: CollectionContext,
        path: str,
        *,
        category: str,
        limit: int = 16384,
    ) -> str:
        assert category == "processes"
        assert limit == 256
        assert path.startswith("/proc/") and path.endswith("/comm")
        inspected.append(int(path.split("/")[2]))
        return "synthetic-process\n"

    # Avoid real /proc reads, while retaining the real limitation recorder.
    monkeypatch.setattr(linux_system.os, "scandir", fake_scandir)
    monkeypatch.setattr(linux_system, "_read_text", fake_read_text)
    monkeypatch.setattr(linux_system, "_record", lambda *args, **kwargs: None)

    context = make_context(root=isolated_workspace)
    linux_system.ProcessCollector().collect(context)

    assert inspected == list(range(1, min(visible_count, 256) + 1))
    assert len(inspected) <= linux_system.MAX_PROCESSES

    bounded = [
        limitation
        for limitation in context.limitations_snapshot()
        if limitation.description == "Process enumeration bounded"
    ]
    assert bool(bounded) is expected_bounded
    if expected_bounded:
        assert len(bounded) == 1
        assert "were excluded" in bounded[0].reason
