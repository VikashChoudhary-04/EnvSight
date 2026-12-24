
"""
EnvSight — Shared Evidence Collection Framework.

This module provides the common infrastructure used by Linux
environment collectors.

Responsibilities:

- Register trusted collector implementations.
- Run collectors with a shared security policy.
- Read approved filesystem evidence with strict size limits.
- Avoid following symbolic links during sensitive file reads.
- Track collection attempts, successes, and limitations.
- Normalize collected information through the evidence store.
- Preserve source and privilege-context provenance.
- Keep individual collection failures from stopping the run.
- Enforce shared per-run file and byte budgets.

Security principles:

1. Collected evidence is data, never executable instructions.
2. Filesystem paths must be checked against approved roots.
3. Symbolic links must not bypass filesystem boundaries.
4. Regular files are opened without following the final symlink.
5. Files are inspected using bounded reads.
6. Sensitive files should be excluded before collection.
7. Unexpected filesystem failures must be recorded.
8. Collection does not imply that evidence is verified.
9. Collectors must not modify inspected files.
10. Collector registration must originate from trusted code.

This module does not perform privilege escalation, execute
arbitrary shell commands, or generate final reports.
"""

from __future__ import annotations

import errno
import os
import stat
import threading

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .evidence import EvidenceStore
from .models import (
    CoverageLimitation,
    CoverageRecord,
    EvidenceSource,
    FailureCategory,
    Observation,
    PrivilegeContext,
    ValidationState,
    stable_identifier,
)
from .policy import InspectionPolicy, is_path_within_roots


# Common filenames that should not be inspected by generic
# filesystem collectors because they frequently contain secrets.
#
# This is defense in depth, not a complete sensitive-file detector.
# Specialized collectors must use additional allowlists.
_SENSITIVE_FILENAMES = frozenset(
    {
        "shadow",
        "gshadow",
        "sudoers",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        ".netrc",
        ".pgpass",
        ".my.cnf",
        "credentials",
        "secrets",
        "private.key",
    }
)

_SENSITIVE_SUFFIXES = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
)


@dataclass(frozen=True, slots=True)
class FileReadResult:
    """
    Represent the result of one bounded filesystem read.

    Content is kept in memory and is not automatically inserted
    into the evidence store.

    A collector must extract only the relevant, sanitized
    information before creating observations.
    """

    path: str
    success: bool
    content: bytes = b""
    failure_category: FailureCategory = FailureCategory.NONE
    reason: str = ""
    truncated: bool = False


@dataclass(slots=True)
class CollectionStatistics:
    """
    Track shared filesystem inspection budgets.

    The counters apply to one CollectionContext instance.
    They must not be reset by individual collectors.
    """

    files_attempted: int = 0
    files_successful: int = 0
    files_blocked: int = 0
    files_failed: int = 0
    total_bytes_read: int = 0


@dataclass(slots=True)
class CollectorCoverage:
    """
    Maintain coverage counters for one collection category.

    The final coverage record distinguishes unavailable evidence
    from evidence that was successfully inspected.
    """

    category: str
    attempted: int = 0
    successful: int = 0
    skipped: int = 0
    blocked: int = 0
    failed: int = 0
    limitations: list[str] = field(default_factory=list)

    def snapshot(self) -> CoverageRecord:
        """Return an immutable representation of current coverage."""
        return CoverageRecord(
            category=self.category,
            attempted=self.attempted,
            successful=self.successful,
            skipped=self.skipped,
            blocked=self.blocked,
            failed=self.failed,
            limitations=tuple(self.limitations),
        )


class Collector(Protocol):
    """
    Define the interface implemented by trusted collectors.

    A collector receives the shared context and submits structured
    observations through that context.

    Collectors must handle expected missing-file and
    permission-related conditions without terminating the run.
    """

    name: str
    category: str

    def collect(self, context: "CollectionContext") -> None:
        """Collect evidence using the supplied shared context."""
        ...


class CollectionContext:
    """
    Provide bounded filesystem access and evidence submission.

    A context owns the shared collection budgets for one run.

    The same context should be passed to all collectors so
    separate collectors cannot independently reset limits.
    """

    def __init__(
        self,
        *,
        policy: InspectionPolicy,
        evidence_store: EvidenceStore,
        privilege_context: PrivilegeContext | None = None,
    ) -> None:
        """Initialize the collection context."""
        self.policy = policy
        self.evidence_store = evidence_store
        self.privilege_context = privilege_context

        self.statistics = CollectionStatistics()

        self._lock = threading.RLock()

        self._coverage: dict[str, CollectorCoverage] = {}
        self._limitations: dict[str, CoverageLimitation] = {}

    def coverage_for(self, category: str) -> CollectorCoverage:
        """
        Return the coverage tracker for a collection category.

        The tracker is shared by collectors using that category.
        """
        if not isinstance(category, str) or not category.strip():
            raise ValueError("Collection category must be nonempty.")

        with self._lock:
            if category not in self._coverage:
                self._coverage[category] = CollectorCoverage(
                    category=category
                )

            return self._coverage[category]

    def record_limitation(
        self,
        *,
        category: str,
        description: str,
        reason: str,
    ) -> CoverageLimitation:
        """
        Record a collection visibility limitation.

        Duplicate limitations are deduplicated by their logical
        identity to avoid repeated report entries.
        """
        identifier = stable_identifier(
            "coverage_limitation",
            category,
            description,
            reason,
        )

        limitation = CoverageLimitation(
            identifier=identifier,
            category=category,
            description=description,
            reason=reason,
            privilege_context_id=(
                self.privilege_context.identifier
                if self.privilege_context is not None
                else None
            ),
        )

        with self._lock:
            self._limitations[identifier] = limitation

            coverage = self.coverage_for(category)

            message = f"{description}: {reason}"

            if message not in coverage.limitations:
                coverage.limitations.append(message)

        return limitation

    def _record_file_failure(
        self,
        *,
        path: str,
        category: str,
        failure: FailureCategory,
        reason: str,
        blocked: bool,
    ) -> FileReadResult:
        """
        Record an unsuccessful file read without raising.

        Expected filesystem restrictions should not interrupt
        unrelated collection work.
        """
        with self._lock:
            coverage = self.coverage_for(category)

            if blocked:
                self.statistics.files_blocked += 1
                coverage.blocked += 1
            else:
                self.statistics.files_failed += 1
                coverage.failed += 1

            self.record_limitation(
                category=category,
                description=f"Unable to inspect {path}",
                reason=reason,
            )

        return FileReadResult(
            path=path,
            success=False,
            failure_category=failure,
            reason=reason,
        )

    def read_file(
        self,
        path: str | os.PathLike[str],
        *,
        category: str,
        max_bytes: int | None = None,
        allow_sensitive: bool = False,
    ) -> FileReadResult:
        """
        Read one regular file under the configured security policy.

        Both absolute string paths and pathlib.Path objects are
        accepted. Relative paths and bytes paths are rejected.

        The function checks approved roots, rejects sensitive
        filenames by default, and enforces shared byte budgets.

        Invalid explicit read limits are rejected with a
        structured blocked result, without opening the file.

        Files are opened using O_NOFOLLOW where available.
        On Linux, this prevents following a symlink in the final
        path component.

        Every existing parent directory is also checked for
        symlinks. This reduces common traversal risks but does
        not provide a complete defense against concurrent
        directory replacement.

        Collectors must use trusted, narrowly scoped paths.
        """
        # Normalize accepted filesystem path representations before
        # performing any path validation or file operations.
        #
        # os.fspath() converts pathlib.Path objects to strings without
        # resolving symlinks or modifying the filesystem.
        if not isinstance(path, (str, os.PathLike)):
            return self._record_file_failure(
                path=str(path),
                category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Only absolute filesystem paths are allowed.",
                blocked=True,
            )

        try:
            filesystem_path = os.fspath(path)
        except (TypeError, ValueError, OSError):
            return self._record_file_failure(
                path=str(path),
                category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Only absolute filesystem paths are allowed.",
                blocked=True,
            )

        if (
            not isinstance(filesystem_path, str)
            or not os.path.isabs(filesystem_path)
        ):
            return self._record_file_failure(
                path=str(path),
                category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Only absolute filesystem paths are allowed.",
                blocked=True,
            )

        # From this point onward, use the normalized string
        # representation consistently in results and diagnostics.
        path = filesystem_path

        limits = self.policy.limits

        if max_bytes is None:
            requested_limit = limits.max_file_bytes
        elif (
            not isinstance(max_bytes, int)
            or isinstance(max_bytes, bool)
            or max_bytes <= 0
        ):
            return self._record_file_failure(
                path=path,
                category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason=(
                    "The explicit file read limit must be "
                    "a positive integer."
                ),
                blocked=True,
            )
        else:
            requested_limit = min(max_bytes, limits.max_file_bytes)

        normalized_path = os.path.normpath(path)

        # Reject explicit parent traversal even if normalization
        # would eventually place the path inside an allowed root.
        if ".." in Path(path).parts:
            return self._record_file_failure(
                path=path,
                category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Parent-directory traversal is prohibited.",
                blocked=True,
            )

        if not is_path_within_roots(
            normalized_path,
            self.policy.allowed_read_roots,
        ):
            return self._record_file_failure(
                path=path,
                category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Path is outside approved inspection roots.",
                blocked=True,
            )

        filename = Path(normalized_path).name.lower()

        if not allow_sensitive:
            if (
                filename in _SENSITIVE_FILENAMES
                or filename.endswith(_SENSITIVE_SUFFIXES)
                or filename.startswith(".env")
            ):
                return self._record_file_failure(
                    path=path,
                    category=category,
                    failure=FailureCategory.POLICY_RESTRICTED,
                    reason="Potentially sensitive file is excluded.",
                    blocked=True,
                )

        # Serialize budget reservation and file access through
        # the shared context lock. This prevents concurrent
        # collectors from exceeding the same byte budget.
        with self._lock:
            coverage = self.coverage_for(category)

            if self.statistics.files_attempted >= limits.max_files_per_run:
                return self._record_file_failure(
                    path=path,
                    category=category,
                    failure=FailureCategory.RESOURCE_LIMIT,
                    reason="The file inspection budget is exhausted.",
                    blocked=True,
                )

            remaining_total = (
                limits.max_total_file_bytes
                - self.statistics.total_bytes_read
            )

            if remaining_total <= 0:
                return self._record_file_failure(
                    path=path,
                    category=category,
                    failure=FailureCategory.RESOURCE_LIMIT,
                    reason="The total file byte budget is exhausted.",
                    blocked=True,
                )

            self.statistics.files_attempted += 1
            coverage.attempted += 1

            read_limit = min(requested_limit, remaining_total)

            try:
                # Refuse symbolic links in parent components.
                # This is not an atomic protection against
                # concurrent filesystem modifications.
                current = Path("/")

                for component in Path(normalized_path).parts[1:-1]:
                    current = current / component

                    if current.is_symlink():
                        return self._record_file_failure(
                            path=path,
                            category=category,
                            failure=FailureCategory.POLICY_RESTRICTED,
                            reason="A parent directory is a symlink.",
                            blocked=True,
                        )

                flags = os.O_RDONLY

                if hasattr(os, "O_CLOEXEC"):
                    flags |= os.O_CLOEXEC

                if hasattr(os, "O_NONBLOCK"):
                    flags |= os.O_NONBLOCK

                if hasattr(os, "O_NOFOLLOW"):
                    flags |= os.O_NOFOLLOW
                else:
                    # Linux is the primary platform, where
                    # O_NOFOLLOW should normally be available.
                    return self._record_file_failure(
                        path=path,
                        category=category,
                        failure=FailureCategory.POLICY_RESTRICTED,
                        reason="Safe no-follow file opening is unavailable.",
                        blocked=True,
                    )

                descriptor = os.open(normalized_path, flags)

                try:
                    file_stat = os.fstat(descriptor)

                    if not stat.S_ISREG(file_stat.st_mode):
                        return self._record_file_failure(
                            path=path,
                            category=category,
                            failure=FailureCategory.POLICY_RESTRICTED,
                            reason="The target is not a regular file.",
                            blocked=True,
                        )

                    # Read one additional byte to determine whether
                    # the configured per-file limit was reached.
                    content = os.read(descriptor, read_limit + 1)

                finally:
                    os.close(descriptor)

            except PermissionError:
                return self._record_file_failure(
                    path=path,
                    category=category,
                    failure=FailureCategory.PERMISSION_DENIED,
                    reason="Filesystem access was denied.",
                    blocked=True,
                )

            except FileNotFoundError:
                return self._record_file_failure(
                    path=path,
                    category=category,
                    failure=FailureCategory.UNKNOWN,
                    reason="The requested file does not exist.",
                    blocked=False,
                )

            except OSError as error:
                failure = (
                    FailureCategory.PERMISSION_DENIED
                    if error.errno in (errno.EACCES, errno.EPERM)
                    else FailureCategory.UNKNOWN
                )

                return self._record_file_failure(
                    path=path,
                    category=category,
                    failure=failure,
                    reason=(
                        "The operating system could not read "
                        "the requested file."
                    ),
                    blocked=(
                        failure == FailureCategory.PERMISSION_DENIED
                    ),
                )

            truncated = len(content) > read_limit

            if truncated:
                content = content[:read_limit]

            self.statistics.total_bytes_read += len(content)
            self.statistics.files_successful += 1
            coverage.successful += 1

            if truncated:
                self.record_limitation(
                    category=category,
                    description=f"Partial inspection of {path}",
                    reason="File content exceeded the read budget.",
                )

            return FileReadResult(
                path=normalized_path,
                success=True,
                content=content,
                truncated=truncated,
            )

    def add_observation(
        self,
        *,
        collector: str,
        category: str,
        subject: str,
        attribute: str,
        value: object,
        source_type: str,
        locator: str,
        validation: ValidationState = ValidationState.UNVERIFIED,
        action_id: str | None = None,
    ) -> Observation:
        """
        Submit a sanitized observation to the evidence store.

        The collector is responsible for extracting relevant
        values rather than submitting entire configuration files,
        environment variable dumps, or credential material.

        This method does not automatically mark observations
        as verified.
        """
        source = EvidenceSource(
            source_type=source_type,
            locator=locator,
            collector=collector,
            action_id=action_id,
            privilege_context_id=(
                self.privilege_context.identifier
                if self.privilege_context is not None
                else None
            ),
        )

        observation = self.evidence_store.add_observation(
            category=category,
            subject=subject,
            attribute=attribute,
            value=value,
            source=source,
            validation=validation,
        )

        evidence = self.evidence_store.normalize_observation(
            observation.identifier
        )

        self.evidence_store.add_observed_fact(
            evidence.identifier
        )

        return observation

    def coverage_snapshot(self) -> tuple[CoverageRecord, ...]:
        """Return immutable coverage records in stable order."""
        with self._lock:
            return tuple(
                self._coverage[name].snapshot()
                for name in sorted(self._coverage)
            )

    def limitations_snapshot(
        self,
    ) -> tuple[CoverageLimitation, ...]:
        """Return recorded visibility limitations in stable order."""
        with self._lock:
            return tuple(
                self._limitations[identifier]
                for identifier in sorted(self._limitations)
            )


class CollectorRegistry:
    """
    Maintain an explicit registry of trusted collectors.

    Registration occurs through application code, not through
    environment evidence or automatically discovered plugins.

    This prevents untrusted files from supplying executable
    collector implementations.
    """

    def __init__(self) -> None:
        """Initialize an empty collector registry."""
        self._collectors: dict[str, Collector] = {}

    def register(self, collector: Collector) -> None:
        """
        Register a collector with a unique nonempty name.

        The application must register only trusted implementations.
        """
        name = getattr(collector, "name", None)
        category = getattr(collector, "category", None)
        collect = getattr(collector, "collect", None)

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Collector name must be nonempty.")

        if not isinstance(category, str) or not category.strip():
            raise ValueError("Collector category must be nonempty.")

        if not callable(collect):
            raise TypeError("Collector must implement collect().")

        if name in self._collectors:
            raise ValueError(f"Duplicate collector name: {name}")

        self._collectors[name] = collector

    def names(self) -> tuple[str, ...]:
        """Return registered collector names in stable order."""
        return tuple(sorted(self._collectors))

    def run_all(self, context: CollectionContext) -> None:
        """
        Run registered collectors in deterministic order.

        A failure in one collector is recorded as a coverage
        limitation rather than terminating unrelated collectors.

        The exception message is deliberately not persisted,
        because arbitrary exceptions can contain sensitive
        filesystem paths or other environmental data.
        """
        for name in self.names():
            collector = self._collectors[name]

            try:
                collector.collect(context)

            except Exception:
                coverage = context.coverage_for(
                    collector.category
                )

                coverage.failed += 1

                context.record_limitation(
                    category=collector.category,
                    description=(
                        f"Collector {name} did not complete"
                    ),
                    reason=(
                        "An unexpected collection error occurred."
                    ),
                )
