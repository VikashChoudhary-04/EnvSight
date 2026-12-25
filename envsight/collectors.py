"""
EnvSight — Shared Evidence Collection Framework.

Read-only evidence collection with bounded, descriptor-relative filesystem
access. Arbitrary symlinks are denied; reviewed Linux metadata aliases may
be resolved only through an exact, internal allowlist.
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
    CoverageLimitation, CoverageRecord, EvidenceSource, FailureCategory,
    Observation, PrivilegeContext, ValidationState, stable_identifier,
)
from .policy import InspectionPolicy, is_path_within_roots

_SENSITIVE_FILENAMES = frozenset({
    "shadow", "gshadow", "sudoers", "id_rsa", "id_dsa", "id_ecdsa",
    "id_ed25519", ".netrc", ".pgpass", ".my.cnf", "credentials",
    "secrets", "private.key",
})
_SENSITIVE_SUFFIXES = (".pem", ".key", ".p12", ".pfx")

# Exact, reviewed Linux aliases. Values are the literal link texts expected
# from readlink(2), not unchecked realpath results. The sysfs interface
# aliases are handled separately because their names are enumerated.
_TRUSTED_SYMLINK_TARGETS: dict[str, str] = {
    "/etc/os-release": "../usr/lib/os-release",
    "/proc/mounts": "self/mounts",
    "/proc/net": "self/net",
    "/proc/self": "SELF_PID",  # procfs resolves this to the current process.
}
_MAX_SYMLINK_HOPS = 8


def _sensitive(name: str) -> bool:
    name = name.lower()
    return (name in _SENSITIVE_FILENAMES
            or name.endswith(_SENSITIVE_SUFFIXES)
            or name.startswith(".env"))


def _approved_link(link_path: str, target: str) -> bool:
    expected = _TRUSTED_SYMLINK_TARGETS.get(link_path)
    if expected is not None:
        if expected == "SELF_PID":
            return link_path == "/proc/self" and target == str(os.getpid())
        return target == expected

    # sysfs class-network aliases are reviewed only when their targets
    # point to a matching network device within the sysfs devices tree.
    prefix = "/sys/class/net/"
    if not link_path.startswith(prefix):
        return False
    interface = link_path[len(prefix):]
    if not interface or "/" in interface or interface in (".", ".."):
        return False
    if not all(c.isalnum() or c in "_.:@+-" for c in interface):
        return False
    if not target.startswith("../../devices/"):
        return False
    if target.startswith("/") or "//" in target:
        return False
    # Restrict to device-specific net/<interface> suffixes.
    parts = target.split("/")
    return (
        len(parts) >= 5
        and parts[:2] == ["..", ".."]
        and parts[2] == "devices"
        and parts[-2:] == ["net", interface]
        and all(part not in ("", ".", "..") for part in parts[2:])
    )


def _trusted_request(path: str) -> bool:
    """Restrict production symlink exceptions to reviewed metadata reads."""
    if path in {
        "/etc/os-release", "/proc/mounts", "/proc/self/status",
        "/proc/net/route", "/proc/net/if_inet6",
    }:
        return True
    if path.startswith("/sys/class/net/") and path.endswith("/operstate"):
        parts = path.split("/")
        return len(parts) == 6 and bool(parts[4]) and parts[5] == "operstate"
    # Synthetic allowlist tests are explicitly injected by monkeypatch.
    return any(
        path == alias or path.startswith(alias + "/")
        for alias in _TRUSTED_SYMLINK_TARGETS
        if alias not in {"/etc/os-release", "/proc/mounts", "/proc/net", "/proc/self"}
    )


def _open_checked_file(
    path: str,
    roots: tuple[str, ...],
    allow_sensitive: bool,
) -> int:
    """Open a regular file without ever following an unchecked symlink.

    Every directory component is opened relative to the previous verified
    directory descriptor with O_NOFOLLOW. Symlinks are expanded only when
    their exact path and literal link text are approved. The expansion is
    bounded, and the target is walked again from the root descriptor.
    """
    required = ("O_NOFOLLOW", "O_DIRECTORY")
    if not all(hasattr(os, flag) for flag in required):
        raise PermissionError(errno.EPERM, "Safe descriptor traversal unavailable")

    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    file_flags = os.O_RDONLY | os.O_NOFOLLOW
    for flag in ("O_CLOEXEC", "O_NONBLOCK"):
        directory_flags |= getattr(os, flag, 0)
        file_flags |= getattr(os, flag, 0)

    components = list(Path(path).parts[1:])
    if not components:
        raise PermissionError(errno.EPERM, "A regular file path is required")

    # Maintain the lexical path represented by the current descriptor.
    # An approved symlink is expanded and the traversal restarts from /.
    current_parts: list[str] = []
    hops = 0
    fd = os.open("/", directory_flags)
    try:
        while components:
            component = components.pop(0)
            if component in ("", ".", "..") or _sensitive(component) and not allow_sensitive:
                raise PermissionError(errno.EPERM, "Sensitive or unsafe path component")
            candidate_parts = current_parts + [component]
            candidate = "/" + "/".join(candidate_parts)
            last = not components
            flags = file_flags if last else directory_flags
            try:
                next_fd = os.open(component, flags, dir_fd=fd)
            except OSError as error:
                # ELOOP is the normal Linux response to O_NOFOLLOW on a
                # final symlink; ENOTDIR may occur for directory aliases.
                if error.errno not in (errno.ELOOP, errno.ENOTDIR):
                    raise
                try:
                    link_stat = os.stat(component, dir_fd=fd, follow_symlinks=False)
                except OSError:
                    raise error
                if not stat.S_ISLNK(link_stat.st_mode):
                    raise error
                target = os.readlink(component, dir_fd=fd)
                if not _trusted_request(path) or not _approved_link(candidate, target):
                    raise PermissionError(errno.EPERM, "An unapproved symlink was encountered")
                hops += 1
                if hops > _MAX_SYMLINK_HOPS:
                    raise PermissionError(errno.EPERM, "Symlink resolution limit exceeded")

                if os.path.isabs(target):
                    expanded = target
                else:
                    expanded = os.path.normpath(
                        "/" + "/".join(current_parts + [target])
                    )
                if not os.path.isabs(expanded):
                    raise PermissionError(errno.EPERM, "Unsafe symlink destination")
                # Do not use realpath here: that would follow unchecked links.
                if not is_path_within_roots(expanded, roots, resolve_symlinks=False):
                    raise PermissionError(errno.EPERM, "Symlink destination outside approved roots")
                components = list(Path(expanded).parts[1:]) + components
                current_parts = []
                os.close(fd)
                fd = os.open("/", directory_flags)
                continue

            if last:
                try:
                    metadata = os.fstat(next_fd)
                    if not stat.S_ISREG(metadata.st_mode):
                        raise PermissionError(errno.EPERM, "The target is not a regular file")
                    if not is_path_within_roots(candidate, roots, resolve_symlinks=False):
                        raise PermissionError(errno.EPERM, "File outside approved roots")
                    return next_fd
                except BaseException:
                    os.close(next_fd)
                    raise
            os.close(fd)
            fd = next_fd
            current_parts.append(component)
        raise PermissionError(errno.EPERM, "Invalid file path")
    finally:
        os.close(fd)


@dataclass(frozen=True, slots=True)
class FileReadResult:
    """Result of one bounded filesystem read."""
    path: str
    success: bool
    content: bytes = b""
    failure_category: FailureCategory = FailureCategory.NONE
    reason: str = ""
    truncated: bool = False


@dataclass(slots=True)
class CollectionStatistics:
    """Shared per-run filesystem inspection counters."""
    files_attempted: int = 0
    files_successful: int = 0
    files_blocked: int = 0
    files_failed: int = 0
    total_bytes_read: int = 0


@dataclass(slots=True)
class CollectorCoverage:
    """Coverage counters for one collection category."""
    category: str
    attempted: int = 0
    successful: int = 0
    skipped: int = 0
    blocked: int = 0
    failed: int = 0
    limitations: list[str] = field(default_factory=list)

    def snapshot(self) -> CoverageRecord:
        return CoverageRecord(
            category=self.category, attempted=self.attempted,
            successful=self.successful, skipped=self.skipped,
            blocked=self.blocked, failed=self.failed,
            limitations=tuple(self.limitations),
        )


class Collector(Protocol):
    name: str
    category: str

    def collect(self, context: "CollectionContext") -> None:
        ...


class CollectionContext:
    """Shared bounded collection context for trusted collectors."""

    def __init__(
        self, *, policy: InspectionPolicy, evidence_store: EvidenceStore,
        privilege_context: PrivilegeContext | None = None,
    ) -> None:
        self.policy = policy
        self.evidence_store = evidence_store
        self.privilege_context = privilege_context
        self.statistics = CollectionStatistics()
        self._lock = threading.RLock()
        self._coverage: dict[str, CollectorCoverage] = {}
        self._limitations: dict[str, CoverageLimitation] = {}

    def coverage_for(self, category: str) -> CollectorCoverage:
        if not isinstance(category, str) or not category.strip():
            raise ValueError("Collection category must be nonempty.")
        with self._lock:
            if category not in self._coverage:
                self._coverage[category] = CollectorCoverage(category=category)
            return self._coverage[category]

    def record_limitation(
        self, *, category: str, description: str, reason: str,
    ) -> CoverageLimitation:
        identifier = stable_identifier(
            "coverage_limitation", category, description, reason,
        )
        limitation = CoverageLimitation(
            identifier=identifier, category=category,
            description=description, reason=reason,
            privilege_context_id=(
                self.privilege_context.identifier
                if self.privilege_context is not None else None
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
        self, *, path: str, category: str, failure: FailureCategory,
        reason: str, blocked: bool,
    ) -> FileReadResult:
        with self._lock:
            coverage = self.coverage_for(category)
            if blocked:
                self.statistics.files_blocked += 1
                coverage.blocked += 1
            else:
                self.statistics.files_failed += 1
                coverage.failed += 1
            self.record_limitation(
                category=category, description=f"Unable to inspect {path}",
                reason=reason,
            )
        return FileReadResult(
            path=path, success=False, failure_category=failure, reason=reason,
        )

    def read_file(
        self, path: str | os.PathLike[str], *, category: str,
        max_bytes: int | None = None, allow_sensitive: bool = False,
    ) -> FileReadResult:
        """Read a bounded regular file using descriptor-relative traversal."""
        if not isinstance(path, (str, os.PathLike)):
            return self._record_file_failure(
                path=str(path), category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Only absolute filesystem paths are allowed.",
                blocked=True,
            )
        try:
            filesystem_path = os.fspath(path)
        except (TypeError, ValueError, OSError):
            filesystem_path = None
        if not isinstance(filesystem_path, str) or not os.path.isabs(filesystem_path):
            return self._record_file_failure(
                path=str(path), category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Only absolute filesystem paths are allowed.",
                blocked=True,
            )
        path = filesystem_path
        limits = self.policy.limits
        if max_bytes is None:
            requested_limit = limits.max_file_bytes
        elif type(max_bytes) is not int or max_bytes <= 0:
            return self._record_file_failure(
                path=path, category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="The explicit file read limit must be a positive integer.",
                blocked=True,
            )
        else:
            requested_limit = min(max_bytes, limits.max_file_bytes)
        normalized_path = os.path.normpath(path)
        if ".." in Path(path).parts:
            return self._record_file_failure(
                path=path, category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Parent-directory traversal is prohibited.",
                blocked=True,
            )
        if not is_path_within_roots(
            normalized_path, self.policy.allowed_read_roots,
            resolve_symlinks=False,
        ):
            return self._record_file_failure(
                path=path, category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Path is outside approved inspection roots.",
                blocked=True,
            )
        if not allow_sensitive and any(
            _sensitive(part) for part in Path(normalized_path).parts[1:]
        ):
            return self._record_file_failure(
                path=path, category=category,
                failure=FailureCategory.POLICY_RESTRICTED,
                reason="Potentially sensitive file is excluded.",
                blocked=True,
            )

        with self._lock:
            coverage = self.coverage_for(category)
            if self.statistics.files_attempted >= limits.max_files_per_run:
                return self._record_file_failure(
                    path=path, category=category,
                    failure=FailureCategory.RESOURCE_LIMIT,
                    reason="The file inspection budget is exhausted.",
                    blocked=True,
                )
            remaining = limits.max_total_file_bytes - self.statistics.total_bytes_read
            if remaining <= 0:
                return self._record_file_failure(
                    path=path, category=category,
                    failure=FailureCategory.RESOURCE_LIMIT,
                    reason="The total file byte budget is exhausted.",
                    blocked=True,
                )
            self.statistics.files_attempted += 1
            coverage.attempted += 1
            read_limit = min(requested_limit, remaining)
            try:
                descriptor = _open_checked_file(
                    normalized_path, self.policy.allowed_read_roots,
                    allow_sensitive,
                )
                try:
                    content = os.read(descriptor, read_limit + 1)
                finally:
                    os.close(descriptor)
            except PermissionError:
                return self._record_file_failure(
                    path=path, category=category,
                    failure=FailureCategory.PERMISSION_DENIED,
                    reason="Filesystem access was denied.", blocked=True,
                )
            except FileNotFoundError:
                return self._record_file_failure(
                    path=path, category=category,
                    failure=FailureCategory.UNKNOWN,
                    reason="The requested file does not exist.", blocked=False,
                )
            except OSError as error:
                failure = (
                    FailureCategory.PERMISSION_DENIED
                    if error.errno in (errno.EACCES, errno.EPERM)
                    else FailureCategory.UNKNOWN
                )
                return self._record_file_failure(
                    path=path, category=category, failure=failure,
                    reason="The operating system could not read the requested file.",
                    blocked=failure == FailureCategory.PERMISSION_DENIED,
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
                path=normalized_path, success=True,
                content=content, truncated=truncated,
            )

    def add_observation(
        self, *, collector: str, category: str, subject: str,
        attribute: str, value: object, source_type: str, locator: str,
        validation: ValidationState = ValidationState.UNVERIFIED,
        action_id: str | None = None,
    ) -> Observation:
        source = EvidenceSource(
            source_type=source_type, locator=locator, collector=collector,
            action_id=action_id,
            privilege_context_id=(
                self.privilege_context.identifier
                if self.privilege_context is not None else None
            ),
        )
        observation = self.evidence_store.add_observation(
            category=category, subject=subject, attribute=attribute,
            value=value, source=source, validation=validation,
        )
        evidence = self.evidence_store.normalize_observation(
            observation.identifier
        )
        self.evidence_store.add_observed_fact(evidence.identifier)
        return observation

    def coverage_snapshot(self) -> tuple[CoverageRecord, ...]:
        with self._lock:
            return tuple(
                self._coverage[name].snapshot() for name in sorted(self._coverage)
            )

    def limitations_snapshot(self) -> tuple[CoverageLimitation, ...]:
        with self._lock:
            return tuple(
                self._limitations[identifier]
                for identifier in sorted(self._limitations)
            )


class CollectorRegistry:
    """Explicit registry of trusted collector implementations."""

    def __init__(self) -> None:
        self._collectors: dict[str, Collector] = {}

    def register(self, collector: Collector) -> None:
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
        return tuple(sorted(self._collectors))

    def run_all(self, context: CollectionContext) -> None:
        for name in self.names():
            collector = self._collectors[name]
            try:
                collector.collect(context)
            except Exception:
                coverage = context.coverage_for(collector.category)
                coverage.failed += 1
                context.record_limitation(
                    category=collector.category,
                    description=f"Collector {name} did not complete",
                    reason="An unexpected collection error occurred.",
                )
