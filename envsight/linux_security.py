"""
EnvSight — Linux Security Evidence Collectors.

This module collects local Linux security metadata for subsequent
correlation, assessment, and reporting.

Collection areas:

- Kernel security configuration and hardening indicators.
- AppArmor, SELinux, and Yama visibility.
- Current process capability masks and NoNewPrivs.
- Seccomp and process identity restrictions.
- Selected system executable ownership and permission metadata.
- SUID and SGID indicators on explicitly selected executables.
- Sudo configuration file metadata without reading its contents.
- Selected writable-directory and mount security indicators.
- Linux security module configuration, where available.

Security principles:

1. Do not execute shell commands or privilege-escalation methods.
2. Do not read passwords, private keys, or sudoers contents.
3. Do not recursively scan arbitrary filesystem trees.
4. Inspect only predetermined, reviewed paths.
5. Do not follow symlinks when inspecting sensitive file metadata.
6. Bound all reads and enumerations.
7. Distinguish missing data from confirmed absence.
8. Never infer exploitability from a single configuration value.
9. Preserve evidence provenance and visibility limitations.
10. Use the shared CollectionContext for bounded file reads.

Security metadata is descriptive. A SUID bit, a capability mask,
or a configuration setting does not by itself demonstrate a
vulnerability or a successful privilege transition.

The later assessment subsystem must validate prerequisites,
consider mitigating controls, and distinguish observed facts
from potential opportunities.
"""

from __future__ import annotations

import os
import re
import stat

from dataclasses import dataclass

from .collectors import CollectionContext, CollectorRegistry
from .models import ValidationState


# Limit inspection to specific, reviewed executable paths.
#
# These paths are not discovered from user-controlled evidence.
# Missing files are normal across different distributions.
#
# Metadata collection does not execute any of these programs.
REVIEWED_EXECUTABLES: tuple[str, ...] = (
    "/usr/bin/sudo",
    "/usr/bin/su",
    "/usr/bin/passwd",
    "/usr/bin/chsh",
    "/usr/bin/chfn",
    "/usr/bin/newgrp",
    "/usr/bin/mount",
    "/usr/bin/umount",
    "/usr/bin/pkexec",
    "/usr/bin/crontab",
    "/bin/su",
    "/bin/mount",
    "/bin/umount",
)


# Inspect only predictable configuration and runtime files.
# Do not read /etc/sudoers or files under /etc/sudoers.d.
KERNEL_SECURITY_FILES: tuple[
    tuple[str, str], ...
] = (
    (
        "/proc/sys/kernel/randomize_va_space",
        "address_space_randomization",
    ),
    (
        "/proc/sys/kernel/yama/ptrace_scope",
        "ptrace_scope",
    ),
    (
        "/proc/sys/kernel/kptr_restrict",
        "kernel_pointer_restriction",
    ),
    (
        "/proc/sys/kernel/dmesg_restrict",
        "kernel_log_restriction",
    ),
    (
        "/proc/sys/kernel/unprivileged_bpf_disabled",
        "unprivileged_bpf_restriction",
    ),
    (
        "/proc/sys/kernel/perf_event_paranoid",
        "performance_event_restriction",
    ),
    (
        "/proc/sys/fs/protected_hardlinks",
        "protected_hardlinks",
    ),
    (
        "/proc/sys/fs/protected_symlinks",
        "protected_symlinks",
    ),
    (
        "/proc/sys/fs/protected_fifos",
        "protected_fifos",
    ),
    (
        "/proc/sys/fs/protected_regular",
        "protected_regular_files",
    ),
)


MAX_SECURITY_FILE_BYTES = 8192
MAX_SECURITY_VALUE_LENGTH = 256
MAX_SUDO_DIRECTORY_ENTRIES = 128

# This module intentionally avoids generic environment-variable
# inspection and broad configuration-file parsing.
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.@+-]+$")


def _observe(
    context: CollectionContext,
    *,
    collector: str,
    category: str,
    subject: str,
    attribute: str,
    value: object,
    locator: str,
    source_type: str = "file",
) -> None:
    """
    Submit an extracted security observation.

    Values are recorded as unverified observations until
    appropriate independent validation is performed.
    """
    context.add_observation(
        collector=collector,
        category=category,
        subject=subject,
        attribute=attribute,
        value=value,
        source_type=source_type,
        locator=locator,
        validation=ValidationState.UNVERIFIED,
    )


def _read_security_text(
    context: CollectionContext,
    path: str,
    *,
    category: str,
    limit: int = MAX_SECURITY_FILE_BYTES,
) -> str | None:
    """
    Read a reviewed security metadata file.

    Partial data is not parsed, because truncated configuration
    values could lead to misleading conclusions.
    """
    result = context.read_file(
        path,
        category=category,
        max_bytes=limit,
    )

    if not result.success:
        return None

    if result.truncated:
        context.record_limitation(
            category=category,
            description=f"Incomplete security metadata: {path}",
            reason="The inspected value exceeded its read limit.",
        )
        return None

    text = result.content.decode(
        "utf-8",
        errors="replace",
    )

    # Exclude terminal-control characters and retain only
    # ordinary printable metadata.
    cleaned = "".join(
        character
        for character in text
        if character.isprintable() or character in "\n\t"
    )

    return cleaned


def _read_integer(
    context: CollectionContext,
    path: str,
    *,
    category: str,
) -> int | None:
    """
    Parse a single signed integer from a kernel metadata file.

    Invalid or unexpected content is not interpreted as a
    security setting.
    """
    text = _read_security_text(
        context,
        path,
        category=category,
        limit=128,
    )

    if text is None:
        return None

    value = text.strip()

    if not re.fullmatch(r"-?\d{1,12}", value):
        context.record_limitation(
            category=category,
            description=f"Unrecognized security value: {path}",
            reason="The file did not contain a supported integer.",
        )
        return None

    return int(value)


def _record_file_metadata(
    context: CollectionContext,
    *,
    collector: str,
    category: str,
    path: str,
    subject: str,
) -> bool:
    """
    Inspect metadata for one reviewed filesystem path.

    os.lstat is used rather than os.stat to avoid following
    the final symbolic link.

    A symlink is reported as a symlink, not as the target's
    permission metadata.

    This helper is not a general-purpose filesystem scanner.
    It should only be called with trusted, predetermined paths.

    Metadata inspection remains subject to filesystem races;
    results must not be used as an authorization decision.
    """
    try:
        metadata = os.lstat(path)

    except FileNotFoundError:
        # Absence is normal for optional executables and
        # distribution-specific configuration files.
        return False

    except PermissionError:
        context.record_limitation(
            category=category,
            description=f"Metadata unavailable: {path}",
            reason="Permission to inspect metadata was denied.",
        )
        return False

    except OSError:
        context.record_limitation(
            category=category,
            description=f"Metadata unavailable: {path}",
            reason="The filesystem metadata query failed.",
        )
        return False

    mode = metadata.st_mode

    if stat.S_ISLNK(mode):
        file_type = "symbolic_link"
    elif stat.S_ISREG(mode):
        file_type = "regular_file"
    elif stat.S_ISDIR(mode):
        file_type = "directory"
    else:
        file_type = "other"

    values: dict[str, object] = {
        "file_type": file_type,
        "owner_uid": metadata.st_uid,
        "owner_gid": metadata.st_gid,
        "permission_mode": format(stat.S_IMODE(mode), "04o"),
    }

    if stat.S_ISREG(mode):
        values.update(
            {
                "setuid": bool(mode & stat.S_ISUID),
                "setgid": bool(mode & stat.S_ISGID),
                "world_writable": bool(mode & stat.S_IWOTH),
                "group_writable": bool(mode & stat.S_IWGRP),
            }
        )

        # Capture filesystem identity from the same metadata snapshot
        # as ownership and permissions. Restrict this observation to
        # reviewed executables; it is correlation evidence only.
        if subject.startswith("executable:"):
            values["filesystem_identity"] = (
                f"{metadata.st_dev}:{metadata.st_ino}"
            )

    elif stat.S_ISDIR(mode):
        values.update(
            {
                "world_writable": bool(mode & stat.S_IWOTH),
                "sticky_bit": bool(mode & stat.S_ISVTX),
            }
        )

    for attribute, value in values.items():
        _observe(
            context,
            collector=collector,
            category=category,
            subject=subject,
            attribute=attribute,
            value=value,
            locator=path,
            source_type="filesystem_metadata",
        )

    return True


@dataclass(frozen=True, slots=True)
class KernelSecurityCollector:
    """
    Collect selected kernel hardening configuration values.

    The collector reports observed values rather than
    declaring configurations secure or insecure.
    """

    name: str = "linux_kernel_security"
    category: str = "kernel_security"

    def collect(self, context: CollectionContext) -> None:
        """Inspect reviewed kernel security settings."""
        for path, attribute in KERNEL_SECURITY_FILES:
            value = _read_integer(
                context,
                path,
                category=self.category,
            )

            if value is None:
                continue

            _observe(
                context,
                collector=self.name,
                category=self.category,
                subject="local-host",
                attribute=attribute,
                value=value,
                locator=path,
                source_type="procfs",
            )


@dataclass(frozen=True, slots=True)
class ProcessSecurityCollector:
    """
    Inspect the current process's Linux security state.

    The collector reads only /proc/self/status and does not
    enumerate other processes' security credentials.
    """

    name: str = "linux_process_security"
    category: str = "process_security"

    def collect(self, context: CollectionContext) -> None:
        """Collect capability and process restriction metadata."""
        path = "/proc/self/status"

        text = _read_security_text(
            context,
            path,
            category=self.category,
            limit=16384,
        )

        if text is None:
            return

        fields = {
            "NoNewPrivs": "no_new_privileges",
            "Seccomp": "seccomp_mode",
            "Seccomp_filters": "seccomp_filter_count",
            "CapInh": "capabilities_inheritable",
            "CapPrm": "capabilities_permitted",
            "CapEff": "capabilities_effective",
            "CapBnd": "capabilities_bounding",
            "CapAmb": "capabilities_ambient",
        }

        capability_fields = {
            "CapInh",
            "CapPrm",
            "CapEff",
            "CapBnd",
            "CapAmb",
        }

        for line in text.splitlines():
            if ":" not in line:
                continue

            key, raw_value = line.split(":", 1)

            if key not in fields:
                continue

            value = raw_value.strip()

            if key in capability_fields:
                if not re.fullmatch(
                    r"[0-9A-Fa-f]{1,32}",
                    value,
                ):
                    continue

                normalized_value: object = value.lower()

            else:
                if not re.fullmatch(r"\d{1,12}", value):
                    continue

                normalized_value = int(value)

            _observe(
                context,
                collector=self.name,
                category=self.category,
                subject="envsight-process",
                attribute=fields[key],
                value=normalized_value,
                locator=path,
                source_type="procfs",
            )

        # These values describe EnvSight's current process.
        # They do not prove the identity or capabilities of
        # an independently launched privileged subprocess.


@dataclass(frozen=True, slots=True)
class LinuxSecurityModuleCollector:
    """
    Inspect selected Linux security module indicators.

    A missing configuration file does not prove that a
    security module is disabled.
    """

    name: str = "linux_security_modules"
    category: str = "security_modules"

    def collect(self, context: CollectionContext) -> None:
        """Collect LSM, AppArmor, and SELinux visibility data."""
        active_modules = self._collect_active_modules(context)
        self._collect_apparmor(context)
        self._collect_selinux(context, active_modules=active_modules)

    def _collect_active_modules(
        self,
        context: CollectionContext,
    ) -> frozenset[str] | None:
        """Return the complete, validated kernel LSM list, if readable."""
        path = "/sys/kernel/security/lsm"

        text = _read_security_text(
            context,
            path,
            category=self.category,
            limit=1024,
        )

        if text is None:
            return None

        # Do not treat a partially parsed or malformed list as
        # evidence that a module is absent.
        modules = [item.strip() for item in text.strip().split(",")]
        if not modules or any(
            not item or not _SAFE_IDENTIFIER.fullmatch(item)
            for item in modules
        ):
            context.record_limitation(
                category=self.category,
                description="Unrecognized active Linux security module list",
                reason="The kernel LSM list was empty or malformed.",
            )
            return None

        _observe(
            context,
            collector=self.name,
            category=self.category,
            subject="local-host",
            attribute="active_linux_security_modules",
            value=modules,
            locator=path,
            source_type="securityfs",
        )

        return frozenset(modules)

    def _collect_apparmor(
        self,
        context: CollectionContext,
    ) -> None:
        """Inspect AppArmor's kernel-level enablement indicator."""
        path = "/sys/module/apparmor/parameters/enabled"

        text = _read_security_text(
            context,
            path,
            category=self.category,
            limit=64,
        )

        if text is None:
            return

        value = text.strip().upper()

        if value not in {"Y", "N"}:
            return

        _observe(
            context,
            collector=self.name,
            category=self.category,
            subject="local-host",
            attribute="apparmor_enabled",
            value=(value == "Y"),
            locator=path,
            source_type="sysfs",
        )

    def _collect_selinux(
        self,
        context: CollectionContext,
        *,
        active_modules: frozenset[str] | None,
    ) -> None:
        """Inspect SELinux only when kernel LSM evidence permits it."""
        if active_modules is not None:
            _observe(
                context,
                collector=self.name,
                category=self.category,
                subject="local-host",
                attribute="selinux_active",
                value=("selinux" in active_modules),
                locator="/sys/kernel/security/lsm",
                source_type="securityfs",
            )

            if "selinux" not in active_modules:
                # A complete kernel-reported LSM list establishes
                # non-activation. The absent selinuxfs interface is
                # expected and is not a failed collection attempt.
                return

        # Unknown LSM state must not be mistaken for SELinux absence.
        # Continue inspecting the enforcement interface as before.
        path = "/sys/fs/selinux/enforce"

        value = _read_integer(
            context,
            path,
            category=self.category,
        )

        if value not in (0, 1):
            return

        _observe(
            context,
            collector=self.name,
            category=self.category,
            subject="local-host",
            attribute="selinux_enforcing",
            value=(value == 1),
            locator=path,
            source_type="selinuxfs",
        )


@dataclass(frozen=True, slots=True)
class ExecutablePermissionCollector:
    """
    Inspect permissions of selected security-relevant executables.

    This is a targeted metadata inspection, not a recursive
    SUID/SGID search across the host.
    """

    name: str = "linux_executable_permissions"
    category: str = "executable_permissions"

    def collect(self, context: CollectionContext) -> None:
        """Collect ownership and mode metadata for reviewed paths."""
        seen: set[str] = set()

        for path in REVIEWED_EXECUTABLES:
            if path in seen:
                continue

            seen.add(path)

            _record_file_metadata(
                context,
                collector=self.name,
                category=self.category,
                path=path,
                subject=f"executable:{path}",
            )


@dataclass(frozen=True, slots=True)
class SudoMetadataCollector:
    """
    Collect sudo installation and configuration metadata.

    Sudo policy contents are deliberately excluded.

    The collector does not run sudo, request credentials,
    or attempt to obtain elevated permissions.
    """

    name: str = "linux_sudo_metadata"
    category: str = "sudo"

    def collect(self, context: CollectionContext) -> None:
        """Inspect selected sudo configuration metadata."""
        paths = (
            "/usr/bin/sudo",
            "/etc/sudoers",
            "/etc/sudoers.d",
        )

        for path in paths:
            _record_file_metadata(
                context,
                collector=self.name,
                category=self.category,
                path=path,
                subject=f"sudo-path:{path}",
            )

        # Directory listing is intentionally limited to the
        # number of entries, not their names or contents.
        #
        # File names in sudoers.d can contain organization-
        # specific information and are not needed for this
        # general-purpose metadata collector.
        directory = "/etc/sudoers.d"

        try:
            with os.scandir(directory) as entries:
                count = 0
                bounded = False

                for _entry in entries:
                    count += 1

                    if count > MAX_SUDO_DIRECTORY_ENTRIES:
                        bounded = True
                        break

        except FileNotFoundError:
            return

        except PermissionError:
            context.record_limitation(
                category=self.category,
                description="Sudo policy directory unavailable",
                reason="Directory enumeration was denied.",
            )
            return

        except OSError:
            context.record_limitation(
                category=self.category,
                description="Sudo policy directory unavailable",
                reason="Directory enumeration failed.",
            )
            return

        if bounded:
            context.record_limitation(
                category=self.category,
                description="Sudo policy enumeration bounded",
                reason="The directory exceeded the entry limit.",
            )
        else:
            _observe(
                context,
                collector=self.name,
                category=self.category,
                subject="sudo-configuration",
                attribute="sudoers_dropin_entry_count",
                value=count,
                locator=directory,
                source_type="directory_metadata",
            )


@dataclass(frozen=True, slots=True)
class DirectorySecurityCollector:
    """
    Inspect selected shared-directory permission metadata.

    Writable directories are not automatically vulnerabilities.
    Their security impact depends on ownership, access controls,
    consumers, and whether sensitive operations trust their
    contents.
    """

    name: str = "linux_directory_security"
    category: str = "directory_security"

    def collect(self, context: CollectionContext) -> None:
        """Inspect common temporary and runtime directories."""
        paths = (
            "/tmp",
            "/var/tmp",
            "/run",
            "/var/log",
            "/etc",
            "/usr/local/bin",
        )

        for path in paths:
            _record_file_metadata(
                context,
                collector=self.name,
                category=self.category,
                path=path,
                subject=f"directory:{path}",
            )


def register_security_collectors(
    registry: CollectorRegistry,
) -> None:
    """
    Register all trusted Linux security collectors.

    Registration is explicit. No plugins or executable code
    are loaded from the environment being inspected.
    """
    registry.register(KernelSecurityCollector())
    registry.register(ProcessSecurityCollector())
    registry.register(LinuxSecurityModuleCollector())
    registry.register(ExecutablePermissionCollector())
    registry.register(SudoMetadataCollector())
    registry.register(DirectorySecurityCollector())
