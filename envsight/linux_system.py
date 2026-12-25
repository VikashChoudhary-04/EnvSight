"""
EnvSight — Linux System Information Collectors.

This module implements trusted, read-only Linux system collectors.

Collection areas:

- Operating system and kernel metadata.
- Host identity and execution identity.
- CPU and memory characteristics.
- Process identifiers and process names.
- Network interfaces, addresses, and routing metadata.
- Mounted filesystem metadata.
- Locally configured systemd service names.

The collectors use the shared CollectionContext for bounded
filesystem reads, evidence submission, and coverage tracking.

Security and privacy principles:

1. Do not execute shell commands.
2. Do not read process environment variables or command lines.
3. Do not collect passwords, tokens, or private keys.
4. Do not read process memory or file descriptors.
5. Do not follow discovered paths into arbitrary directories.
6. Limit the number of enumerated objects.
7. Record useful metadata instead of entire raw files.
8. Treat missing information as a coverage limitation.
9. Never assume that collected metadata proves a vulnerability.
10. Avoid network requests and DNS resolution.

The collectors operate using the permissions already available
to the EnvSight process. They do not attempt privilege escalation.

The Linux security and privilege-assessment subsystems will
provide additional specialized inspection capabilities.
"""

from __future__ import annotations

import os
import re
import socket
import stat
import struct

from dataclasses import dataclass
from pathlib import Path

from .collectors import CollectionContext, CollectorRegistry
from .models import ValidationState


# These limits supplement the shared per-run resource policy.
#
# They prevent one collector from enumerating an excessive number
# of processes, interfaces, mounts, or service definitions.
MAX_PROCESSES = 256
MAX_INTERFACES = 64
MAX_MOUNTS = 256
MAX_SERVICES = 256
MAX_CPU_LINES = 512

# Only predictable identifier characters are accepted in names
# obtained from filesystem listings.
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.:@+-]+$")


def _decode_text(data: bytes) -> str:
    """
    Decode bounded Linux metadata without raising on bad UTF-8.

    Control characters are excluded from extracted values to
    avoid propagating terminal escape sequences into evidence.
    """
    text = data.decode("utf-8", errors="replace")

    return "".join(
        character
        for character in text
        if character.isprintable() or character in "\n\t"
    )


def _record(
    context: CollectionContext,
    *,
    collector: str,
    category: str,
    subject: str,
    attribute: str,
    value: object,
    locator: str,
    source_type: str = "procfs",
) -> None:
    """
    Submit one extracted system observation.

    Collection is not independent verification of the
    interpretation or security significance of a value.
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


def _read_text(
    context: CollectionContext,
    path: str,
    *,
    category: str,
    limit: int = 16384,
) -> str | None:
    """
    Read a small, approved metadata file through the shared
    collection policy.

    A truncated result is not parsed because a partial record
    could produce misleading conclusions.
    """
    result = context.read_file(
        path,
        category=category,
        max_bytes=limit,
    )

    if not result.success or result.truncated:
        if result.truncated:
            context.record_limitation(
                category=category,
                description=f"Incomplete metadata from {path}",
                reason="The file exceeded its inspection limit.",
            )
        return None

    return _decode_text(result.content)


def _parse_key_values(
    text: str,
    *,
    separator: str = "=",
) -> dict[str, str]:
    """
    Parse simple key-value metadata.

    This parser is intentionally not a shell interpreter.
    Quotes are removed only when they enclose the complete
    value; variable expansion and command substitution are
    never performed.
    """
    result: dict[str, str] = {}

    for line in text.splitlines():
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        if separator not in line:
            continue

        key, value = line.split(separator, 1)
        key = key.strip()
        value = value.strip()

        if not re.fullmatch(r"[A-Za-z0-9_]+", key):
            continue

        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in ("'", '"')
        ):
            value = value[1:-1]

        # Preserve only short printable metadata values.
        if len(value) <= 512:
            result[key] = value

    return result


@dataclass(frozen=True, slots=True)
class OperatingSystemCollector:
    """Collect operating system, kernel, and hostname metadata."""

    name: str = "linux_operating_system"
    category: str = "operating_system"

    def collect(self, context: CollectionContext) -> None:
        """Inspect the running Linux operating system."""
        try:
            kernel = os.uname()

            values = {
                "kernel_name": kernel.sysname,
                "kernel_release": kernel.release,
                "kernel_version": kernel.version[:256],
                "architecture": kernel.machine,
            }

            for attribute, value in values.items():
                _record(
                    context,
                    collector=self.name,
                    category=self.category,
                    subject="local-host",
                    attribute=attribute,
                    value=value,
                    locator="os.uname",
                    source_type="runtime",
                )

        except OSError:
            context.record_limitation(
                category=self.category,
                description="Kernel metadata unavailable",
                reason="The operating system query failed.",
            )

        # The hostname is local metadata. No DNS lookup is used.
        try:
            hostname = socket.gethostname()

            if hostname and len(hostname) <= 255:
                _record(
                    context,
                    collector=self.name,
                    category=self.category,
                    subject="local-host",
                    attribute="hostname",
                    value=hostname,
                    locator="socket.gethostname",
                    source_type="runtime",
                )

        except OSError:
            context.record_limitation(
                category=self.category,
                description="Hostname unavailable",
                reason="The local hostname query failed.",
            )

        text = _read_text(
            context,
            "/etc/os-release",
            category=self.category,
            limit=8192,
        )

        if text is None:
            return

        values = _parse_key_values(text)

        # Do not indiscriminately store arbitrary configuration
        # keys or the entire operating system release file.
        allowed_fields = {
            "ID": "distribution_id",
            "ID_LIKE": "distribution_family",
            "NAME": "distribution_name",
            "PRETTY_NAME": "distribution_pretty_name",
            "VERSION_ID": "distribution_version",
            "VERSION_CODENAME": "distribution_codename",
        }

        for key, attribute in allowed_fields.items():
            value = values.get(key)

            if value:
                _record(
                    context,
                    collector=self.name,
                    category=self.category,
                    subject="local-host",
                    attribute=attribute,
                    value=value,
                    locator="/etc/os-release",
                    source_type="file",
                )


@dataclass(frozen=True, slots=True)
class IdentityCollector:
    """Collect the current process's numerical identity."""

    name: str = "linux_identity"
    category: str = "identity"

    def collect(self, context: CollectionContext) -> None:
        """
        Inspect the current process identity without reading
        password databases or performing network-backed lookups.
        """
        identity_values = {
            "uid": os.getuid(),
            "effective_uid": os.geteuid(),
            "gid": os.getgid(),
            "effective_gid": os.getegid(),
            "supplementary_groups": sorted(os.getgroups()),
        }

        for attribute, value in identity_values.items():
            _record(
                context,
                collector=self.name,
                category=self.category,
                subject="envsight-process",
                attribute=attribute,
                value=value,
                locator="os.identity",
                source_type="runtime",
            )

        # Identity metadata is not equivalent to verification
        # that an unrelated subprocess has elevated privileges.
        if context.privilege_context is not None:
            _record(
                context,
                collector=self.name,
                category=self.category,
                subject="envsight-process",
                attribute="privilege_context_verified",
                value=context.privilege_context.verified,
                locator="collection-context",
                source_type="runtime",
            )


@dataclass(frozen=True, slots=True)
class HardwareCollector:
    """Collect bounded CPU and memory metadata."""

    name: str = "linux_hardware"
    category: str = "hardware"

    def collect(self, context: CollectionContext) -> None:
        """Inspect CPU counts, model information, and memory."""
        cpu_count = os.cpu_count()

        if cpu_count is not None:
            _record(
                context,
                collector=self.name,
                category=self.category,
                subject="local-host",
                attribute="logical_cpu_count",
                value=cpu_count,
                locator="os.cpu_count",
                source_type="runtime",
            )

        cpu_text = _read_text(
            context,
            "/proc/cpuinfo",
            category=self.category,
            limit=65536,
        )

        if cpu_text is not None:
            cpu_model = None

            for line in cpu_text.splitlines()[:MAX_CPU_LINES]:
                if line.startswith("model name") and ":" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break

                if line.startswith("Hardware") and ":" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break

            if cpu_model:
                _record(
                    context,
                    collector=self.name,
                    category=self.category,
                    subject="local-host",
                    attribute="cpu_model",
                    value=cpu_model[:256],
                    locator="/proc/cpuinfo",
                )

        memory_text = _read_text(
            context,
            "/proc/meminfo",
            category=self.category,
            limit=16384,
        )

        if memory_text is None:
            return

        memory_fields = {
            "MemTotal": "memory_total_kib",
            "MemAvailable": "memory_available_kib",
            "SwapTotal": "swap_total_kib",
        }

        for line in memory_text.splitlines():
            if ":" not in line:
                continue

            key, raw_value = line.split(":", 1)

            if key not in memory_fields:
                continue

            match = re.fullmatch(
                r"\s*(\d+)\s+kB\s*",
                raw_value,
            )

            if match is None:
                continue

            _record(
                context,
                collector=self.name,
                category=self.category,
                subject="local-host",
                attribute=memory_fields[key],
                value=int(match.group(1)),
                locator="/proc/meminfo",
            )


@dataclass(frozen=True, slots=True)
class ProcessCollector:
    """
    Collect process names and identifiers.

    Process command lines, environments, open descriptors, and
    memory are deliberately excluded.
    """

    name: str = "linux_processes"
    category: str = "processes"

    def collect(self, context: CollectionContext) -> None:
        """Enumerate a bounded set of visible process names."""
        try:
            with os.scandir("/proc") as entries:
                visible_process_ids = sorted(
                    int(entry.name)
                    for entry in entries
                    if entry.name.isdecimal()
                )
                process_limit_exceeded = (
                    len(visible_process_ids) > MAX_PROCESSES
                )
                process_ids = visible_process_ids[:MAX_PROCESSES]

        except OSError:
            context.record_limitation(
                category=self.category,
                description="Process enumeration unavailable",
                reason="The procfs directory could not be listed.",
            )
            return

        if process_limit_exceeded:
            context.record_limitation(
                category=self.category,
                description="Process enumeration bounded",
                reason=(
                    "Additional processes were excluded by "
                    "the configured inspection limit."
                ),
            )

        for pid in process_ids:
            text = _read_text(
                context,
                f"/proc/{pid}/comm",
                category=self.category,
                limit=256,
            )

            if text is None:
                continue

            process_name = text.strip()

            if not process_name:
                continue

            # Keep process names short and free of control
            # characters before adding them to evidence.
            process_name = process_name[:128]

            _record(
                context,
                collector=self.name,
                category=self.category,
                subject=f"process:{pid}",
                attribute="pid",
                value=pid,
                locator=f"/proc/{pid}/comm",
            )

            _record(
                context,
                collector=self.name,
                category=self.category,
                subject=f"process:{pid}",
                attribute="name",
                value=process_name,
                locator=f"/proc/{pid}/comm",
            )


@dataclass(frozen=True, slots=True)
class NetworkCollector:
    """
    Collect local network interface and routing metadata.

    No packets are transmitted and no remote hosts are contacted.
    """

    name: str = "linux_network"
    category: str = "network"

    def collect(self, context: CollectionContext) -> None:
        """Inspect network interfaces and kernel routing records."""
        self._collect_interfaces(context)
        self._collect_routes(context)
        self._collect_ipv6_addresses(context)

    def _collect_interfaces(
        self,
        context: CollectionContext,
    ) -> None:
        """Collect interface names and local IPv4 addresses."""
        try:
            interfaces = sorted(
                socket.if_nameindex(),
                key=lambda item: item[0],
            )
        except OSError:
            context.record_limitation(
                category=self.category,
                description="Network interfaces unavailable",
                reason="The interface enumeration query failed.",
            )
            return

        if len(interfaces) > MAX_INTERFACES:
            context.record_limitation(
                category=self.category,
                description="Network interface enumeration bounded",
                reason="Additional interfaces were not inspected.",
            )

        for index, name in interfaces[:MAX_INTERFACES]:
            if not _SAFE_NAME.fullmatch(name):
                continue

            subject = f"network-interface:{name}"

            _record(
                context,
                collector=self.name,
                category=self.category,
                subject=subject,
                attribute="interface_index",
                value=index,
                locator="socket.if_nameindex",
                source_type="runtime",
            )

            # /sys/class/net entries are usually symlinks.
            # We do not open arbitrary targets discovered there.
            state_text = _read_text(
                context,
                f"/sys/class/net/{name}/operstate",
                category=self.category,
                limit=64,
            )

            if state_text is not None:
                state = state_text.strip()

                if state in {
                    "up",
                    "down",
                    "unknown",
                    "dormant",
                    "lowerlayerdown",
                    "notpresent",
                    "testing",
                }:
                    _record(
                        context,
                        collector=self.name,
                        category=self.category,
                        subject=subject,
                        attribute="operational_state",
                        value=state,
                        locator=f"/sys/class/net/{name}/operstate",
                        source_type="sysfs",
                    )

    def _collect_routes(
        self,
        context: CollectionContext,
    ) -> None:
        """Collect bounded IPv4 routing table metadata."""
        text = _read_text(
            context,
            "/proc/net/route",
            category=self.category,
            limit=32768,
        )

        if text is None:
            return

        lines = text.splitlines()

        for line in lines[1:MAX_MOUNTS + 1]:
            columns = line.split()

            if len(columns) < 8:
                continue

            interface = columns[0]

            if not _SAFE_NAME.fullmatch(interface):
                continue

            destination_hex = columns[1]
            gateway_hex = columns[2]

            if not (
                re.fullmatch(r"[0-9A-Fa-f]{8}", destination_hex)
                and re.fullmatch(r"[0-9A-Fa-f]{8}", gateway_hex)
            ):
                continue

            try:
                destination = socket.inet_ntoa(
                    struct.pack(
                        "<I",
                        int(destination_hex, 16),
                    )
                )

                gateway = socket.inet_ntoa(
                    struct.pack(
                        "<I",
                        int(gateway_hex, 16),
                    )
                )

            except (ValueError, OverflowError, OSError):
                continue

            subject = (
                f"ipv4-route:{interface}:{destination}:{gateway}"
            )

            for attribute, value in (
                ("interface", interface),
                ("destination", destination),
                ("gateway", gateway),
            ):
                _record(
                    context,
                    collector=self.name,
                    category=self.category,
                    subject=subject,
                    attribute=attribute,
                    value=value,
                    locator="/proc/net/route",
                )

    def _collect_ipv6_addresses(
        self,
        context: CollectionContext,
    ) -> None:
        """Collect local IPv6 addresses exposed by procfs."""
        text = _read_text(
            context,
            "/proc/net/if_inet6",
            category=self.category,
            limit=16384,
        )

        if text is None:
            return

        for line in text.splitlines()[:MAX_INTERFACES * 4]:
            columns = line.split()

            if len(columns) != 6:
                continue

            address_hex = columns[0]
            interface = columns[5]

            if (
                not re.fullmatch(r"[0-9A-Fa-f]{32}", address_hex)
                or not _SAFE_NAME.fullmatch(interface)
            ):
                continue

            try:
                address = socket.inet_ntop(
                    socket.AF_INET6,
                    bytes.fromhex(address_hex),
                )
            except (ValueError, OSError):
                continue

            _record(
                context,
                collector=self.name,
                category=self.category,
                subject=f"network-interface:{interface}",
                attribute="ipv6_address",
                value=address,
                locator="/proc/net/if_inet6",
            )


@dataclass(frozen=True, slots=True)
class FilesystemCollector:
    """Collect bounded mounted filesystem metadata."""

    name: str = "linux_filesystems"
    category: str = "filesystems"

    def collect(self, context: CollectionContext) -> None:
        """Inspect filesystem types and mount options."""
        text = _read_text(
            context,
            "/proc/mounts",
            category=self.category,
            limit=65536,
        )

        if text is None:
            return

        lines = text.splitlines()

        if len(lines) > MAX_MOUNTS:
            context.record_limitation(
                category=self.category,
                description="Mount enumeration bounded",
                reason="Additional mounts were not inspected.",
            )

        for index, line in enumerate(lines[:MAX_MOUNTS]):
            columns = line.split()

            if len(columns) < 4:
                continue

            # Mount sources and paths may expose usernames,
            # remote shares, or other sensitive information.
            # Retain only filesystem type and security-relevant
            # mount option flags in this general collector.
            filesystem_type = columns[2]
            options = set(columns[3].split(","))

            if not _SAFE_NAME.fullmatch(filesystem_type):
                continue

            subject = f"mount-entry:{index}"

            _record(
                context,
                collector=self.name,
                category=self.category,
                subject=subject,
                attribute="filesystem_type",
                value=filesystem_type,
                locator="/proc/mounts",
            )

            for option in ("ro", "rw", "nosuid", "nodev", "noexec"):
                if option in options:
                    _record(
                        context,
                        collector=self.name,
                        category=self.category,
                        subject=subject,
                        attribute=f"mount_option_{option}",
                        value=True,
                        locator="/proc/mounts",
                    )


@dataclass(frozen=True, slots=True)
class ServiceCollector:
    """
    Collect names of locally configured systemd services.

    Service names alone do not establish that a service is
    running, enabled, vulnerable, or externally accessible.
    """

    name: str = "linux_services"
    category: str = "services"

    def collect(self, context: CollectionContext) -> None:
        """Enumerate bounded service configuration metadata."""
        directory = "/etc/systemd/system"

        if not context.policy.allowed_read_roots:
            return

        try:
            with os.scandir(directory) as entries:
                service_names = sorted(
                    entry.name
                    for entry in entries
                    if (
                        entry.name.endswith(".service")
                        and _SAFE_NAME.fullmatch(entry.name)
                    )
                )

        except OSError:
            context.record_limitation(
                category=self.category,
                description="Systemd service directory unavailable",
                reason=(
                    "The service configuration directory "
                    "could not be listed."
                ),
            )
            return

        if len(service_names) > MAX_SERVICES:
            context.record_limitation(
                category=self.category,
                description="Service enumeration bounded",
                reason="Additional service names were not inspected.",
            )

        for name in service_names[:MAX_SERVICES]:
            _record(
                context,
                collector=self.name,
                category=self.category,
                subject=f"service:{name}",
                attribute="configured_service",
                value=True,
                locator=directory,
                source_type="directory",
            )


def register_system_collectors(
    registry: CollectorRegistry,
) -> None:
    """
    Register all trusted Linux system collectors.

    Registration is explicit and does not load modules or
    executable code discovered from the inspected environment.
    """
    registry.register(OperatingSystemCollector())
    registry.register(IdentityCollector())
    registry.register(HardwareCollector())
    registry.register(ProcessCollector())
    registry.register(NetworkCollector())
    registry.register(FilesystemCollector())
    registry.register(ServiceCollector())
