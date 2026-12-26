"""EnvSight — independent Linux process identity verification.

Verify the effective credentials of an authenticated Linux process
using kernel-maintained procfs information.

Security boundaries:

- This module never launches commands or changes privileges.
- The expected PID must originate from an authenticated session.
- The target UID must be explicitly supplied by trusted application code.
- Effective UID is read from /proc/PID/status, not from a child claim.
- The process start time is checked before and after status inspection.
- Missing, malformed, or inconsistent kernel data fails closed.
- No identity result authorizes a privilege transition.
- A verified process identity does not prove collection provenance.
- A procfs observation is a point-in-time snapshot, not a persistent
  guarantee that credentials remain unchanged.

The caller must separately establish that procfs is trustworthy,
that the observed process is the authenticated peer, and that
the resulting identity is bound to the intended operation.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from enum import Enum


_MAX_STATUS_BYTES = 65_536
_MAX_STAT_BYTES = 16_384
_UID_PATTERN = re.compile(r"^[0-9]+(?:[ \t]+[0-9]+){3}$")


class ProcessIdentityState(str, Enum):
    """Outcome of independent process identity inspection."""

    VERIFIED = "verified"
    MISMATCH = "mismatch"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class ProcessIdentityResult:
    """One bounded observation of a Linux process's credentials."""

    pid: int
    expected_euid: int
    state: ProcessIdentityState
    reason: str
    real_uid: int | None = None
    effective_uid: int | None = None
    saved_uid: int | None = None
    filesystem_uid: int | None = None
    process_start_time: int | None = None
    source: str = "linux_procfs"

    @property
    def verified(self) -> bool:
        """Whether the observed effective UID matched the target."""

        return self.state == ProcessIdentityState.VERIFIED


class ProcessIdentityError(ValueError):
    """Kernel process identity data is invalid or unavailable."""


def _read_bounded_file(
    path: str,
    maximum_bytes: int,
) -> bytes:
    """Read one procfs file without following a final symbolic link."""

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)

    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    fd = os.open(path, flags)

    try:
        data = os.read(fd, maximum_bytes + 1)
    finally:
        os.close(fd)

    if not data or len(data) > maximum_bytes:
        raise ProcessIdentityError(
            "Kernel process information is empty or oversized."
        )

    return data


def _parse_start_time(data: bytes, expected_pid: int) -> int:
    """Extract Linux /proc/PID/stat field 22.

    The comm field is parenthesized and may contain spaces or closing
    parentheses. Locate its final delimiter before parsing subsequent
    whitespace-separated fields.
    """

    try:
        text = data.decode("ascii", errors="strict").strip()

        prefix, separator, remainder = text.partition(" ")

        if not separator or int(prefix) != expected_pid:
            raise ProcessIdentityError(
                "Process stat PID mismatch."
            )

        if not remainder.startswith("("):
            raise ProcessIdentityError(
                "Process stat command field is malformed."
            )

        closing = remainder.rfind(")")

        if closing < 1:
            raise ProcessIdentityError(
                "Process stat command delimiter is missing."
            )

        fields = remainder[closing + 1:].split()

        # The first field following comm is field 3 (state).
        # Therefore field 22 is at index 19 in this suffix.
        if len(fields) < 20:
            raise ProcessIdentityError(
                "Process stat fields are incomplete."
            )

        start_time = int(fields[19])

        if start_time <= 0:
            raise ProcessIdentityError(
                "Process start time is invalid."
            )

        return start_time

    except (UnicodeError, ValueError, IndexError) as exc:
        raise ProcessIdentityError(
            "Could not parse process start time."
        ) from exc


def _parse_status(
    data: bytes,
    expected_pid: int,
) -> tuple[int, int, int, int]:
    """Extract the four kernel-reported UID values."""

    try:
        text = data.decode("ascii", errors="strict")

        fields: dict[str, str] = {}

        for line in text.splitlines():
            if ":" not in line:
                continue

            name, value = line.split(":", 1)

            if name not in {"Pid", "Uid"}:
                continue

            if name in fields:
                raise ProcessIdentityError(
                    "Duplicate process identity field."
                )

            fields[name] = value.strip()

        if set(fields) != {"Pid", "Uid"}:
            raise ProcessIdentityError(
                "Required process identity fields are missing."
            )

        if fields["Pid"] != str(expected_pid):
            raise ProcessIdentityError(
                "Process status PID mismatch."
            )

        if not _UID_PATTERN.fullmatch(fields["Uid"]):
            raise ProcessIdentityError(
                "Malformed process UID information."
            )

        values = tuple(
            int(value)
            for value in fields["Uid"].split()
        )

        if len(values) != 4:
            raise ProcessIdentityError(
                "Expected four process UID values."
            )

        return values  # type: ignore[return-value]

    except (UnicodeError, ValueError) as exc:
        raise ProcessIdentityError(
            "Could not parse process UID information."
        ) from exc


def verify_process_effective_uid(
    pid: int,
    expected_euid: int,
) -> ProcessIdentityResult:
    """Independently inspect one process's effective UID.

    The caller must obtain pid from a previously authenticated
    process identity, rather than accepting an arbitrary child claim.

    Two stat observations bracket the status read. A changed process
    start time indicates that the inspected PID cannot be trusted
    as the same process across the observation.

    This check does not establish a persistent identity guarantee.
    """

    if (
        type(pid) is not int
        or pid <= 0
        or type(expected_euid) is not int
        or expected_euid < 0
    ):
        raise ValueError(
            "A positive PID and nonnegative target UID are required."
        )

    def result(
        state: ProcessIdentityState,
        reason: str,
        *,
        uids: tuple[int, int, int, int] | None = None,
        start_time: int | None = None,
    ) -> ProcessIdentityResult:
        return ProcessIdentityResult(
            pid=pid,
            expected_euid=expected_euid,
            state=state,
            reason=reason,
            real_uid=uids[0] if uids is not None else None,
            effective_uid=uids[1] if uids is not None else None,
            saved_uid=uids[2] if uids is not None else None,
            filesystem_uid=uids[3] if uids is not None else None,
            process_start_time=start_time,
        )

    base = f"/proc/{pid}"

    try:
        before = _parse_start_time(
            _read_bounded_file(
                f"{base}/stat",
                _MAX_STAT_BYTES,
            ),
            pid,
        )

        uids = _parse_status(
            _read_bounded_file(
                f"{base}/status",
                _MAX_STATUS_BYTES,
            ),
            pid,
        )

        after = _parse_start_time(
            _read_bounded_file(
                f"{base}/stat",
                _MAX_STAT_BYTES,
            ),
            pid,
        )

        if before != after:
            return result(
                ProcessIdentityState.INCONCLUSIVE,
                "Process identity changed during inspection.",
            )

        if uids[1] != expected_euid:
            return result(
                ProcessIdentityState.MISMATCH,
                "Observed effective UID differs from the target.",
                uids=uids,
                start_time=after,
            )

        return result(
            ProcessIdentityState.VERIFIED,
            "Kernel-reported effective UID matches the target.",
            uids=uids,
            start_time=after,
        )

    except (OSError, ProcessIdentityError):
        return result(
            ProcessIdentityState.INCONCLUSIVE,
            "Independent process identity inspection failed.",
        )
