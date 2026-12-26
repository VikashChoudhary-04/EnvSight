
"""EnvSight — bounded Linux elevated-helper provenance assessment.

Correlate an authenticated Unix-socket peer with a previously launched
sudo process and independently observed effective root identity.

Security boundaries:

- This module never executes sudo or changes credentials.
- The helper PID must come from kernel-issued SO_PEERCRED data.
- The sudo launcher PID and start time must come from trusted launch
  lifecycle state, not from the helper or discovery findings.
- The helper's effective UID is independently checked using procfs.
- Process ancestry is inspected through kernel-maintained procfs data.
- Every observed process is identified by PID and start time.
- A reused PID, missing ancestor, cycle, or inconsistent snapshot
  produces an inconclusive result.
- The ancestry traversal is bounded.
- This assessment does not authorize a transition.
- Matching ancestry does not prove which executable was launched.
- Matching ancestry does not prove that a later collection operation
  ran under the observed credentials.
- A successful assessment is a point-in-time observation only.

A future execution component must additionally bind the exact approved
command, authorization decision, process creation, authenticated socket,
and collection lifecycle. Do not treat this result as a reusable grant.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum

from .privileged_session import PeerIdentity
from .process_identity import (
    ProcessIdentityResult,
    verify_process_effective_uid,
)


_MAX_STAT_BYTES = 16_384
_MAX_ANCESTRY_DEPTH = 32
_ROOT_UID = 0


class ProvenanceState(str, Enum):
    """Outcome of the bounded helper provenance assessment."""

    VERIFIED = "verified"
    MISMATCH = "mismatch"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class ProcessAncestryEntry:
    """One procfs-observed process in the helper's ancestry."""

    pid: int
    parent_pid: int
    start_time: int


@dataclass(frozen=True, slots=True)
class ElevatedHelperProvenanceResult:
    """Point-in-time evidence connecting helper and sudo launcher."""

    state: ProvenanceState
    reason: str
    helper_pid: int
    launcher_pid: int
    launcher_start_time: int
    identity: ProcessIdentityResult | None = None
    ancestry: tuple[ProcessAncestryEntry, ...] = ()

    @property
    def verified(self) -> bool:
        """Whether all checks in this assessment succeeded."""

        return self.state == ProvenanceState.VERIFIED

    @property
    def root_transition_verified(self) -> bool:
        """An ancestry assessment is never final transition proof."""

        return False


class ProvenanceInspectionError(ValueError):
    """Required kernel process evidence is unavailable or malformed."""


def _valid_pid(value: object) -> bool:
    """Reject booleans and invalid process identifiers."""

    return type(value) is int and value > 0


def _read_process_stat(pid: int) -> ProcessAncestryEntry:
    """Read a bounded Linux procfs stat record.

    Field 4 contains the parent PID and field 22 contains the process
    start time. The parenthesized command name may contain spaces or
    closing parentheses, so its final delimiter is located first.

    The caller must not interpret this single observation as a stable
    process identity without subsequent consistency checks.
    """

    if not _valid_pid(pid):
        raise ProvenanceInspectionError(
            "A valid process PID is required."
        )

    path = f"/proc/{pid}/stat"

    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )

    try:
        fd = os.open(path, flags)

        try:
            data = os.read(
                fd,
                _MAX_STAT_BYTES + 1,
            )
        finally:
            os.close(fd)

        if not data or len(data) > _MAX_STAT_BYTES:
            raise ProvenanceInspectionError(
                "Process stat is empty or oversized."
            )

        text = data.decode(
            "ascii",
            errors="strict",
        ).strip()

        prefix, separator, remainder = text.partition(" ")

        if not separator or int(prefix) != pid:
            raise ProvenanceInspectionError(
                "Process stat PID mismatch."
            )

        if not remainder.startswith("("):
            raise ProvenanceInspectionError(
                "Malformed process command field."
            )

        closing = remainder.rfind(")")

        if closing < 1:
            raise ProvenanceInspectionError(
                "Missing process command delimiter."
            )

        fields = remainder[closing + 1:].split()

        # After comm, index 0 corresponds to Linux stat field 3.
        # Parent PID is field 4; start time is field 22.
        if len(fields) < 20:
            raise ProvenanceInspectionError(
                "Incomplete process stat record."
            )

        parent_pid = int(fields[1])
        start_time = int(fields[19])

        if parent_pid < 0 or start_time <= 0:
            raise ProvenanceInspectionError(
                "Invalid process ancestry information."
            )

        return ProcessAncestryEntry(
            pid=pid,
            parent_pid=parent_pid,
            start_time=start_time,
        )

    except (
        OSError,
        UnicodeError,
        ValueError,
        OverflowError,
    ) as exc:
        raise ProvenanceInspectionError(
            "Could not inspect kernel process ancestry."
        ) from exc


def _same_process(
    first: ProcessAncestryEntry,
    second: ProcessAncestryEntry,
) -> bool:
    """Compare PID, parent relationship, and process start time."""

    return (
        first.pid == second.pid
        and first.parent_pid == second.parent_pid
        and first.start_time == second.start_time
    )


def verify_elevated_helper_provenance(
    peer: PeerIdentity,
    *,
    launcher_pid: int,
    launcher_start_time: int,
    max_ancestry_depth: int = _MAX_ANCESTRY_DEPTH,
) -> ElevatedHelperProvenanceResult:
    """Assess a helper's root identity and sudo-launcher ancestry.

    The peer must be obtained from the authenticated Unix socket.

    The launcher PID and start time must be captured by the trusted
    execution component when it starts the authorized sudo process.

    This function deliberately does not accept a claimed helper PID,
    an arbitrary target UID, or a command string supplied by the child.

    A missing ancestry link is inconclusive rather than proof of an
    unauthorized origin: sudo may use different process arrangements,
    and intermediate processes may exit or become reparented.

    A VERIFIED result means only that the bounded checks succeeded at
    inspection time. It does not authorize execution or collection.
    """

    if not isinstance(peer, PeerIdentity):
        raise TypeError(
            "An authenticated kernel peer identity is required."
        )

    if not _valid_pid(launcher_pid):
        raise ValueError(
            "A valid launched sudo process PID is required."
        )

    if (
        type(launcher_start_time) is not int
        or launcher_start_time <= 0
    ):
        raise ValueError(
            "A valid sudo launcher start time is required."
        )

    if (
        type(max_ancestry_depth) is not int
        or not 1 <= max_ancestry_depth <= _MAX_ANCESTRY_DEPTH
    ):
        raise ValueError(
            "Invalid process ancestry depth limit."
        )

    def outcome(
        state: ProvenanceState,
        reason: str,
        *,
        identity: ProcessIdentityResult | None = None,
        ancestry: tuple[ProcessAncestryEntry, ...] = (),
    ) -> ElevatedHelperProvenanceResult:
        """Construct a result without granting execution authority."""

        return ElevatedHelperProvenanceResult(
            state=state,
            reason=reason,
            helper_pid=peer.pid,
            launcher_pid=launcher_pid,
            launcher_start_time=launcher_start_time,
            identity=identity,
            ancestry=ancestry,
        )

    # A launcher cannot be its own separately authenticated helper.
    if peer.pid == launcher_pid:
        return outcome(
            ProvenanceState.MISMATCH,
            "The helper and sudo launcher must be distinct processes.",
        )

    try:
        # Establish that the launcher's PID still identifies the
        # exact process observed by the trusted execution component.
        launcher_before = _read_process_stat(
            launcher_pid
        )

        if launcher_before.start_time != launcher_start_time:
            return outcome(
                ProvenanceState.MISMATCH,
                "Sudo launcher PID no longer identifies the expected process.",
            )

        # Independently observe effective UID zero for the actual
        # kernel-authenticated socket peer.
        helper_before = _read_process_stat(
            peer.pid
        )

        identity = verify_process_effective_uid(
            peer.pid,
            _ROOT_UID,
        )

        if not identity.verified:
            state = (
                ProvenanceState.MISMATCH
                if identity.effective_uid is not None
                and identity.effective_uid != _ROOT_UID
                else ProvenanceState.INCONCLUSIVE
            )

            return outcome(
                state,
                "Elevated helper effective UID was not verified.",
                identity=identity,
            )

        if (
            identity.process_start_time
            != helper_before.start_time
        ):
            return outcome(
                ProvenanceState.INCONCLUSIVE,
                "Helper identity and ancestry observations disagree.",
                identity=identity,
            )

        ancestry: list[ProcessAncestryEntry] = []
        seen: set[int] = set()

        current_pid = peer.pid
        found_launcher = False

        # Walk from the authenticated helper toward the exact
        # launched sudo process, without accepting a claimed path.
        for _ in range(max_ancestry_depth):
            if current_pid in seen:
                return outcome(
                    ProvenanceState.INCONCLUSIVE,
                    "A cycle was detected in process ancestry.",
                    identity=identity,
                    ancestry=tuple(ancestry),
                )

            seen.add(current_pid)

            entry = _read_process_stat(
                current_pid
            )

            ancestry.append(entry)

            if current_pid == peer.pid:
                if not _same_process(
                    helper_before,
                    entry,
                ):
                    return outcome(
                        ProvenanceState.INCONCLUSIVE,
                        "Helper process changed during ancestry inspection.",
                        identity=identity,
                        ancestry=tuple(ancestry),
                    )

            if current_pid == launcher_pid:
                if entry.start_time != launcher_start_time:
                    return outcome(
                        ProvenanceState.MISMATCH,
                        "Ancestry reached a reused launcher PID.",
                        identity=identity,
                        ancestry=tuple(ancestry),
                    )

                found_launcher = True
                break

            if entry.parent_pid <= 1:
                break

            if entry.parent_pid == entry.pid:
                return outcome(
                    ProvenanceState.INCONCLUSIVE,
                    "Invalid self-referential process ancestry.",
                    identity=identity,
                    ancestry=tuple(ancestry),
                )

            current_pid = entry.parent_pid

        if not found_launcher:
            return outcome(
                ProvenanceState.INCONCLUSIVE,
                "The authenticated helper could not be linked to the sudo launcher.",
                identity=identity,
                ancestry=tuple(ancestry),
            )

        # Reinspect the endpoints after traversal to detect obvious
        # process replacement, reparenting, or inconsistent snapshots.
        helper_after = _read_process_stat(
            peer.pid
        )

        launcher_after = _read_process_stat(
            launcher_pid
        )

        if not _same_process(
            helper_before,
            helper_after,
        ):
            return outcome(
                ProvenanceState.INCONCLUSIVE,
                "Helper process changed during verification.",
                identity=identity,
                ancestry=tuple(ancestry),
            )

        if not _same_process(
            launcher_before,
            launcher_after,
        ):
            return outcome(
                ProvenanceState.INCONCLUSIVE,
                "Sudo launcher process changed during verification.",
                identity=identity,
                ancestry=tuple(ancestry),
            )

        # Check the process credentials again after ancestry traversal.
        # This is still a snapshot, not a permanent credential lock.
        identity_after = verify_process_effective_uid(
            peer.pid,
            _ROOT_UID,
        )

        if (
            not identity_after.verified
            or identity_after.process_start_time
            != helper_before.start_time
        ):
            return outcome(
                ProvenanceState.INCONCLUSIVE,
                "Helper effective identity changed during verification.",
                identity=identity_after,
                ancestry=tuple(ancestry),
            )

        return outcome(
            ProvenanceState.VERIFIED,
            "Kernel process identity and sudo-launcher ancestry matched.",
            identity=identity_after,
            ancestry=tuple(ancestry),
        )

    except ProvenanceInspectionError:
        return outcome(
            ProvenanceState.INCONCLUSIVE,
            "Kernel process provenance could not be inspected safely.",
        )
