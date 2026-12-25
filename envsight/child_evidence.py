"""Ingest authenticated child process-status evidence into EnvSight.

This adapter performs the authenticated collection itself. It does not accept
caller-constructed VerifiedChildCollection records as proof, authorize a
transition, or claim that a privilege transition was demonstrated.
"""

from __future__ import annotations

from dataclasses import dataclass

from .child_collection import (
    ChildCollectionError,
    VerifiedChildCollection,
    collect_child_process_status,
)
from .child_launcher import LaunchedChild
from .evidence import EvidenceStore
from .models import (
    EvidenceSource,
    PrivilegeContext,
    ValidationState,
    stable_identifier,
)

# Only these procfs attributes are promoted to observations. Credential fields
# are checked against independent kernel identity by child_collection.
_RECORDED_FIELDS = (
    "Pid", "Uid", "Gid", "Groups", "NoNewPrivs", "Seccomp",
    "Seccomp_filters", "CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb",
)


class ChildEvidenceError(Exception):
    """Authenticated child evidence could not be safely ingested."""


@dataclass(frozen=True, slots=True)
class ChildEvidenceResult:
    """References to evidence produced by one authenticated collection."""

    privilege_context: PrivilegeContext
    observation_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    fact_ids: tuple[str, ...]
    collection_request_id: str
    privileged_child_verified: bool
    privilege_transition_demonstrated: bool = False


def _context_from_collection(
    collection: VerifiedChildCollection, *, parent_context_id: str | None
) -> PrivilegeContext:
    identity = collection.identity
    identifier = stable_identifier(
        "child_privilege_context",
        identity.pid,
        identity.start_time_ticks,
        identity.uid,
        identity.euid,
        identity.gid,
        identity.egid,
        collection.request_id,
    )
    return PrivilegeContext(
        identifier=identifier,
        uid=identity.uid,
        euid=identity.euid,
        gid=identity.gid,
        egid=identity.egid,
        groups=(),  # Supplementary groups are not independently attested here.
        verification_method=identity.verification_method,
        verified=True,
        parent_context_id=parent_context_id,
    )


def ingest_child_process_status(
    *,
    child: LaunchedChild,
    evidence_store: EvidenceStore,
    parent_context_id: str | None = None,
) -> ChildEvidenceResult:
    """Collect once from the authenticated child and normalize approved facts.

    The child is closed by collect_child_process_status on success or failure.
    This function must not be called with an untrusted, preassembled result.
    A verified effective-root child is NOT proof of a privilege transition.

    An EvidenceStore may be partially updated if an unexpected storage error
    occurs; callers should discard that run's store on ChildEvidenceError.
    """
    if not isinstance(child, LaunchedChild):
        raise TypeError("An authenticated launched child is required.")
    if not isinstance(evidence_store, EvidenceStore):
        raise TypeError("An EnvSight evidence store is required.")
    if parent_context_id is not None and (
        not isinstance(parent_context_id, str) or not parent_context_id
    ):
        raise ValueError("Parent context ID must be a nonempty string or None.")

    # Normalize authentication, protocol, and collection failures at this
    # boundary so orchestration can fail closed without exposing child data.
    try:
        collection = collect_child_process_status(child)
    except ChildCollectionError as exc:
        raise ChildEvidenceError(
            "Authenticated child collection failed; discard this run's store."
        ) from exc

    try:
        context = _context_from_collection(
            collection, parent_context_id=parent_context_id
        )
        subject = f"child-process:{collection.identity.pid}:{collection.identity.start_time_ticks}"
        source = EvidenceSource(
            source_type="authenticated_child_procfs",
            locator=collection.source,
            collector="child_process_security_status",
            privilege_context_id=context.identifier,
        )
        observation_ids: list[str] = []
        evidence_ids: list[str] = []
        fact_ids: list[str] = []

        for name in _RECORDED_FIELDS:
            value = collection.fields.get(name)
            if value is None:
                continue
            observation = evidence_store.add_observation(
                category="child_process_security",
                subject=subject,
                attribute=name,
                value=value,
                source=source,
                validation=ValidationState.VERIFIED,
            )
            evidence = evidence_store.normalize_observation(observation.identifier)
            fact = evidence_store.add_observed_fact(evidence.identifier)
            observation_ids.append(observation.identifier)
            evidence_ids.append(evidence.identifier)
            fact_ids.append(fact.identifier)
    except Exception as exc:
        raise ChildEvidenceError(
            "Could not ingest authenticated child evidence; discard this run's store."
        ) from exc

    return ChildEvidenceResult(
        privilege_context=context,
        observation_ids=tuple(observation_ids),
        evidence_ids=tuple(evidence_ids),
        fact_ids=tuple(fact_ids),
        collection_request_id=collection.request_id,
        privileged_child_verified=collection.privileged,
        privilege_transition_demonstrated=False,
    )
