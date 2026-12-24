"""Policy-gated, isolated child evidence collection for EnvSight.

This module is deliberately not a privilege-escalation mechanism. It requires
an explicit policy authorization and a registered transition action before
launching a fixed, reviewed helper. It never executes the transition action's
executable itself, and it never reports a demonstrated privilege transition.

Collected evidence stays in a separate EvidenceStore. The caller must review
and validate it before any future merge into the main analysis dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .child_evidence import ChildEvidenceError, ChildEvidenceResult, ingest_child_process_status
from .child_launcher import ChildLaunchConfig, ChildLaunchError, launch_child
from .evidence import EvidenceStore
from .models import InspectionAction, PrivilegeContext
from .policy import PolicyEngine


class ChildWorkflowState(str, Enum):
    BLOCKED = "blocked"
    FAILED = "failed"
    VERIFIED_CHILD = "verified_child"


@dataclass(frozen=True, slots=True)
class ChildWorkflowResult:
    state: ChildWorkflowState
    reason: str
    evidence_store: EvidenceStore | None = None
    evidence_result: ChildEvidenceResult | None = None
    privilege_transition_demonstrated: bool = False


def collect_authorized_child_evidence(
    *,
    policy_engine: PolicyEngine,
    transition_action: InspectionAction,
    source_context: PrivilegeContext,
    verified_prerequisite_ids: frozenset[str],
    helper_config: ChildLaunchConfig,
) -> ChildWorkflowResult:
    """Attempt one policy-gated child collection, without modifying main evidence.

    The fixed helper configuration must be supplied by trusted application code,
    never copied from the action, discovery results, or CLI text. Authorization
    must already be represented in the policy engine's Authorization object.

    This function does not execute the registered transition action or attest
    that the helper gained privileges. A verified root child alone is not proof
    of a transition. No result is merged into the caller's evidence store.
    """
    if not isinstance(policy_engine, PolicyEngine):
        raise TypeError("A policy engine is required.")
    if not isinstance(transition_action, InspectionAction):
        raise TypeError("A registered inspection action is required.")
    if not isinstance(source_context, PrivilegeContext):
        raise TypeError("A source privilege context is required.")
    if not isinstance(verified_prerequisite_ids, frozenset) or any(
        not isinstance(item, str) for item in verified_prerequisite_ids
    ):
        raise TypeError("Verified prerequisite IDs must be a frozenset of strings.")
    if not isinstance(helper_config, ChildLaunchConfig):
        raise TypeError("A fixed child launch configuration is required.")

    if not source_context.verified:
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, "Source identity is unverified.")
    if not transition_action.prerequisite_fact_ids:
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, "Transition prerequisites are absent.")
    if not set(transition_action.prerequisite_fact_ids).issubset(verified_prerequisite_ids):
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, "Transition prerequisites are unverified.")
    if transition_action.name not in policy_engine.registered_actions():
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, "Transition action is not registered.")

    decision = policy_engine.evaluate(
        transition_action,
        privilege_context=source_context,
        verified_prerequisite_ids=verified_prerequisite_ids,
    )
    if not decision.allowed:
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, decision.reason)

    isolated_store = EvidenceStore()
    try:
        with launch_child(helper_config) as child:
            evidence_result = ingest_child_process_status(
                child=child,
                evidence_store=isolated_store,
                parent_context_id=source_context.identifier,
            )
    except (ChildLaunchError, ChildEvidenceError, OSError, ValueError) as exc:
        # Never return the isolated store on error: ingestion is not transactional.
        return ChildWorkflowResult(
            ChildWorkflowState.FAILED,
            f"Authenticated child collection failed ({type(exc).__name__}).",
        )

    return ChildWorkflowResult(
        ChildWorkflowState.VERIFIED_CHILD,
        "Child identity and fixed process-status collection verified; no privilege transition demonstrated.",
        evidence_store=isolated_store,
        evidence_result=evidence_result,
    )
