"""Policy-gated, isolated child evidence collection for EnvSight.

This module does not elevate privileges or demonstrate a privilege transition.
It binds the approved action to the exact fixed child launch configuration,
verifies the calling process identity, and keeps child evidence isolated.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .child_evidence import ChildEvidenceError, ChildEvidenceResult, ingest_child_process_status
from .child_launcher import ChildLaunchConfig, ChildLaunchError, launch_child
from .evidence import EvidenceStore
from .models import InspectionAction, PrivilegeContext
from .policy import PolicyEngine
from .privileges import current_process_matches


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
    """Perform one policy-gated, isolated child collection.

    Authorization must be provided by trusted application code through the
    policy engine. The registered action must describe the exact executable
    and fixed arguments that the launcher will run. Neither an authorized
    launch nor a verified root child establishes a demonstrated transition.

    On collection failure the isolated EvidenceStore is discarded. This
    function never merges evidence into the caller's main store.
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
    try:
        source_matches = current_process_matches(source_context)
    except (OSError, ValueError, TypeError):
        source_matches = False
    if not source_matches:
        return ChildWorkflowResult(
            ChildWorkflowState.BLOCKED,
            "Source identity does not match the current operating-system process.",
        )
    if not transition_action.prerequisite_fact_ids:
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, "Transition prerequisites are absent.")
    if not set(transition_action.prerequisite_fact_ids).issubset(verified_prerequisite_ids):
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, "Transition prerequisites are unverified.")
    if transition_action.name not in policy_engine.registered_actions():
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, "Transition action is not registered.")

    # The launcher executes the helper, not the action through SecureExecutor.
    # Require a one-to-one binding to the action evaluated by policy.
    if (
        transition_action.executable != helper_config.executable
        or tuple(transition_action.arguments) != helper_config.arguments
    ):
        return ChildWorkflowResult(
            ChildWorkflowState.BLOCKED,
            "Approved transition action does not match the reviewed child launcher configuration.",
        )

    decision = policy_engine.evaluate(
        transition_action,
        privilege_context=source_context,
        verified_prerequisite_ids=verified_prerequisite_ids,
    )
    if not decision.allowed:
        return ChildWorkflowResult(ChildWorkflowState.BLOCKED, decision.reason)

    # Recheck immediately before launching to narrow the identity-change window.
    try:
        source_matches = current_process_matches(source_context)
    except (OSError, ValueError, TypeError):
        source_matches = False
    if not source_matches:
        return ChildWorkflowResult(
            ChildWorkflowState.BLOCKED,
            "Source identity changed before child launch.",
        )

    isolated_store = EvidenceStore()
    try:
        with launch_child(helper_config) as child:
            evidence_result = ingest_child_process_status(
                child=child,
                evidence_store=isolated_store,
                parent_context_id=source_context.identifier,
            )
    except (ChildLaunchError, ChildEvidenceError, OSError, ValueError) as exc:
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
