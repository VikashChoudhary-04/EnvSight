"""EnvSight — Privilege Context and Transition Coordination.

Capture current process identity, enforce explicitly authorized transitions,
and record independently verified child contexts without assuming that a
successful subprocess elevated the parent process.

This module does not provide exploitation payloads, arbitrary command
execution, or a reusable privileged child session. A verification record alone
does not authorize collection in a different process.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from .executor import SecureExecutor
from .models import (
    ActionStatus,
    ExecutionRecord,
    InspectionAction,
    PrivilegeContext,
    stable_identifier,
)
from .policy import ActionClass, PolicyEngine


class TransitionState(str, Enum):
    """Describe the outcome of a privilege transition attempt."""

    NOT_ATTEMPTED = "not_attempted"
    BLOCKED = "blocked"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    VERIFIED_CHILD_CONTEXT = "verified_child_context"


@dataclass(frozen=True, slots=True)
class PrivilegeVerification:
    """Independently supplied child-context verification.

    A trusted verifier must inspect the actual child execution context, not
    infer identity from arbitrary stdout. A one-shot process does not establish
    a reusable collection session.
    """

    action_id: str
    execution_id: str
    context: PrivilegeContext
    verification_source: str
    same_context_collection_available: bool = False

    def __post_init__(self) -> None:
        if not self.action_id.strip():
            raise ValueError("Verification action ID is required.")
        if not self.execution_id.strip():
            raise ValueError("Verification execution ID is required.")
        if not self.verification_source.strip():
            raise ValueError("An independent verification source is required.")


@dataclass(frozen=True, slots=True)
class TransitionResult:
    """Record one authorization-aware transition outcome."""

    identifier: str
    action_id: str
    state: TransitionState
    source_context_id: str
    target_context_id: str | None = None
    execution_id: str | None = None
    reason: str = ""
    collection_available: bool = False


@dataclass(slots=True)
class PrivilegeStatistics:
    """Summarize transition coordination within one run."""

    attempted: int = 0
    blocked: int = 0
    failed: int = 0
    inconclusive: int = 0
    verified_child_contexts: int = 0
    limitations: list[str] = field(default_factory=list)


PrivilegeVerifier = Callable[
    [InspectionAction, ExecutionRecord, PrivilegeContext],
    PrivilegeVerification | None,
]


def capture_current_privilege_context(
    *, parent_context_id: str | None = None,
) -> PrivilegeContext:
    """Capture this process's identity using operating-system APIs."""
    uid = os.getuid()
    euid = os.geteuid()
    gid = os.getgid()
    egid = os.getegid()
    groups = tuple(sorted(set(os.getgroups())))
    identifier = stable_identifier(
        "privilege_context", os.getpid(), uid, euid, gid, egid,
        list(groups), parent_context_id,
    )
    return PrivilegeContext(
        identifier=identifier,
        uid=uid,
        euid=euid,
        gid=gid,
        egid=egid,
        groups=groups,
        verification_method="kernel_process_identity",
        verified=True,
        parent_context_id=parent_context_id,
    )


def current_process_matches(context: PrivilegeContext) -> bool:
    """Check that a verified context still describes this process."""
    if not context.verified:
        return False
    if context.verification_method != "kernel_process_identity":
        return False
    return (
        context.uid == os.getuid()
        and context.euid == os.geteuid()
        and context.gid == os.getgid()
        and context.egid == os.getegid()
        and tuple(sorted(context.groups))
        == tuple(sorted(set(os.getgroups())))
    )


def is_verified_privileged_context(
    context: PrivilegeContext | None,
) -> bool:
    """Identify a verified effective-UID-zero context; do not authorize it."""
    return bool(
        context is not None
        and context.verified
        and context.euid == 0
        and context.verification_method.strip()
    )


def _is_transition_action(
    policy_engine: PolicyEngine,
    action: InspectionAction,
) -> bool:
    """Confirm the action's trusted registration is a transition.

    ``registered_actions()`` returns names, not RegisteredAction objects.
    Resolve the matching registration from the policy engine's internal
    trusted registry without changing the public API. Full authorization is
    still independently enforced by PolicyEngine.evaluate and the executor.
    """
    if action.name not in policy_engine.registered_actions():
        return False
    registered = policy_engine._actions.get(action.name)
    return bool(
        registered is not None
        and registered.executable == action.executable
        and registered.action_class == ActionClass.PRIVILEGE_TRANSITION
    )


class PrivilegeCoordinator:
    """Coordinate one-time, approved privilege-transition attempts.

    The coordinator does not elevate the parent process. A trusted verifier
    may report a child context, but only a separate authenticated, live child
    session can actually perform collection in that context.
    """

    def __init__(
        self,
        *,
        policy_engine: PolicyEngine,
        executor: SecureExecutor,
        source_context: PrivilegeContext,
        verifier: PrivilegeVerifier | None = None,
    ) -> None:
        self.policy_engine = policy_engine
        self.executor = executor
        self.source_context = source_context
        self.verifier = verifier
        self._lock = threading.RLock()
        self._results: dict[str, TransitionResult] = {}
        self._executions: dict[str, ExecutionRecord] = {}
        self._verified_contexts: dict[str, PrivilegeContext] = {}
        self._statistics = PrivilegeStatistics()

    def _result(
        self,
        *,
        action: InspectionAction,
        state: TransitionState,
        reason: str,
        execution: ExecutionRecord | None = None,
        target_context: PrivilegeContext | None = None,
        collection_available: bool = False,
    ) -> TransitionResult:
        """Build and store a deterministic transition result."""
        result = TransitionResult(
            identifier=stable_identifier(
                "privilege_transition_result",
                action.identifier,
                state.value,
                self.source_context.identifier,
            ),
            action_id=action.identifier,
            state=state,
            source_context_id=self.source_context.identifier,
            target_context_id=(
                target_context.identifier if target_context is not None else None
            ),
            execution_id=(execution.identifier if execution is not None else None),
            reason=reason,
            collection_available=collection_available,
        )
        self._results[action.identifier] = result
        if execution is not None:
            self._executions[action.identifier] = execution
        return result

    def attempt(
        self,
        action: InspectionAction,
        *,
        verified_prerequisite_ids: frozenset[str] = frozenset(),
    ) -> TransitionResult:
        """Attempt a registered transition once after all policy checks."""
        with self._lock:
            existing = self._results.get(action.identifier)
            if existing is not None:
                return existing

            if not current_process_matches(self.source_context):
                self._statistics.blocked += 1
                return self._result(
                    action=action,
                    state=TransitionState.BLOCKED,
                    reason=(
                        "The source privilege context is not verified "
                        "against the current process."
                    ),
                )

            if not action.approved:
                self._statistics.blocked += 1
                return self._result(
                    action=action,
                    state=TransitionState.BLOCKED,
                    reason="The transition action is not approved.",
                )

            if not _is_transition_action(self.policy_engine, action):
                self._statistics.blocked += 1
                return self._result(
                    action=action,
                    state=TransitionState.BLOCKED,
                    reason=(
                        "The action is not registered as an approved "
                        "privilege-transition method."
                    ),
                )

            if not action.prerequisite_fact_ids:
                self._statistics.blocked += 1
                return self._result(
                    action=action,
                    state=TransitionState.BLOCKED,
                    reason=(
                        "Privilege transitions require explicit "
                        "verified prerequisites."
                    ),
                )

            if not set(action.prerequisite_fact_ids).issubset(
                verified_prerequisite_ids
            ):
                self._statistics.blocked += 1
                return self._result(
                    action=action,
                    state=TransitionState.BLOCKED,
                    reason=(
                        "One or more required prerequisite facts "
                        "have not been verified."
                    ),
                )

            decision = self.policy_engine.evaluate(
                action,
                privilege_context=self.source_context,
                verified_prerequisite_ids=verified_prerequisite_ids,
            )
            if not decision.allowed:
                self._statistics.blocked += 1
                return self._result(
                    action=action,
                    state=TransitionState.BLOCKED,
                    reason=decision.reason,
                )

            self._statistics.attempted += 1
            execution = self.executor.execute(
                action,
                privilege_context=self.source_context,
                verified_prerequisite_ids=verified_prerequisite_ids,
            )

            if execution.status != ActionStatus.SUCCESS:
                if execution.status == ActionStatus.BLOCKED:
                    self._statistics.blocked += 1
                    state = TransitionState.BLOCKED
                else:
                    self._statistics.failed += 1
                    state = TransitionState.FAILED
                return self._result(
                    action=action,
                    state=state,
                    reason=(
                        "The approved transition action did not "
                        "complete successfully."
                    ),
                    execution=execution,
                )

            if self.verifier is None:
                self._statistics.inconclusive += 1
                return self._result(
                    action=action,
                    state=TransitionState.INCONCLUSIVE,
                    reason=(
                        "The action completed, but no independent "
                        "child-context verifier is configured."
                    ),
                    execution=execution,
                )

            try:
                verification = self.verifier(
                    action, execution, self.source_context
                )
            except Exception:
                self._statistics.inconclusive += 1
                return self._result(
                    action=action,
                    state=TransitionState.INCONCLUSIVE,
                    reason="Independent child-context verification failed.",
                    execution=execution,
                )

            if verification is None:
                self._statistics.inconclusive += 1
                return self._result(
                    action=action,
                    state=TransitionState.INCONCLUSIVE,
                    reason=(
                        "No independently verified child "
                        "context was established."
                    ),
                    execution=execution,
                )

            child = verification.context
            if (
                verification.action_id != action.identifier
                or verification.execution_id != execution.identifier
                or not is_verified_privileged_context(child)
                or child.identifier == self.source_context.identifier
                or child.parent_context_id != self.source_context.identifier
                or not verification.verification_source.strip()
            ):
                self._statistics.inconclusive += 1
                return self._result(
                    action=action,
                    state=TransitionState.INCONCLUSIVE,
                    reason=(
                        "The child-context verification record did not "
                        "satisfy identity and lineage requirements."
                    ),
                    execution=execution,
                )

            self._verified_contexts[child.identifier] = child
            self._statistics.verified_child_contexts += 1
            available = verification.same_context_collection_available
            return self._result(
                action=action,
                state=TransitionState.VERIFIED_CHILD_CONTEXT,
                reason=(
                    "A trusted verifier reported a privileged child context. "
                    "Collection remains subject to separate policy "
                    "and session checks."
                ),
                execution=execution,
                target_context=child,
                collection_available=available,
            )

    def results(self) -> tuple[TransitionResult, ...]:
        """Return transition outcomes in stable order."""
        with self._lock:
            return tuple(self._results[key] for key in sorted(self._results))

    def executions(self) -> tuple[ExecutionRecord, ...]:
        """Return the underlying execution records."""
        with self._lock:
            return tuple(self._executions[key] for key in sorted(self._executions))

    def verified_contexts(self) -> tuple[PrivilegeContext, ...]:
        """Return independently reported child contexts."""
        with self._lock:
            return tuple(
                self._verified_contexts[key] for key in sorted(self._verified_contexts)
            )

    def statistics(self) -> PrivilegeStatistics:
        """Return a defensive copy of transition statistics."""
        with self._lock:
            return PrivilegeStatistics(
                attempted=self._statistics.attempted,
                blocked=self._statistics.blocked,
                failed=self._statistics.failed,
                inconclusive=self._statistics.inconclusive,
                verified_child_contexts=self._statistics.verified_child_contexts,
                limitations=list(self._statistics.limitations),
            )
