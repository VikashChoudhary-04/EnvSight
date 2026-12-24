
"""
EnvSight — Privilege Context and Transition Coordination.

This module manages the boundary between privilege assessment,
authorized transition attempts, and verified execution contexts.

Responsibilities:

- Capture and verify the current EnvSight process identity.
- Distinguish ordinary execution from privileged execution.
- Evaluate explicit transition authorization.
- Enforce policy and verified prerequisite requirements.
- Delegate approved actions to the secure executor.
- Record attempted, blocked, and inconclusive transitions.
- Require independent child-context verification.
- Reject unsupported privilege-elevation claims.
- Preserve privilege-context lineage.
- Continue safely when elevation cannot be established.

Security guarantees:

1. A successful command is not proof of elevated privileges.
2. A child process cannot elevate its parent process.
3. The parent process's UID is never changed by this module.
4. Privileged collection must run in the verified child context.
5. An unverified subprocess result cannot authorize collection.
6. Authorization is explicit and scoped to named transitions.
7. Every transition is checked by the existing policy engine.
8. Evidence cannot grant itself transition authorization.
9. Failed attempts do not trigger uncontrolled retries.
10. No passwords or authentication tokens are collected.

The module does not ship exploitation payloads or arbitrary
privilege-escalation commands.

An approved transition action must already be registered in
the inspection policy. The secure executor must independently
accept that action before it can run.

The default verifier does not infer privilege from command
output. A future trusted child-session implementation may
provide independent identity evidence and perform authorized
collection within that same execution context.

This separation prevents a common security mistake:

    "A privileged child command succeeded, therefore
     EnvSight itself is now privileged."

That statement is false unless the actual execution context
being used for further work has been independently verified.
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
from .policy import (
    ActionClass,
    PolicyEngine,
)


class TransitionState(str, Enum):
    """Describe the outcome of a privilege transition attempt."""

    NOT_ATTEMPTED = "not_attempted"
    BLOCKED = "blocked"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    VERIFIED_CHILD_CONTEXT = "verified_child_context"


@dataclass(frozen=True, slots=True)
class PrivilegeVerification:
    """
    Represent independently supplied child-context verification.

    A trusted verifier must obtain identity information from
    the actual child execution context.

    It must not construct a privileged context by interpreting
    arbitrary command output or trusting a claimed UID.

    same_context_collection_available:
        Whether the verified child context remains available
        to perform authorized collection. A one-shot subprocess
        that has already exited does not satisfy this property.

    The coordinator does not create a privileged session from
    this record. It only records the verifier's result.
    """

    action_id: str
    execution_id: str
    context: PrivilegeContext
    verification_source: str
    same_context_collection_available: bool = False

    def __post_init__(self) -> None:
        """Reject incomplete verification records."""
        if not self.action_id.strip():
            raise ValueError("Verification action ID is required.")

        if not self.execution_id.strip():
            raise ValueError("Verification execution ID is required.")

        if not self.verification_source.strip():
            raise ValueError(
                "An independent verification source is required."
            )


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


# A verifier is trusted application code that independently
# examines the execution context of an approved child action.
#
# Returning None means verification could not be established.
#
# This callback must not simply parse the action's stdout as
# proof of elevated identity.
PrivilegeVerifier = Callable[
    [InspectionAction, ExecutionRecord, PrivilegeContext],
    PrivilegeVerification | None,
]


def capture_current_privilege_context(
    *,
    parent_context_id: str | None = None,
) -> PrivilegeContext:
    """
    Capture the actual identity of the running EnvSight process.

    This is an operating-system identity query, not an
    assessment of whether the process can become privileged.

    On Linux, the numeric identifiers are provided directly
    by the kernel through the standard operating-system API.
    """
    uid = os.getuid()
    euid = os.geteuid()
    gid = os.getgid()
    egid = os.getegid()
    groups = tuple(sorted(set(os.getgroups())))

    identifier = stable_identifier(
        "privilege_context",
        os.getpid(),
        uid,
        euid,
        gid,
        egid,
        list(groups),
        parent_context_id,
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


def current_process_matches(
    context: PrivilegeContext,
) -> bool:
    """
    Check whether a context still describes this process.

    This check is intended for the local EnvSight process.
    It cannot verify the identity of a separate subprocess.

    A context must be marked verified and must match the
    kernel-reported current identity.
    """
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
    """
    Identify a verified context with effective UID zero.

    This function does not establish how the context was
    obtained or authorize operations within it.
    """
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
    """
    Check that an action is registered as a privilege transition.

    The policy engine still performs the full authorization,
    executable, argument, and resource checks.
    """
    for registered in policy_engine.registered_actions():
        if registered.name != action.name:
            continue

        return (
            registered.executable == action.executable
            and registered.action_class
            == ActionClass.PRIVILEGE_TRANSITION
        )

    return False


class PrivilegeCoordinator:
    """
    Coordinate approved privilege-transition attempts.

    The coordinator never changes the identity of the parent
    process and never treats stdout as proof of elevation.

    A trusted verifier may supply evidence of a separate child
    context. Deeper collection requires that the verified child
    session remain available and enforce the collection policy.

    A new coordinator should be created for each analysis run.
    """

    def __init__(
        self,
        *,
        policy_engine: PolicyEngine,
        executor: SecureExecutor,
        source_context: PrivilegeContext,
        verifier: PrivilegeVerifier | None = None,
    ) -> None:
        """Initialize transition coordination."""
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
                target_context.identifier
                if target_context is not None
                else None
            ),
            execution_id=(
                execution.identifier
                if execution is not None
                else None
            ),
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
        """
        Attempt one explicitly approved privilege transition.

        Execution is permitted only when:

        - The source context is verified.
        - The action is registered as a transition.
        - The action has explicit approval.
        - Its prerequisite facts have been verified.
        - The policy permits the named transition.
        - The secure executor accepts the action.

        No automatic retries are performed.

        A successful action remains inconclusive unless a
        trusted verifier independently establishes the identity
        of the child execution context.

        Even a verified child identity does not automatically
        mean a reusable privileged collection session exists.
        """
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
                        "The source privilege context is not "
                        "verified against the current process."
                    ),
                )

            if not action.approved:
                self._statistics.blocked += 1

                return self._result(
                    action=action,
                    state=TransitionState.BLOCKED,
                    reason="The transition action is not approved.",
                )

            if not _is_transition_action(
                self.policy_engine,
                action,
            ):
                self._statistics.blocked += 1

                return self._result(
                    action=action,
                    state=TransitionState.BLOCKED,
                    reason=(
                        "The action is not registered as an "
                        "approved privilege-transition method."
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

            # The secure executor performs an independent
            # policy check before launching the command.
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

            # Command success is not independent verification.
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
                    action,
                    execution,
                    self.source_context,
                )
            except Exception:
                self._statistics.inconclusive += 1

                return self._result(
                    action=action,
                    state=TransitionState.INCONCLUSIVE,
                    reason=(
                        "Independent child-context verification "
                        "failed."
                    ),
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
                or verification.execution_id
                != execution.identifier
                or not is_verified_privileged_context(child)
                or child.identifier
                == self.source_context.identifier
                or child.parent_context_id
                != self.source_context.identifier
                or not verification.verification_source.strip()
            ):
                self._statistics.inconclusive += 1

                return self._result(
                    action=action,
                    state=TransitionState.INCONCLUSIVE,
                    reason=(
                        "The child-context verification record "
                        "did not satisfy identity and lineage "
                        "requirements."
                    ),
                    execution=execution,
                )

            self._verified_contexts[child.identifier] = child
            self._statistics.verified_child_contexts += 1

            # This flag is supplied by a trusted verifier.
            # It does not create a session or grant collection
            # permissions on its own.
            available = (
                verification.same_context_collection_available
            )

            return self._result(
                action=action,
                state=TransitionState.VERIFIED_CHILD_CONTEXT,
                reason=(
                    "A trusted verifier reported a privileged "
                    "child context. Collection remains subject "
                    "to separate policy and session checks."
                ),
                execution=execution,
                target_context=child,
                collection_available=available,
            )

    def results(self) -> tuple[TransitionResult, ...]:
        """Return transition outcomes in stable order."""
        with self._lock:
            return tuple(
                self._results[key]
                for key in sorted(self._results)
            )

    def executions(self) -> tuple[ExecutionRecord, ...]:
        """Return the underlying execution records."""
        with self._lock:
            return tuple(
                self._executions[key]
                for key in sorted(self._executions)
            )

    def verified_contexts(self) -> tuple[PrivilegeContext, ...]:
        """Return independently reported child contexts."""
        with self._lock:
            return tuple(
                self._verified_contexts[key]
                for key in sorted(self._verified_contexts)
            )

    def statistics(self) -> PrivilegeStatistics:
        """Return a defensive copy of transition statistics."""
        with self._lock:
            return PrivilegeStatistics(
                attempted=self._statistics.attempted,
                blocked=self._statistics.blocked,
                failed=self._statistics.failed,
                inconclusive=self._statistics.inconclusive,
                verified_child_contexts=(
                    self._statistics.verified_child_contexts
                ),
                limitations=list(self._statistics.limitations),
            )
