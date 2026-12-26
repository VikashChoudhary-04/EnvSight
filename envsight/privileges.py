"""EnvSight — Privilege Context and Transition Coordination.

Capture the current process identity, evaluate trusted privilege-transition
methods, enforce transition policy, and record independently verified child
contexts.

The module supports two separate workflows:

1. Legacy registered-action coordination through SecureExecutor.
2. Catalog-based transition assessment through the method registry,
   prerequisite verifier, and method-aware policy engine.

Catalog assessment never launches commands or changes privileges. A method
that passes all checks remains INCONCLUSIVE until an independently verified
execution establishes the requested privileged context.

Security principles:

- Discovery findings are not executable authority.
- Transition methods must match trusted built-in definitions.
- Method authorization and prerequisite verification are separate checks.
- The starting privilege context must match the current process.
- A successful subprocess does not elevate its parent.
- Claimed child identity is not proof of actual effective UID.
- A verification record does not establish a reusable privileged session.
- Collection requires separate same-context verification and authorization.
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
from .transition_methods import (
    TransitionMethod,
    TransitionMethodRegistry,
    build_default_transition_registry,
)
from .transition_prerequisites import (
    TransitionPrerequisiteAssessment,
    TransitionPrerequisiteVerifier,
)


class TransitionState(str, Enum):
    """Describe the outcome of a privilege-transition operation."""

    NOT_ATTEMPTED = "not_attempted"
    BLOCKED = "blocked"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    VERIFIED_CHILD_CONTEXT = "verified_child_context"


@dataclass(frozen=True, slots=True)
class PrivilegeVerification:
    """Independently supplied child-context verification.

    A trusted verifier must inspect the actual child execution context,
    rather than infer identity from arbitrary command output.

    A one-shot process does not establish a reusable collection session.
    """

    action_id: str
    execution_id: str
    context: PrivilegeContext
    verification_source: str
    same_context_collection_available: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.action_id, str) or not self.action_id.strip():
            raise ValueError("Verification action ID is required.")

        if not isinstance(self.execution_id, str) or not self.execution_id.strip():
            raise ValueError("Verification execution ID is required.")

        if (
            not isinstance(self.verification_source, str)
            or not self.verification_source.strip()
        ):
            raise ValueError(
                "An independent verification source is required."
            )

        if not isinstance(self.context, PrivilegeContext):
            raise TypeError(
                "Verification context must be a PrivilegeContext."
            )

        if not isinstance(self.same_context_collection_available, bool):
            raise TypeError(
                "Collection availability must be boolean."
            )


@dataclass(frozen=True, slots=True)
class TransitionResult:
    """Record one authorization-aware transition outcome.

    The action_id field identifies either a registered InspectionAction
    or a catalog transition method.

    INCONCLUSIVE means that privileged execution has not been verified.
    """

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
    *,
    parent_context_id: str | None = None,
) -> PrivilegeContext:
    """Capture this process's identity using operating-system APIs."""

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


def current_process_matches(context: PrivilegeContext) -> bool:
    """Check that a verified context still describes this process."""

    if not isinstance(context, PrivilegeContext):
        return False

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
    """Identify a verified effective-UID-zero context, not authorize it."""

    return bool(
        context is not None
        and isinstance(context, PrivilegeContext)
        and context.verified
        and context.euid == 0
        and context.verification_method.strip()
    )


def _is_transition_action(
    policy_engine: PolicyEngine,
    action: InspectionAction,
) -> bool:
    """Confirm the action's trusted registration is a transition.

    The existing PolicyEngine stores RegisteredAction definitions in
    its internal registry. This compatibility check preserves the
    existing coordinator interface.

    PolicyEngine.evaluate still performs full authorization checks.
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
    """Coordinate authorized privilege-transition workflows.

    Existing InspectionAction attempts continue through SecureExecutor.

    Catalog methods are evaluated through the trusted transition registry
    and prerequisite verifier. Their assessment does not execute commands.

    The coordinator never assumes that the parent process became root.
    """

    def __init__(
        self,
        *,
        policy_engine: PolicyEngine,
        executor: SecureExecutor,
        source_context: PrivilegeContext,
        verifier: PrivilegeVerifier | None = None,
        method_registry: TransitionMethodRegistry | None = None,
        prerequisite_verifier: TransitionPrerequisiteVerifier | None = None,
    ) -> None:
        if not isinstance(policy_engine, PolicyEngine):
            raise TypeError("A PolicyEngine is required.")

        if not isinstance(source_context, PrivilegeContext):
            raise TypeError("A PrivilegeContext is required.")

        if (
            method_registry is not None
            and not isinstance(method_registry, TransitionMethodRegistry)
        ):
            raise TypeError(
                "Method registry must be a TransitionMethodRegistry."
            )

        if (
            prerequisite_verifier is not None
            and not isinstance(
                prerequisite_verifier,
                TransitionPrerequisiteVerifier,
            )
        ):
            raise TypeError(
                "Prerequisite verifier has an invalid type."
            )

        self.policy_engine = policy_engine
        self.executor = executor
        self.source_context = source_context
        self.verifier = verifier

        self.method_registry = (
            method_registry
            if method_registry is not None
            else build_default_transition_registry()
        )

        self.prerequisite_verifier = (
            prerequisite_verifier
            if prerequisite_verifier is not None
            else TransitionPrerequisiteVerifier()
        )

        self._lock = threading.RLock()

        # Registered-action results retain their original storage.
        self._results: dict[str, TransitionResult] = {}
        self._executions: dict[str, ExecutionRecord] = {}

        # Catalog-method assessments are separate from execution results.
        self._method_results: dict[str, TransitionResult] = {}
        self._method_assessments: dict[
            str, TransitionPrerequisiteAssessment
        ] = {}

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
        """Build and store a deterministic registered-action result."""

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

    def _method_result(
        self,
        *,
        method_id: str,
        state: TransitionState,
        reason: str,
    ) -> TransitionResult:
        """Store a catalog assessment without claiming execution."""

        result = TransitionResult(
            identifier=stable_identifier(
                "privilege_transition_method_assessment",
                method_id,
                state.value,
                self.source_context.identifier,
            ),
            action_id=method_id,
            state=state,
            source_context_id=self.source_context.identifier,
            reason=reason,
            collection_available=False,
        )

        self._method_results[method_id] = result
        return result

    def assess_method(
        self,
        method_id: str,
    ) -> TransitionResult:
        """Evaluate a trusted transition method without executing it.

        The method must exist in the trusted built-in registry and match
        the exact registered definition.

        Prerequisites are checked through the configured verifier.
        PolicyEngine independently validates the method, authorization,
        prerequisite results, and starting privilege context.

        A successful assessment is INCONCLUSIVE because no transition
        has been executed or independently verified.

        Assessment results are cached for this coordinator instance.
        """

        if not isinstance(method_id, str) or not method_id.strip():
            raise ValueError(
                "A transition method identifier is required."
            )

        with self._lock:
            existing = self._method_results.get(method_id)

            if existing is not None:
                return existing

            if not current_process_matches(self.source_context):
                self._statistics.blocked += 1

                return self._method_result(
                    method_id=method_id,
                    state=TransitionState.BLOCKED,
                    reason=(
                        "The starting privilege context does not "
                        "match the current process."
                    ),
                )

            method = self.method_registry.get(method_id)

            if method is None:
                self._statistics.blocked += 1

                return self._method_result(
                    method_id=method_id,
                    state=TransitionState.BLOCKED,
                    reason=(
                        "The requested transition method is not "
                        "registered."
                    ),
                )

            if not isinstance(method, TransitionMethod):
                self._statistics.blocked += 1

                return self._method_result(
                    method_id=method_id,
                    state=TransitionState.BLOCKED,
                    reason=(
                        "The registered transition definition "
                        "is invalid."
                    ),
                )

            # The policy engine performs the final exact comparison
            # against EnvSight's trusted built-in method definitions.
            if not method.enabled:
                self._statistics.blocked += 1

                return self._method_result(
                    method_id=method_id,
                    state=TransitionState.BLOCKED,
                    reason="The transition method is disabled.",
                )

            try:
                assessment = self.prerequisite_verifier.assess(method)
            except Exception:
                self._statistics.inconclusive += 1

                return self._method_result(
                    method_id=method_id,
                    state=TransitionState.INCONCLUSIVE,
                    reason=(
                        "Transition prerequisite verification "
                        "could not be completed."
                    ),
                )

            self._method_assessments[method_id] = assessment

            decision = self.policy_engine.evaluate_transition_method(
                method,
                prerequisite_assessment=assessment,
                privilege_context=self.source_context,
            )

            if not decision.allowed:
                self._statistics.blocked += 1

                return self._method_result(
                    method_id=method_id,
                    state=TransitionState.BLOCKED,
                    reason=decision.reason,
                )

            # Policy approval is not execution. The method must later
            # be handed to a separate reviewed execution mechanism.
            self._statistics.inconclusive += 1

            return self._method_result(
                method_id=method_id,
                state=TransitionState.INCONCLUSIVE,
                reason=(
                    "The transition method passed policy and "
                    "prerequisite checks. No privilege transition "
                    "was executed; an elevated context has not "
                    "been established."
                ),
            )

    def assess_registered_methods(
        self,
    ) -> tuple[TransitionResult, ...]:
        """Assess all enabled catalog methods in deterministic order."""

        results: list[TransitionResult] = []

        for method in self.method_registry.methods(enabled_only=True):
            results.append(self.assess_method(method.identifier))

        return tuple(results)

    def method_results(self) -> tuple[TransitionResult, ...]:
        """Return catalog-method assessment results in stable order."""

        with self._lock:
            return tuple(
                self._method_results[key]
                for key in sorted(self._method_results)
            )

    def method_assessments(
        self,
    ) -> tuple[TransitionPrerequisiteAssessment, ...]:
        """Return available prerequisite assessments in stable order."""

        with self._lock:
            return tuple(
                self._method_assessments[key]
                for key in sorted(self._method_assessments)
            )

    def attempt(
        self,
        action: InspectionAction,
        *,
        verified_prerequisite_ids: frozenset[str] = frozenset(),
    ) -> TransitionResult:
        """Attempt a registered transition once after all policy checks.

        This preserves the existing InspectionAction-based coordinator
        workflow. It does not automatically execute catalog methods.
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
                        "Independent child-context verification failed."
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

            if not isinstance(verification, PrivilegeVerification):
                self._statistics.inconclusive += 1

                return self._result(
                    action=action,
                    state=TransitionState.INCONCLUSIVE,
                    reason=(
                        "The verifier returned an invalid "
                        "verification record."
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
                        "The child-context verification record did "
                        "not satisfy identity and lineage requirements."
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
                    "A trusted verifier reported a privileged child "
                    "context. Collection remains subject to separate "
                    "policy and session checks."
                ),
                execution=execution,
                target_context=child,
                collection_available=available,
            )

    def results(self) -> tuple[TransitionResult, ...]:
        """Return registered-action transition outcomes in stable order."""

        with self._lock:
            return tuple(
                self._results[key]
                for key in sorted(self._results)
            )

    def executions(self) -> tuple[ExecutionRecord, ...]:
        """Return underlying registered-action execution records."""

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
