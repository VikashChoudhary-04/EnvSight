"""EnvSight — trusted transition authorization evidence.

Bind privilege-transition authorization to the current inspection policy.

This module verifies whether a transition method belongs to the explicit
authorization scope declared for an Extended privilege assessment.

It does not execute commands, invoke sudo, or establish privileged sessions.

Important distinctions:

- Operator authorization is not operating-system authorization.
- A policy declaration does not prove that sudo permits root access.
- An authorization result is bound to an exact transition method.
- Unregistered or modified method definitions are rejected.
- Authorization evidence is not reusable across arbitrary policies.
- Failed or incomplete verification never becomes a positive result.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import OperationalProfile
from .policy import InspectionPolicy
from .transition_methods import (
    TransitionMethod,
    build_default_transition_registry,
)
from .transition_prerequisites import (
    AuthorizationEvidence,
    PrerequisiteState,
    TransitionPrerequisiteVerifier,
)


@dataclass(frozen=True, slots=True)
class AuthorizationScopeResult:
    """Describe an authorization-scope verification decision."""

    method_id: str
    state: PrerequisiteState
    reason: str
    source: str
    reference: str

    @property
    def permitted(self) -> bool:
        """Whether the declared assessment scope permits this method."""
        return self.state == PrerequisiteState.VERIFIED


class TransitionAuthorizationVerifier:
    """Verify transition methods against a fixed inspection policy.

    The policy is supplied by trusted application code.

    This verifier does not authenticate the operator or determine whether
    the operating system will permit a privileged transition.

    The policy's authorization declaration is assumed to have been
    established by the application at the run boundary.
    """

    def __init__(self, policy: InspectionPolicy) -> None:
        if not isinstance(policy, InspectionPolicy):
            raise TypeError("An InspectionPolicy is required.")

        self._policy = policy
        self._registry = build_default_transition_registry()

    def verify_scope(
        self,
        method: TransitionMethod,
    ) -> AuthorizationScopeResult:
        """Check a method against the exact declared authorization scope."""

        if not isinstance(method, TransitionMethod):
            raise TypeError("A TransitionMethod is required.")

        registered = self._registry.get(method.identifier)

        if registered is None or registered != method:
            return AuthorizationScopeResult(
                method_id=method.identifier,
                state=PrerequisiteState.BLOCKED,
                reason="Method is not an exact trusted registry definition.",
                source="envsight_transition_registry",
                reference=method.identifier,
            )

        if not registered.enabled:
            return AuthorizationScopeResult(
                method_id=method.identifier,
                state=PrerequisiteState.BLOCKED,
                reason="Transition method is disabled.",
                source="envsight_transition_registry",
                reference=method.identifier,
            )

        if (
            self._policy.profile != OperationalProfile.EXTENDED
            or self._policy.operation != "assess-privesc"
        ):
            return AuthorizationScopeResult(
                method_id=method.identifier,
                state=PrerequisiteState.BLOCKED,
                reason="Transition assessment requires Extended assess-privesc.",
                source="envsight_inspection_policy",
                reference=method.identifier,
            )

        authorization = self._policy.authorization

        if not authorization.permits_transition(method.identifier):
            return AuthorizationScopeResult(
                method_id=method.identifier,
                state=PrerequisiteState.BLOCKED,
                reason="Method is outside the declared authorization scope.",
                source="envsight_inspection_policy",
                reference=method.identifier,
            )

        return AuthorizationScopeResult(
            method_id=method.identifier,
            state=PrerequisiteState.VERIFIED,
            reason="Method is included in the declared assessment scope.",
            source=authorization.authorization_source,
            reference=authorization.authorization_reference,
        )

    def __call__(
        self,
        method: TransitionMethod,
    ) -> AuthorizationEvidence:
        """Provide scope evidence to the prerequisite verifier.

        A VERIFIED result confirms only the declared assessment scope,
        not sudo permissions or successful privilege acquisition.
        """

        result = self.verify_scope(method)

        return AuthorizationEvidence(
            method_id=result.method_id,
            state=result.state,
            source=result.source,
            reference=result.reference,
        )


def build_authorized_prerequisite_verifier(
    policy: InspectionPolicy,
) -> TransitionPrerequisiteVerifier:
    """Create a prerequisite verifier bound to an inspection policy.

    This integrates declared assessment authorization with the existing
    environmental prerequisite checks.

    Execution-time authorization and effective-UID verification remain
    separate responsibilities.
    """

    return TransitionPrerequisiteVerifier(
        authorization_verifier=TransitionAuthorizationVerifier(policy),
    )
