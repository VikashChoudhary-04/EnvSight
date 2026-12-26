
"""EnvSight — authorized sudo transition preflight.

Coordinate the existing trusted transition registry, operator authorization,
prerequisite assessment, prepared child endpoint, and exact-command sudo
permission verification.

This module does not execute sudo or launch the prepared child.

Security boundaries:

- Only the exact registered transition.sudo.root method is accepted.
- The method must target effective UID zero.
- Every required prerequisite must be verified.
- The final child command is constructed before the sudo policy query.
- Sudo policy inspection targets root explicitly and is noninteractive.
- A permission result must match the exact prepared command.
- Failed or inconclusive checks close the prepared endpoint.
- Successful preflight results are observations, not execution grants.
- A prepared command must not be reused as an authorization token.
- Execution-time checks and effective-UID verification remain mandatory.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .child_launcher import (
    ChildLaunchConfig,
    PreparedChildSession,
    prepare_child_session,
)
from .policy import InspectionPolicy
from .sudo_command_authorization import (
    ExactSudoCommand,
    ROOT_TARGET_UID,
    ROOT_TARGET_USER,
    SudoCommandPermissionResult,
    SudoCommandPermissionVerifier,
    TRUSTED_SUDO_METHOD_ID,
)
from .transition_authorization import (
    build_authorized_prerequisite_verifier,
)
from .transition_methods import (
    TransitionMethod,
    TransitionStrategy,
    build_default_transition_registry,
)
from .transition_prerequisites import (
    TransitionPrerequisiteAssessment,
)


class SudoPreflightState(str, Enum):
    """Outcome of an authorized sudo transition preflight."""

    READY = "ready"
    BLOCKED = "blocked"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class SudoPreflightResult:
    """Immutable observations from one preflight attempt.

    READY does not mean that sudo has executed or that effective root
    identity has been established.
    """

    state: SudoPreflightState
    reason: str
    method_id: str
    prerequisites: TransitionPrerequisiteAssessment
    permission: SudoCommandPermissionResult | None = None

    @property
    def ready(self) -> bool:
        """Whether preflight checks succeeded at inspection time."""

        return self.state == SudoPreflightState.READY

    @property
    def root_transition_verified(self) -> bool:
        """Preflight never proves successful privilege acquisition."""

        return False


class SudoTransitionPreflight:
    """Own one prepared endpoint and its non-executing verification.

    The object is single-use. The prepared endpoint is retained only
    while a successful preflight object remains open.

    This class intentionally exposes no method that launches sudo.
    """

    def __init__(
        self,
        policy: InspectionPolicy,
        config: ChildLaunchConfig,
    ) -> None:
        if not isinstance(policy, InspectionPolicy):
            raise TypeError("An InspectionPolicy is required.")

        if not isinstance(config, ChildLaunchConfig):
            raise TypeError("A ChildLaunchConfig is required.")

        self._policy = policy
        self._config = config
        self._prepared: PreparedChildSession | None = None
        self._result: SudoPreflightResult | None = None
        self._attempted = False
        self._closed = False

    @property
    def result(self) -> SudoPreflightResult | None:
        """Return the last preflight observation, if available."""

        return self._result

    @property
    def closed(self) -> bool:
        """Whether this preflight object has been closed."""

        return self._closed

    @property
    def exact_command(self) -> ExactSudoCommand:
        """Expose the exact prepared target command while READY."""

        if (
            self._closed
            or self._result is None
            or not self._result.ready
            or self._prepared is None
        ):
            raise RuntimeError(
                "No verified prepared command is available."
            )

        command = self._prepared.exact_command

        return ExactSudoCommand(
            executable=command[0],
            arguments=tuple(command[1:]),
        )

    def inspect(self) -> SudoPreflightResult:
        """Perform one bounded preflight without executing sudo.

        A failed inspection consumes this preflight object. A successful
        inspection retains its prepared endpoint until close().

        The returned result is not an authorization token.
        """

        if self._attempted or self._closed:
            raise RuntimeError(
                "Sudo transition preflight is single-use."
            )

        self._attempted = True

        registry = build_default_transition_registry()
        method = registry.get(TRUSTED_SUDO_METHOD_ID)

        if method is None:
            self._closed = True
            raise RuntimeError(
                "The trusted sudo transition method is unavailable."
            )

        prerequisites = (
            build_authorized_prerequisite_verifier(
                self._policy
            ).assess(method)
        )

        def outcome(
            state: SudoPreflightState,
            reason: str,
            permission: SudoCommandPermissionResult | None = None,
        ) -> SudoPreflightResult:
            return SudoPreflightResult(
                state=state,
                reason=reason,
                method_id=method.identifier,
                prerequisites=prerequisites,
                permission=permission,
            )

        try:
            if not self._trusted_method(method):
                self._result = outcome(
                    SudoPreflightState.BLOCKED,
                    "The transition method is not the trusted root definition.",
                )
                return self._result

            if not prerequisites.eligible:
                state = (
                    SudoPreflightState.BLOCKED
                    if prerequisites.blocked
                    else SudoPreflightState.INCONCLUSIVE
                )

                self._result = outcome(
                    state,
                    "Required transition prerequisites are not verified.",
                )
                return self._result

            # Preparation occurs only after the trusted method and
            # required environmental prerequisites have passed.
            self._prepared = prepare_child_session(
                self._config
            )

            argv = self._prepared.exact_command

            command = ExactSudoCommand(
                executable=argv[0],
                arguments=tuple(argv[1:]),
            )

            permission = SudoCommandPermissionVerifier(
                self._policy
            ).inspect(method, command)

            # Verify that the inspection result is bound to the exact
            # command and target identity we requested.
            matching = (
                permission.method_id == method.identifier
                and permission.command == command
                and permission.target_uid == ROOT_TARGET_UID
                and permission.target_user == ROOT_TARGET_USER
            )

            if not matching:
                self._result = outcome(
                    SudoPreflightState.INCONCLUSIVE,
                    "Sudo permission evidence does not match the request.",
                )
                return self._result

            if not permission.permitted:
                self._result = outcome(
                    SudoPreflightState.BLOCKED,
                    "Exact-command sudo permission was not established.",
                    permission,
                )
                return self._result

            self._result = outcome(
                SudoPreflightState.READY,
                (
                    "Prerequisites and exact-command sudo policy "
                    "passed inspection. Execution remains unverified."
                ),
                permission,
            )

            return self._result

        except Exception:
            # An unexpected verifier or preparation failure must not
            # leave a reusable endpoint or a successful result.
            self._result = outcome(
                SudoPreflightState.INCONCLUSIVE,
                "Sudo transition preflight could not complete safely.",
            )
            return self._result

        finally:
            if self._result is None or not self._result.ready:
                self.close()

    @staticmethod
    def _trusted_method(method: TransitionMethod) -> bool:
        """Require the exact enabled built-in sudo root definition."""

        registered = build_default_transition_registry().get(
            TRUSTED_SUDO_METHOD_ID
        )

        return (
            registered is not None
            and registered == method
            and method.enabled
            and method.identifier == TRUSTED_SUDO_METHOD_ID
            and method.strategy == TransitionStrategy.SUDO
            and type(method.target_uid) is int
            and method.target_uid == ROOT_TARGET_UID
            and method.supports_interactive_session
        )

    def close(self) -> None:
        """Discard the prepared endpoint and prevent further inspection."""

        if self._closed:
            return

        self._closed = True

        if self._prepared is not None:
            try:
                self._prepared.close()
            finally:
                self._prepared = None

    def __enter__(self) -> "SudoTransitionPreflight":
        if self._closed:
            raise RuntimeError(
                "Sudo transition preflight is already closed."
            )

        return self

    def __exit__(
        self,
        exc_type: object,
        exc: object,
        tb: object,
    ) -> None:
        self.close()
