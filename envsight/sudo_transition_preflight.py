"""EnvSight — authorized sudo transition preflight.

Coordinate the trusted transition registry, operator authorization,
prerequisite assessment, prepared child endpoint, and exact-command
sudo permission verification.

This module never launches sudo or executes the prepared child.

Security boundaries:

- Only the trusted transition.sudo.root method is accepted.
- The registered method must target effective UID zero.
- Every required prerequisite must be verified.
- The final helper command is prepared before sudo policy inspection.
- Sudo permission inspection is exact-command and noninteractive.
- Permission evidence must match the prepared command and root target.
- Failed or inconclusive inspections discard the prepared endpoint.
- Successful preflight results are observations, not execution grants.
- Reading exact_command never transfers endpoint ownership.
- Endpoint transfer is single-use and requires a live READY session.
- A failed transfer closes any endpoint still owned by this preflight.
- A successful transfer permanently closes the preflight object.
- The receiving executor owns and must close the transferred endpoint.
- Execution-time authorization, effective UID, and provenance checks
  remain mandatory.

The transfer API is a resource-management boundary, not permission
to execute sudo or acquire privileged access.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .child_launcher import (
    ChildLaunchConfig,
    PreparedChildSession,
    PreparedSessionState,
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
    """Outcome of one authorized sudo transition preflight."""

    READY = "ready"
    BLOCKED = "blocked"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class SudoPreflightResult:
    """Immutable observations from one non-executing preflight.

    READY means prerequisite and permission inspection succeeded
    at inspection time.

    READY does not prove execution, effective root identity,
    or successful privilege acquisition.
    """

    state: SudoPreflightState
    reason: str
    method_id: str
    prerequisites: TransitionPrerequisiteAssessment
    permission: SudoCommandPermissionResult | None = None

    @property
    def ready(self) -> bool:
        """Whether the inspection completed with READY status."""

        return self.state == SudoPreflightState.READY

    @property
    def root_transition_verified(self) -> bool:
        """A preflight never proves a successful root transition."""

        return False


class SudoTransitionPreflight:
    """Own one prepared endpoint and its non-executing verification.

    The preflight may be inspected once.

    A successful inspection retains its endpoint until close()
    discards it or take_prepared_session() transfers ownership.

    After a successful transfer, the caller owns the endpoint and
    must close it if subsequent authorization or execution fails.

    This class never executes sudo.
    """

    def __init__(
        self,
        policy: InspectionPolicy,
        config: ChildLaunchConfig,
    ) -> None:
        if not isinstance(policy, InspectionPolicy):
            raise TypeError(
                "An InspectionPolicy is required."
            )

        if not isinstance(config, ChildLaunchConfig):
            raise TypeError(
                "A ChildLaunchConfig is required."
            )

        self._policy = policy
        self._config = config

        self._prepared: PreparedChildSession | None = None
        self._result: SudoPreflightResult | None = None

        self._attempted = False
        self._closed = False
        self._transferred = False

    @property
    def result(self) -> SudoPreflightResult | None:
        """Return the last preflight observation, if available."""

        return self._result

    @property
    def closed(self) -> bool:
        """Whether the preflight is permanently closed."""

        return self._closed

    @property
    def transferred(self) -> bool:
        """Whether endpoint ownership has been transferred."""

        return self._transferred

    def _require_ready_prepared(self) -> PreparedChildSession:
        """Return the owned endpoint after basic READY checks.

        Reading a prepared command does not require inspecting
        the endpoint's internal lifecycle state.

        This preserves the original inspection contract and permits
        isolated tests to supply a mock endpoint with exact_command.

        The stricter concrete endpoint checks are performed only
        when take_prepared_session() transfers ownership.
        """

        if (
            self._closed
            or self._transferred
            or not self._attempted
            or self._result is None
            or not self._result.ready
            or self._prepared is None
        ):
            raise RuntimeError(
                "No verified prepared command is available."
            )

        return self._prepared

    @staticmethod
    def _command_from_prepared(
        prepared: PreparedChildSession,
    ) -> ExactSudoCommand:
        """Construct an immutable command from the prepared argv."""

        argv = prepared.exact_command

        return ExactSudoCommand(
            executable=argv[0],
            arguments=tuple(argv[1:]),
        )

    @property
    def exact_command(self) -> ExactSudoCommand:
        """Expose the inspected command without transferring ownership.

        This preserves the existing public preflight behavior.

        The command is an observation, not an execution grant.
        """

        prepared = self._require_ready_prepared()

        return self._command_from_prepared(prepared)

    def inspect(self) -> SudoPreflightResult:
        """Perform one bounded preflight without executing sudo.

        Failed or inconclusive inspections consume the preflight.

        A successful inspection retains the prepared endpoint until
        close() or take_prepared_session().

        The result is not an execution authorization token.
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
            """Construct evidence for this exact method and assessment."""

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
                    (
                        "The transition method is not the "
                        "trusted root definition."
                    ),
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
                    (
                        "Required transition prerequisites "
                        "are not verified."
                    ),
                )
                return self._result

            # The exact socket path must exist before sudo policy
            # inspection constructs its command-specific query.
            self._prepared = prepare_child_session(
                self._config
            )

            command = self._command_from_prepared(
                self._prepared
            )

            permission = SudoCommandPermissionVerifier(
                self._policy
            ).inspect(method, command)

            matching = (
                permission.method_id == method.identifier
                and permission.command == command
                and type(permission.target_uid) is int
                and permission.target_uid == ROOT_TARGET_UID
                and permission.target_user == ROOT_TARGET_USER
            )

            if not matching:
                self._result = outcome(
                    SudoPreflightState.INCONCLUSIVE,
                    (
                        "Sudo permission evidence does not "
                        "match the request."
                    ),
                )
                return self._result

            if not permission.permitted:
                self._result = outcome(
                    SudoPreflightState.BLOCKED,
                    (
                        "Exact-command sudo permission "
                        "was not established."
                    ),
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
            # Never preserve a reusable endpoint after unexpected
            # preparation or permission-verifier failures.
            self._result = outcome(
                SudoPreflightState.INCONCLUSIVE,
                (
                    "Sudo transition preflight could not "
                    "complete safely."
                ),
            )
            return self._result

        finally:
            if (
                self._result is None
                or not self._result.ready
            ):
                self.close()

    def take_prepared_session(self) -> PreparedChildSession:
        """Transfer the live READY endpoint exactly once.

        A successful transfer requires:

        - A completed READY preflight.
        - A concrete PreparedChildSession instance.
        - A live endpoint in PREPARED state.
        - Exact command equality with the inspected permission.
        - Matching trusted method and root target identity.
        - Verified prerequisites recorded by this preflight.

        On success, this object becomes closed and the caller owns
        the prepared session.

        On failure, any endpoint still owned here is discarded.

        This does not refresh authorization or execute sudo.
        """

        try:
            prepared = self._require_ready_prepared()

            # Only actual prepared sessions may cross the ownership
            # boundary. Mock objects remain suitable for the
            # non-executing inspect() and exact_command APIs.
            if not isinstance(
                prepared,
                PreparedChildSession,
            ):
                raise RuntimeError(
                    "Endpoint transfer requires a concrete "
                    "prepared child session."
                )

            if (
                prepared.closed
                or prepared.state
                != PreparedSessionState.PREPARED
            ):
                raise RuntimeError(
                    "Prepared endpoint is no longer transferable."
                )

            result = self._result

            if result is None:
                raise RuntimeError(
                    "Preflight evidence is unavailable."
                )

            permission = result.permission

            if (
                not isinstance(
                    permission,
                    SudoCommandPermissionResult,
                )
                or not permission.permitted
            ):
                raise RuntimeError(
                    "Verified sudo permission evidence is unavailable."
                )

            registry = build_default_transition_registry()
            method = registry.get(TRUSTED_SUDO_METHOD_ID)

            if (
                method is None
                or not self._trusted_method(method)
                or result.method_id != method.identifier
                or result.prerequisites.method_id
                != method.identifier
                or not result.prerequisites.eligible
            ):
                raise RuntimeError(
                    "Trusted transition prerequisites no longer match."
                )

            command = self._command_from_prepared(
                prepared
            )

            if (
                permission.method_id != method.identifier
                or permission.command != command
                or type(permission.target_uid) is not int
                or permission.target_uid != ROOT_TARGET_UID
                or permission.target_user != ROOT_TARGET_USER
            ):
                raise RuntimeError(
                    "Prepared command does not match sudo evidence."
                )

            # All ownership-transfer checks have passed.
            #
            # Transfer the exact object that was prepared and
            # inspected, without constructing a replacement socket.
            self._prepared = None
            self._transferred = True
            self._closed = True

            return prepared

        except Exception:
            # A rejected transfer must not leave an endpoint
            # available for another attempt.
            self.close()
            raise

    @staticmethod
    def _trusted_method(
        method: TransitionMethod,
    ) -> bool:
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
        """Discard an owned endpoint and prevent further inspection.

        Closing after a successful transfer does not close the
        endpoint now owned by the receiving caller.
        """

        if self._closed:
            return

        self._closed = True

        prepared = self._prepared
        self._prepared = None

        if prepared is not None:
            prepared.close()

    def __enter__(self) -> "SudoTransitionPreflight":
        """Enter the single-use preflight ownership scope."""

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
        """Discard any endpoint not transferred to another owner."""

        self.close()
