"""EnvSight — authorized sudo transition preflight.

Coordinate the trusted transition registry, operator authorization,
prerequisite assessment, prepared child endpoint, and exact-command
sudo permission verification.

This module does not execute sudo or launch the prepared child.

Security boundaries:

- Only the exact registered transition.sudo.root method is accepted.
- The method must target effective UID zero.
- Every required prerequisite must be verified.
- The final child command is constructed before sudo policy inspection.
- Sudo policy inspection explicitly targets root and is noninteractive.
- Permission evidence must match the exact prepared command.
- Failed or inconclusive checks close the prepared endpoint.
- Successful preflight results are observations, not execution grants.
- A prepared command is never a transferable authorization token.
- A READY endpoint may be transferred only once.
- Transferring ownership permanently closes the preflight object.
- A failed transfer must not leave a reusable prepared endpoint.
- The receiving executor becomes responsible for closing the endpoint.
- Execution-time checks and effective-UID verification are mandatory.

The handoff API provides resource ownership transfer, not permission
to execute a command or acquire elevated privileges.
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
    """Outcome of an authorized sudo transition preflight."""

    READY = "ready"
    BLOCKED = "blocked"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class SudoPreflightResult:
    """Immutable observations from one preflight attempt.

    READY indicates that the prerequisites and sudo policy inspection
    passed at inspection time.

    It does not establish execution authorization, a successful
    privilege transition, or an authenticated elevated helper.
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

    The object is single-use.

    A successful inspect() retains the prepared endpoint until one
    of the following occurs:

    - close() discards the endpoint.
    - take_prepared_session() transfers endpoint ownership.

    After a successful transfer, the preflight is permanently closed
    and the receiving caller owns the prepared endpoint.

    The caller must close the transferred endpoint if it cannot
    proceed with the separately authorized execution lifecycle.

    No method in this class launches sudo.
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
        """Whether this preflight is permanently closed."""

        return self._closed

    @property
    def transferred(self) -> bool:
        """Whether prepared-session ownership was transferred."""

        return self._transferred

    @property
    def exact_command(self) -> ExactSudoCommand:
        """Expose the exact prepared command while preflight is READY.

        The returned command is an immutable description.

        It is not an authorization token, and obtaining it does not
        transfer ownership of the prepared endpoint.
        """

        prepared = self._require_ready_prepared()

        argv = prepared.exact_command

        return ExactSudoCommand(
            executable=argv[0],
            arguments=tuple(argv[1:]),
        )

    def _require_ready_prepared(self) -> PreparedChildSession:
        """Require a live, untransferred READY endpoint."""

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

        if (
            self._prepared.closed
            or self._prepared.state
            != PreparedSessionState.PREPARED
        ):
            raise RuntimeError(
                "Prepared session is no longer available."
            )

        return self._prepared

    def inspect(self) -> SudoPreflightResult:
        """Perform one bounded preflight without executing sudo.

        A failed inspection consumes this preflight object.

        A successful inspection retains its prepared endpoint until
        close() or take_prepared_session().

        The returned result is an observation, not an execution grant.
        """

        if self._attempted or self._closed:
            raise RuntimeError(
                "Sudo transition preflight is single-use."
            )

        self._attempted = True

        try:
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
                permission: (
                    SudoCommandPermissionResult | None
                ) = None,
            ) -> SudoPreflightResult:
                """Bind an inspection result to the trusted method."""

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

                # Prepare the socket before constructing the final
                # target command and querying sudo policy.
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
                        "Prerequisites and exact-command sudo "
                        "policy passed inspection. Execution "
                        "remains unverified."
                    ),
                    permission,
                )

                return self._result

            except Exception:
                # Never leave a reusable prepared endpoint after
                # an unexpected verifier or preparation failure.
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

        except Exception:
            # Preserve the original behavior for failures occurring
            # before prerequisite evidence can be constructed.
            #
            # No fabricated prerequisite assessment is returned.
            self.close()
            raise

    def take_prepared_session(self) -> PreparedChildSession:
        """Transfer one READY prepared endpoint to its receiving owner.

        Requirements:

        - inspect() must have completed successfully.
        - The endpoint must remain in PREPARED state.
        - Permission evidence must identify the exact command.
        - The trusted root method and target must still match.
        - Ownership must not have been transferred previously.

        On success, the returned PreparedChildSession becomes the
        caller's responsibility.

        On failure, this preflight is closed and any endpoint it
        still owns is discarded.

        This method does not repeat sudo policy inspection and
        must not be treated as execution-time authorization.
        """

        try:
            prepared = self._require_ready_prepared()

            result = self._result

            if result is None:
                raise RuntimeError(
                    "Preflight evidence is unavailable."
                )

            permission = result.permission

            if (
                permission is None
                or not isinstance(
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

            command = self.exact_command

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

            # All handoff checks have completed.
            #
            # Remove the prepared endpoint from this object's
            # ownership before marking the transfer successful.
            self._prepared = None
            self._transferred = True
            self._closed = True

            return prepared

        except Exception:
            # A failed handoff must not leave a reusable endpoint
            # owned by this preflight object.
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

        Closing a preflight after a successful transfer does not
        close the endpoint now owned by the receiving caller.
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
