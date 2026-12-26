"""EnvSight — fail-closed sudo execution coordinator.

Coordinate a live sudo preflight, fresh authorization checks, and
the exact approved execution command.

This initial implementation deliberately does not launch sudo.

Security boundaries:

- Only a live SudoTransitionPreflight is accepted.
- Preflight results alone cannot authorize execution.
- The trusted root transition method is mandatory.
- Fresh prerequisite assessment is required.
- Fresh exact-command sudo permission inspection is required.
- The original and refreshed permission evidence must agree.
- The prepared endpoint must remain live and unused.
- The final command must match the inspected helper command.
- Executable trust is checked by the existing command builder.
- A failed validation closes the preflight and its endpoint.
- Validation does not transfer endpoint ownership.
- No shell, sudo process, or helper is launched.
- No root identity or completed transition is claimed.

A later revision will integrate authenticated process launching,
kernel process identity, provenance, and verified cleanup.

Do not enable execution merely because this coordinator reports
that its pre-execution checks succeeded.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .child_launcher import (
    PreparedChildSession,
    PreparedSessionState,
)
from .sudo_command_authorization import (
    ExactSudoCommand,
    ROOT_TARGET_UID,
    ROOT_TARGET_USER,
    SudoCommandPermissionVerifier,
    TRUSTED_SUDO_METHOD_ID,
)
from .sudo_execution_command import (
    SudoExecutionCommand,
    build_sudo_execution_command,
)
from .sudo_transition_preflight import (
    SudoTransitionPreflight,
)
from .transition_authorization import (
    build_authorized_prerequisite_verifier,
)
from .transition_methods import (
    TransitionStrategy,
    build_default_transition_registry,
)


class SudoExecutorError(RuntimeError):
    """The proposed sudo execution could not be validated safely."""


class SudoExecutionReadinessState(str, Enum):
    """State of one non-executing readiness assessment."""

    READY = "ready"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class SudoExecutionReadiness:
    """Point-in-time evidence for a proposed sudo execution.

    READY means the coordinator's pre-execution checks succeeded.

    It does not authorize a future execution, authenticate a helper,
    or prove that a root transition occurred.
    """

    state: SudoExecutionReadinessState
    reason: str
    method_id: str
    command: SudoExecutionCommand | None = None

    @property
    def ready(self) -> bool:
        """Whether the non-executing checks succeeded."""

        return self.state == SudoExecutionReadinessState.READY

    @property
    def root_transition_verified(self) -> bool:
        """Readiness never proves successful privilege acquisition."""

        return False


class SudoExecutor:
    """Validate one live sudo preflight without launching a process.

    The coordinator is single-use.

    The caller retains ownership of the supplied preflight until
    validation succeeds or fails.

    Failed validation closes the preflight to prevent reuse of
    stale authorization evidence or a prepared endpoint.

    Successful validation leaves the preflight open. The caller
    must still close it.

    This initial implementation exposes no privileged launch API.
    """

    def __init__(
        self,
        preflight: SudoTransitionPreflight,
    ) -> None:
        if not isinstance(
            preflight,
            SudoTransitionPreflight,
        ):
            raise TypeError(
                "A live SudoTransitionPreflight is required."
            )

        self._preflight = preflight
        self._attempted = False
        self._readiness: SudoExecutionReadiness | None = None

    @property
    def readiness(self) -> SudoExecutionReadiness | None:
        """Return the most recent readiness observation."""

        return self._readiness

    @property
    def root_transition_verified(self) -> bool:
        """This coordinator does not execute a root transition."""

        return False

    def inspect(self) -> SudoExecutionReadiness:
        """Perform one fresh, non-executing readiness assessment.

        This operation:

        1. Requires a live READY preflight.
        2. Checks the concrete prepared endpoint lifecycle.
        3. Revalidates the trusted sudo transition definition.
        4. Reassesses authorization and prerequisites.
        5. Rechecks exact-command sudo permission.
        6. Builds the exact sudo execution command.

        It never launches a process or transfers endpoint ownership.

        Any failure closes the preflight and returns BLOCKED.
        """

        if self._attempted:
            raise SudoExecutorError(
                "Sudo executor inspection is single-use."
            )

        self._attempted = True

        try:
            command = self._validate()

            self._readiness = SudoExecutionReadiness(
                state=SudoExecutionReadinessState.READY,
                reason=(
                    "Fresh prerequisite and exact-command sudo "
                    "permission checks succeeded. Execution remains "
                    "disabled and root identity is unverified."
                ),
                method_id=TRUSTED_SUDO_METHOD_ID,
                command=command,
            )

            return self._readiness

        except Exception:
            # The caller must not reuse the prepared endpoint after
            # a failed execution-readiness assessment.
            self._preflight.close()

            self._readiness = SudoExecutionReadiness(
                state=SudoExecutionReadinessState.BLOCKED,
                reason=(
                    "The proposed sudo execution could not be "
                    "validated safely."
                ),
                method_id=TRUSTED_SUDO_METHOD_ID,
            )

            return self._readiness

    def _validate(self) -> SudoExecutionCommand:
        """Validate the live preflight and refreshed sudo evidence."""

        preflight = self._preflight

        if preflight.closed or preflight.transferred:
            raise SudoExecutorError(
                "The sudo preflight is no longer available."
            )

        result = preflight.result

        if result is None or not result.ready:
            raise SudoExecutorError(
                "A successful sudo preflight is required."
            )

        # Access the existing prepared session only to verify
        # ownership and lifecycle. Do not transfer it here.
        prepared = preflight._prepared

        if not isinstance(
            prepared,
            PreparedChildSession,
        ):
            raise SudoExecutorError(
                "A concrete prepared endpoint is required."
            )

        if (
            prepared.closed
            or prepared.state != PreparedSessionState.PREPARED
        ):
            raise SudoExecutorError(
                "The prepared endpoint is no longer available."
            )

        # This also ensures the inspected command is still derived
        # from the endpoint currently owned by the preflight.
        command: ExactSudoCommand = preflight.exact_command

        registry = build_default_transition_registry()
        method = registry.get(TRUSTED_SUDO_METHOD_ID)

        if (
            method is None
            or not method.enabled
            or method.identifier != TRUSTED_SUDO_METHOD_ID
            or method.strategy != TransitionStrategy.SUDO
            or type(method.target_uid) is not int
            or method.target_uid != ROOT_TARGET_UID
            or not method.supports_interactive_session
        ):
            raise SudoExecutorError(
                "The trusted sudo root transition is unavailable."
            )

        if (
            result.method_id != method.identifier
            or result.prerequisites.method_id
            != method.identifier
            or not result.prerequisites.eligible
        ):
            raise SudoExecutorError(
                "Original prerequisite evidence is inconsistent."
            )

        # Reassess the current authorization and environmental
        # prerequisites rather than relying on the original
        # preflight's point-in-time observations.
        refreshed = build_authorized_prerequisite_verifier(
            preflight._policy
        ).assess(method)

        if (
            refreshed.method_id != method.identifier
            or not refreshed.eligible
        ):
            raise SudoExecutorError(
                "Fresh transition prerequisites are not verified."
            )

        # Query sudo policy again for the same exact target argv.
        # This verifier is noninteractive and does not execute the
        # target command.
        permission = SudoCommandPermissionVerifier(
            preflight._policy
        ).inspect(method, command)

        original_permission = result.permission

        if (
            original_permission is None
            or not original_permission.permitted
            or original_permission.method_id != method.identifier
            or original_permission.command != command
            or type(original_permission.target_uid) is not int
            or original_permission.target_uid != ROOT_TARGET_UID
            or original_permission.target_user != ROOT_TARGET_USER
        ):
            raise SudoExecutorError(
                "Original sudo permission evidence is inconsistent."
            )

        if (
            not permission.permitted
            or permission.method_id != method.identifier
            or permission.command != command
            or type(permission.target_uid) is not int
            or permission.target_uid != ROOT_TARGET_UID
            or permission.target_user != ROOT_TARGET_USER
            or permission.sudo_executable
            != original_permission.sudo_executable
        ):
            raise SudoExecutorError(
                "Fresh exact-command sudo permission is not verified."
            )

        # The existing builder independently checks executable
        # trust and the exact command-to-permission binding.
        execution_command = build_sudo_execution_command(
            result,
            command,
        )

        if (
            execution_command.method_id != method.identifier
            or execution_command.target_command != command
            or execution_command.target_uid != ROOT_TARGET_UID
            or execution_command.target_user != ROOT_TARGET_USER
            or execution_command.sudo_executable
            != permission.sudo_executable
        ):
            raise SudoExecutorError(
                "The execution command does not match sudo evidence."
            )

        return execution_command

    def execute(self) -> None:
        """Fail closed until authenticated execution is implemented.

        A future implementation must atomically consume the prepared
        endpoint, launch the exact approved sudo argv, authenticate
        the socket peer, verify effective UID zero and process
        ancestry, and clean up every failed launch.

        A readiness result is not sufficient authorization to
        enable execution.
        """

        self._preflight.close()

        raise SudoExecutorError(
            "Privileged execution is disabled pending authenticated "
            "launcher integration and security regression tests."
        )

    def close(self) -> None:
        """Close the owned preflight and its unused endpoint."""

        self._preflight.close()

    def __enter__(self) -> "SudoExecutor":
        """Enter the coordinator's resource-management scope."""

        if self._preflight.closed:
            raise SudoExecutorError(
                "The sudo preflight is already closed."
            )

        return self

    def __exit__(
        self,
        exc_type: object,
        exc: object,
        tb: object,
    ) -> None:
        """Discard any prepared endpoint still owned by preflight."""

        self.close()
