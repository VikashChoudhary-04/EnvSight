"""EnvSight — fail-closed sudo execution coordinator.

Coordinate live sudo preflight validation, fresh authorization checks,
exact helper launch binding, and a non-executing sudo process factory.

Security boundaries:

- Only a concrete SudoTransitionPreflight is accepted.
- Preflight results alone cannot authorize execution.
- The trusted root transition method is mandatory.
- Fresh prerequisite assessment is required.
- Fresh exact-command sudo permission inspection is required.
- Original and refreshed permission evidence must agree.
- The prepared endpoint must remain live and unused.
- The final command must match the inspected helper command.
- Executable trust is checked by the existing command builder.
- Launch-binding validation requires the current EnvSight PID and
  the exact prepared socket path in the approved command.
- Launch-binding validation never changes approved arguments.
- A sudo launch specification must preserve the approved argv.
- The process factory must retain fixed, noninteractive settings.
- No readiness or launch-binding result authorizes execution.
- Validation does not transfer endpoint ownership.
- Any failed validation closes the preflight and its endpoint.
- No shell, sudo process, or helper is launched.
- No root identity or completed transition is claimed.

Readiness, launch binding, and launch specification are point-in-time
observations, not transferable execution authorization.

Actual execution remains disabled pending authenticated launcher
integration, kernel identity checks, provenance verification, and
dedicated security regression tests.
"""

from __future__ import annotations

import os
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
from .sudo_process_factory import (
    SudoProcessFactory,
    SudoProcessLaunchSpec,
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


_PARENT_PID_OPTION = "--envsight-parent-pid"
_SESSION_SOCKET_OPTION = "--envsight-session-socket"


class SudoExecutorError(RuntimeError):
    """The proposed sudo execution could not be validated safely."""


class SudoExecutionReadinessState(str, Enum):
    """State of one non-executing readiness assessment."""

    READY = "ready"
    BLOCKED = "blocked"


class SudoLaunchBindingState(str, Enum):
    """State of the exact helper launch-binding assessment."""

    VERIFIED = "verified"
    BLOCKED = "blocked"


class SudoLaunchSpecificationState(str, Enum):
    """State of the integrated, non-executing launch assessment."""

    PREPARED = "prepared"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class SudoExecutionReadiness:
    """Point-in-time evidence for a proposed sudo execution.

    READY means fresh pre-execution checks succeeded.

    It does not authorize future execution, authenticate a helper,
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


@dataclass(frozen=True, slots=True)
class SudoLaunchBinding:
    """Evidence that the approved command binds its socket owner.

    The expected parent PID is the current EnvSight process, not
    the future sudo process or elevated helper.

    VERIFIED means the existing approved command contains the
    required PID and socket path without modification.

    This result is not a process identity or provenance attestation.
    """

    state: SudoLaunchBindingState
    reason: str
    method_id: str
    expected_parent_pid: int | None = None
    socket_path: str | None = None

    @property
    def verified(self) -> bool:
        """Whether exact command binding was observed."""

        return self.state == SudoLaunchBindingState.VERIFIED

    @property
    def root_transition_verified(self) -> bool:
        """Command binding never proves root execution."""

        return False


@dataclass(frozen=True, slots=True)
class SudoLaunchSpecification:
    """Result of binding the approved command to launch controls.

    PREPARED means that the exact approved helper command,
    current socket-owner binding, and fixed subprocess settings
    were structurally validated.

    The contained specification cannot execute a process.

    This object must never be treated as a reusable privilege
    authorization or proof that root was acquired.
    """

    state: SudoLaunchSpecificationState
    reason: str
    method_id: str
    specification: SudoProcessLaunchSpec | None = None

    @property
    def prepared(self) -> bool:
        """Whether a validated, non-executing specification exists."""

        return (
            self.state == SudoLaunchSpecificationState.PREPARED
            and self.specification is not None
            and self.specification.prepared
        )

    @property
    def root_transition_verified(self) -> bool:
        """Preparing launch arguments never proves root execution."""

        return False


class SudoExecutor:
    """Validate one live sudo preflight without launching a process.

    Readiness inspection is single-use.

    Successful readiness leaves the prepared endpoint owned by the
    preflight. The caller must close the executor or preflight.

    Launch-binding inspection is separate and single-use.

    Launch-specification inspection is also single-use. It requires
    successful readiness and launch binding before constructing the
    non-executing process factory.

    Failed validation closes the preflight to prevent reuse of stale
    evidence or a prepared endpoint.

    The execution method remains deliberately disabled.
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
        self._binding_attempted = False
        self._specification_attempted = False

        self._readiness: SudoExecutionReadiness | None = None
        self._launch_binding: SudoLaunchBinding | None = None
        self._launch_specification: SudoLaunchSpecification | None = None

    @property
    def readiness(self) -> SudoExecutionReadiness | None:
        """Return the most recent readiness observation."""

        return self._readiness

    @property
    def launch_binding(self) -> SudoLaunchBinding | None:
        """Return the optional launch-binding observation."""

        return self._launch_binding

    @property
    def launch_specification(self) -> SudoLaunchSpecification | None:
        """Return the non-executing launch-specification observation."""

        return self._launch_specification

    @property
    def root_transition_verified(self) -> bool:
        """This coordinator never claims a completed transition."""

        return False

    def inspect(self) -> SudoExecutionReadiness:
        """Perform one fresh, non-executing readiness assessment.

        Requires a live READY preflight, verifies the prepared
        endpoint, reassesses prerequisites and exact sudo permission,
        and builds the approved execution command.

        This method does not launch sudo or transfer ownership.

        Any validation failure closes the preflight.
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
            # A failed readiness assessment permanently invalidates
            # this prepared endpoint for the current coordinator.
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

        # The prepared endpoint must still belong to the preflight.
        # Do not transfer it during readiness inspection.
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

        # Derive the exact command from the endpoint that is
        # currently owned by the preflight.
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

        # Reassess current authorization and environmental
        # prerequisites rather than relying on stale evidence.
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

        # Requery sudo policy for the exact, already prepared argv.
        # This inspection never executes the target helper.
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

        # The existing builder independently verifies executable
        # trust and binds the execution argv to the original result.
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

    def inspect_launch_binding(self) -> SudoLaunchBinding:
        """Verify the exact approved helper command's owner binding.

        This check requires a successful readiness assessment.

        The approved target command must already contain:

            --envsight-parent-pid CURRENT_ENVSIGHT_PID
            --envsight-session-socket PREPARED_SOCKET_PATH

        The current PID is obtained independently using os.getpid().

        The endpoint path is obtained from the existing prepared
        session rather than from untrusted command output.

        Both options must appear exactly once with separate values.

        The PID and endpoint must be present in the approved command
        before this method runs. This method never appends arguments,
        modifies the command, or requests new sudo permission.

        Failure closes the preflight and invalidates the endpoint.
        """

        if self._binding_attempted:
            raise SudoExecutorError(
                "Sudo launch-binding inspection is single-use."
            )

        self._binding_attempted = True

        try:
            pid, endpoint = self._validate_launch_binding()

            self._launch_binding = SudoLaunchBinding(
                state=SudoLaunchBindingState.VERIFIED,
                reason=(
                    "The exact approved helper command contains "
                    "the current socket-owner PID and prepared "
                    "endpoint. Execution remains disabled."
                ),
                method_id=TRUSTED_SUDO_METHOD_ID,
                expected_parent_pid=pid,
                socket_path=endpoint,
            )

            return self._launch_binding

        except Exception:
            self._preflight.close()

            self._launch_binding = SudoLaunchBinding(
                state=SudoLaunchBindingState.BLOCKED,
                reason=(
                    "The approved helper command is not safely "
                    "bound to the current socket owner and endpoint."
                ),
                method_id=TRUSTED_SUDO_METHOD_ID,
            )

            return self._launch_binding

    def _validate_launch_binding(self) -> tuple[int, str]:
        """Validate PID and socket options without changing argv."""

        preflight = self._preflight
        readiness = self._readiness

        if (
            not self._attempted
            or readiness is None
            or not readiness.ready
            or readiness.command is None
        ):
            raise SudoExecutorError(
                "Successful readiness inspection is required."
            )

        if preflight.closed or preflight.transferred:
            raise SudoExecutorError(
                "The prepared sudo session is no longer available."
            )

        prepared = preflight._prepared

        if (
            not isinstance(prepared, PreparedChildSession)
            or prepared.closed
            or prepared.state != PreparedSessionState.PREPARED
        ):
            raise SudoExecutorError(
                "The prepared endpoint is no longer available."
            )

        exact_command = preflight.exact_command

        if readiness.command.target_command != exact_command:
            raise SudoExecutorError(
                "The approved helper command changed."
            )

        arguments = exact_command.arguments

        # Reject repeated option names and options with missing values.
        # This also rejects alternative spellings such as --option=value
        # because the required exact option will then be absent.
        if (
            arguments.count(_PARENT_PID_OPTION) != 1
            or arguments.count(_SESSION_SOCKET_OPTION) != 1
        ):
            raise SudoExecutorError(
                "Required helper launch options are missing or duplicated."
            )

        parent_index = arguments.index(_PARENT_PID_OPTION)
        socket_index = arguments.index(_SESSION_SOCKET_OPTION)

        if (
            parent_index + 1 >= len(arguments)
            or socket_index + 1 >= len(arguments)
        ):
            raise SudoExecutorError(
                "A helper launch option has no value."
            )

        expected_pid = os.getpid()
        expected_endpoint = prepared.endpoint

        if (
            type(expected_pid) is not int
            or expected_pid <= 1
            or not isinstance(expected_endpoint, str)
            or not expected_endpoint.startswith("/")
            or not expected_endpoint
        ):
            raise SudoExecutorError(
                "The current socket-owner identity is invalid."
            )

        # The exact decimal PID and exact endpoint must already be
        # present in the sudo-approved target command.
        if arguments[parent_index + 1] != str(expected_pid):
            raise SudoExecutorError(
                "The helper's expected socket-owner PID differs."
            )

        if arguments[socket_index + 1] != expected_endpoint:
            raise SudoExecutorError(
                "The helper's prepared socket endpoint differs."
            )

        # Verify that the final target argv remains unchanged from
        # the command produced by the concrete prepared session.
        if exact_command.argv != prepared.exact_command:
            raise SudoExecutorError(
                "The approved helper argv differs from the prepared argv."
            )

        return expected_pid, expected_endpoint

    def inspect_launch_specification(self) -> SudoLaunchSpecification:
        """Bind the approved helper to fixed, non-executing launch controls.

        Requires successful readiness and launch-binding inspections.

        The independently supplied prepared command is obtained
        directly from the still-owned PreparedChildSession.

        The factory must preserve the exact sudo-approved argv and
        enforce the fixed subprocess configuration.

        This method does not call factory.launch(), subprocess.Popen,
        or any other process-creation API.

        Failed validation closes the prepared endpoint.
        """

        if self._specification_attempted:
            raise SudoExecutorError(
                "Sudo launch-specification inspection is single-use."
            )

        self._specification_attempted = True

        try:
            specification = self._validate_launch_specification()

            self._launch_specification = SudoLaunchSpecification(
                state=SudoLaunchSpecificationState.PREPARED,
                reason=(
                    "The exact sudo-approved command is bound to "
                    "fixed noninteractive launch controls. Execution "
                    "remains disabled and root identity is unverified."
                ),
                method_id=TRUSTED_SUDO_METHOD_ID,
                specification=specification,
            )

            return self._launch_specification

        except Exception:
            # A failed launch-specification inspection permanently
            # invalidates the current prepared endpoint.
            self._preflight.close()

            self._launch_specification = SudoLaunchSpecification(
                state=SudoLaunchSpecificationState.BLOCKED,
                reason=(
                    "The approved sudo command could not be bound "
                    "to a safe process-launch specification."
                ),
                method_id=TRUSTED_SUDO_METHOD_ID,
            )

            return self._launch_specification

    def _validate_launch_specification(self) -> SudoProcessLaunchSpec:
        """Validate current ownership and construct the factory."""

        preflight = self._preflight
        readiness = self._readiness
        binding = self._launch_binding

        if (
            readiness is None
            or not readiness.ready
            or readiness.command is None
        ):
            raise SudoExecutorError(
                "Successful readiness inspection is required."
            )

        if (
            binding is None
            or not binding.verified
            or binding.expected_parent_pid is None
            or binding.socket_path is None
        ):
            raise SudoExecutorError(
                "Verified helper launch binding is required."
            )

        if preflight.closed or preflight.transferred:
            raise SudoExecutorError(
                "The prepared sudo session is no longer available."
            )

        prepared = preflight._prepared

        if (
            not isinstance(prepared, PreparedChildSession)
            or prepared.closed
            or prepared.state != PreparedSessionState.PREPARED
        ):
            raise SudoExecutorError(
                "The prepared endpoint is no longer available."
            )

        # Binding is a point-in-time observation. Revalidate the
        # current process PID and endpoint before building the spec.
        if (
            type(binding.expected_parent_pid) is not int
            or binding.expected_parent_pid != os.getpid()
            or binding.socket_path != prepared.endpoint
        ):
            raise SudoExecutorError(
                "The helper launch binding is no longer current."
            )

        exact_command = preflight.exact_command

        if readiness.command.target_command != exact_command:
            raise SudoExecutorError(
                "The sudo-approved helper command changed."
            )

        # The independently prepared argv must match the command
        # whose exact arguments were approved by sudo inspection.
        prepared_command = prepared.exact_command

        if exact_command.argv != prepared_command:
            raise SudoExecutorError(
                "The prepared helper argv differs from sudo approval."
            )

        factory = SudoProcessFactory(
            readiness.command,
            prepared_command,
        )

        specification = factory.specification

        if (
            not specification.prepared
            or specification.method_id != TRUSTED_SUDO_METHOD_ID
            or specification.argv != readiness.command.argv
            or specification.shell is not False
            or specification.close_fds is not True
            or specification.start_new_session is not True
            or specification.stdin_devnull is not True
            or specification.stdout_devnull is not True
            or specification.stderr_devnull is not True
            or specification.cwd != "/"
            or specification.root_transition_verified
            or factory.root_transition_verified
        ):
            raise SudoExecutorError(
                "The sudo process factory returned unsafe launch controls."
            )

        return specification

    def execute(self) -> None:
        """Reject privileged execution until launch integration is tested.

        A future implementation must independently:

        - Refresh execution-time authorization.
        - Consume the prepared endpoint exactly once.
        - Launch the approved sudo argv without a shell.
        - Authenticate the actual socket peer using SO_PEERCRED.
        - Verify the helper's effective UID using kernel procfs.
        - Bind process start time and ancestry to the sudo launch.
        - Reject unsupported sudo process arrangements.
        - Terminate launched processes and clean up on failure.

        Neither readiness nor launch-specification validation is
        sufficient to enable execution.
        """

        self._preflight.close()

        raise SudoExecutorError(
            "Privileged execution is disabled pending authenticated "
            "launcher integration and security regression tests."
        )

    def close(self) -> None:
        """Close the owned preflight and unused endpoint."""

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
