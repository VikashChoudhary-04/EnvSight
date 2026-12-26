
"""EnvSight — exact authorized sudo execution command binding.

Construct and validate the fixed sudo invocation corresponding to a
successful, exact-command root-target permission inspection.

Security boundaries:

- This module never launches a process or changes privileges.
- The sudo target is always the trusted root identity.
- The target executable and arguments are preserved exactly.
- Sudo execution uses noninteractive authentication.
- No shell or command-string interpolation is supported.
- The sudo executable must pass trusted-file inspection.
- The permission evidence must match the requested method,
  command, target UID, target user, and sudo executable.
- The command must originate from an approved preflight result.
- A command binding is not a transferable authorization grant.
- Execution-time authorization and prerequisite verification remain
  mandatory immediately before any future process launch.
- Successful execution must independently establish the actual
  helper PID, effective UID, and authorized process provenance.
"""

from __future__ import annotations

from dataclasses import dataclass

from .sudo_command_authorization import (
    ExactSudoCommand,
    ROOT_TARGET_UID,
    ROOT_TARGET_USER,
    SudoCommandPermissionResult,
    TRUSTED_SUDO_METHOD_ID,
    _trusted_target_executable,
)
from .sudo_transition_preflight import (
    SudoPreflightResult,
    SudoPreflightState,
)
from .transition_methods import (
    TransitionStrategy,
    build_default_transition_registry,
)
from .transition_prerequisites import (
    _inspect_executable,
)


SUDO_EXECUTION_ARGUMENTS = (
    "-n",
    "-u",
    ROOT_TARGET_USER,
    "--",
)


class SudoExecutionCommandError(ValueError):
    """An exact sudo execution command cannot be safely constructed."""


@dataclass(frozen=True, slots=True)
class SudoExecutionCommand:
    """Immutable sudo executable and exact target command binding.

    This object describes a proposed invocation. It does not prove
    authorization, process execution, or acquisition of root privileges.
    """

    sudo_executable: str
    target_command: ExactSudoCommand
    method_id: str = TRUSTED_SUDO_METHOD_ID
    target_uid: int = ROOT_TARGET_UID
    target_user: str = ROOT_TARGET_USER

    def __post_init__(self) -> None:
        """Reject modified method, identity, and command definitions."""

        if self.method_id != TRUSTED_SUDO_METHOD_ID:
            raise SudoExecutionCommandError(
                "Only the trusted sudo root method is supported."
            )

        if (
            type(self.target_uid) is not int
            or self.target_uid != ROOT_TARGET_UID
            or self.target_user != ROOT_TARGET_USER
        ):
            raise SudoExecutionCommandError(
                "The sudo execution target must be root."
            )

        if not isinstance(
            self.target_command,
            ExactSudoCommand,
        ):
            raise SudoExecutionCommandError(
                "An exact target command is required."
            )

        if (
            not isinstance(self.sudo_executable, str)
            or not self.sudo_executable.startswith("/")
        ):
            raise SudoExecutionCommandError(
                "An absolute sudo executable is required."
            )

    @property
    def argv(self) -> tuple[str, ...]:
        """Return the complete fixed sudo execution argument vector."""

        return (
            self.sudo_executable,
            *SUDO_EXECUTION_ARGUMENTS,
            *self.target_command.argv,
        )

    @property
    def root_transition_verified(self) -> bool:
        """Command construction never proves root execution."""

        return False


def build_sudo_execution_command(
    preflight: SudoPreflightResult,
    command: ExactSudoCommand,
) -> SudoExecutionCommand:
    """Bind exact sudo execution argv to preflight observations.

    The caller must obtain command from the still-open prepared
    endpoint and compare it with the preflight's permission evidence.

    This function validates evidence consistency and executable trust.
    It does not establish that the endpoint remains open, that
    authorization remains valid, or that execution is permitted now.

    The future executor must perform fresh execution-time checks
    before invoking this command and must retain ownership of the
    prepared endpoint until authentication or cleanup completes.
    """

    if not isinstance(preflight, SudoPreflightResult):
        raise TypeError(
            "A SudoPreflightResult is required."
        )

    if not isinstance(command, ExactSudoCommand):
        raise TypeError(
            "An ExactSudoCommand is required."
        )

    if (
        preflight.state != SudoPreflightState.READY
        or not preflight.ready
    ):
        raise SudoExecutionCommandError(
            "Sudo preflight is not ready."
        )

    registry = build_default_transition_registry()
    method = registry.get(TRUSTED_SUDO_METHOD_ID)

    if (
        method is None
        or not method.enabled
        or method.identifier != TRUSTED_SUDO_METHOD_ID
        or method.strategy != TransitionStrategy.SUDO
        or type(method.target_uid) is not int
        or method.target_uid != ROOT_TARGET_UID
    ):
        raise SudoExecutionCommandError(
            "Trusted sudo transition definition is unavailable."
        )

    if preflight.method_id != method.identifier:
        raise SudoExecutionCommandError(
            "Preflight method does not match the trusted definition."
        )

    if (
        preflight.prerequisites.method_id != method.identifier
        or not preflight.prerequisites.eligible
    ):
        raise SudoExecutionCommandError(
            "Required transition prerequisites are not verified."
        )

    permission: SudoCommandPermissionResult | None = (
        preflight.permission
    )

    if (
        permission is None
        or not isinstance(
            permission,
            SudoCommandPermissionResult,
        )
        or not permission.permitted
    ):
        raise SudoExecutionCommandError(
            "Exact-command sudo permission is not established."
        )

    if (
        permission.method_id != method.identifier
        or permission.command != command
        or type(permission.target_uid) is not int
        or permission.target_uid != ROOT_TARGET_UID
        or permission.target_user != ROOT_TARGET_USER
    ):
        raise SudoExecutionCommandError(
            "Sudo permission evidence does not match the target."
        )

    sudo_executable = permission.sudo_executable

    if (
        not isinstance(sudo_executable, str)
        or not sudo_executable.startswith("/")
    ):
        raise SudoExecutionCommandError(
            "The inspected sudo executable is unavailable."
        )

    # Repeat executable trust checks. These remain point-in-time
    # observations and do not eliminate filesystem replacement races.
    trusted_sudo, _ = _inspect_executable(
        sudo_executable
    )

    if not trusted_sudo:
        raise SudoExecutionCommandError(
            "The sudo executable failed trusted-file verification."
        )

    if not _trusted_target_executable(
        command.executable
    ):
        raise SudoExecutionCommandError(
            "The target executable failed trusted-file verification."
        )

    return SudoExecutionCommand(
        sudo_executable=sudo_executable,
        target_command=command,
        method_id=method.identifier,
        target_uid=ROOT_TARGET_UID,
        target_user=ROOT_TARGET_USER,
    )
