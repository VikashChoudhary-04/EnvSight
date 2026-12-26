
"""Regression tests for exact authorized sudo execution command binding.

These tests verify that command construction cannot silently alter
the trusted sudo method, target identity, executable, or arguments.

All filesystem trust inspections are mocked. No sudo command,
privileged helper, subprocess, or privilege transition is executed.

A successful binding is an immutable command description, not an
authorization token or proof that root privileges were acquired.
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

from envsight.sudo_command_authorization import (
    ExactSudoCommand,
    ROOT_TARGET_UID,
    ROOT_TARGET_USER,
    SudoCommandPermissionResult,
    SudoCommandPermissionState,
    TRUSTED_SUDO_METHOD_ID,
)
from envsight.sudo_execution_command import (
    SUDO_EXECUTION_ARGUMENTS,
    SudoExecutionCommand,
    SudoExecutionCommandError,
    build_sudo_execution_command,
)
from envsight.sudo_transition_preflight import (
    SudoPreflightResult,
    SudoPreflightState,
)
from envsight.transition_methods import (
    build_default_transition_registry,
)


SUDO_EXECUTABLE = "/usr/bin/sudo"
TARGET_EXECUTABLE = "/usr/bin/python3"

TARGET_ARGUMENTS = (
    "-m",
    "envsight.child_helper",
    "--envsight-parent-pid",
    "1234",
    "--envsight-session-socket",
    "/tmp/envsight-session-1234/socket",
)

COMMAND = ExactSudoCommand(
    executable=TARGET_EXECUTABLE,
    arguments=TARGET_ARGUMENTS,
)


def permission(
    *,
    command: ExactSudoCommand = COMMAND,
    method_id: str = TRUSTED_SUDO_METHOD_ID,
    state: SudoCommandPermissionState = (
        SudoCommandPermissionState.PERMITTED
    ),
    sudo_executable: str | None = SUDO_EXECUTABLE,
    target_uid: int = ROOT_TARGET_UID,
    target_user: str = ROOT_TARGET_USER,
) -> SudoCommandPermissionResult:
    """Create an exact-command sudo permission observation."""

    return SudoCommandPermissionResult(
        method_id=method_id,
        command=command,
        state=state,
        reason="Mocked sudo policy inspection.",
        sudo_executable=sudo_executable,
        return_code=0 if state == SudoCommandPermissionState.PERMITTED else 1,
        target_uid=target_uid,
        target_user=target_user,
    )


def preflight(
    *,
    state: SudoPreflightState = SudoPreflightState.READY,
    method_id: str = TRUSTED_SUDO_METHOD_ID,
    permission_result: SudoCommandPermissionResult | None = None,
    prerequisites_eligible: bool = True,
    prerequisites_method_id: str = TRUSTED_SUDO_METHOD_ID,
) -> SudoPreflightResult:
    """Build preflight evidence without executing prerequisite checks.

    A mock prerequisite object is sufficient here because this test
    module verifies how the command-binding function consumes its
    already-produced observation, not how prerequisites are assessed.
    """

    prerequisites = Mock()
    prerequisites.method_id = prerequisites_method_id
    prerequisites.eligible = prerequisites_eligible

    return SudoPreflightResult(
        state=state,
        reason="Mocked authorized preflight.",
        method_id=method_id,
        prerequisites=prerequisites,
        permission=(
            permission()
            if permission_result is None
            else permission_result
        ),
    )


@pytest.fixture
def trusted_files():
    """Mock the filesystem trust checks without accessing real files."""

    with (
        patch(
            "envsight.sudo_execution_command._inspect_executable",
            return_value=(True, "Trusted sudo executable."),
        ) as sudo_check,
        patch(
            "envsight.sudo_execution_command._trusted_target_executable",
            return_value=True,
        ) as target_check,
    ):
        yield sudo_check, target_check


def test_exact_execution_argv_is_preserved(
    trusted_files,
) -> None:
    """The final sudo invocation must preserve every argument boundary."""

    sudo_check, target_check = trusted_files

    result = build_sudo_execution_command(
        preflight(),
        COMMAND,
    )

    assert isinstance(result, SudoExecutionCommand)

    assert result.argv == (
        SUDO_EXECUTABLE,
        "-n",
        "-u",
        "root",
        "--",
        TARGET_EXECUTABLE,
        *TARGET_ARGUMENTS,
    )

    assert SUDO_EXECUTION_ARGUMENTS == (
        "-n",
        "-u",
        ROOT_TARGET_USER,
        "--",
    )

    assert result.target_command == COMMAND
    assert result.method_id == TRUSTED_SUDO_METHOD_ID
    assert result.target_uid == 0
    assert result.target_user == "root"
    assert not result.root_transition_verified

    sudo_check.assert_called_once_with(SUDO_EXECUTABLE)
    target_check.assert_called_once_with(TARGET_EXECUTABLE)


def test_command_binding_does_not_launch_processes(
    trusted_files,
) -> None:
    """Command construction must remain completely non-executing."""

    with patch(
        "subprocess.Popen",
        side_effect=AssertionError(
            "Command binding must not launch sudo."
        ),
    ):
        result = build_sudo_execution_command(
            preflight(),
            COMMAND,
        )

    assert result.argv[0] == SUDO_EXECUTABLE
    assert not result.root_transition_verified


def test_bound_command_is_immutable(
    trusted_files,
) -> None:
    """The bound command cannot be modified after construction."""

    result = build_sudo_execution_command(
        preflight(),
        COMMAND,
    )

    with pytest.raises((AttributeError, TypeError)):
        result.target_user = "another-user"  # type: ignore[misc]

    with pytest.raises((AttributeError, TypeError)):
        result.target_command = ExactSudoCommand(
            executable="/usr/bin/id",
        )  # type: ignore[misc]


@pytest.mark.parametrize(
    "invalid_state",
    [
        SudoPreflightState.BLOCKED,
        SudoPreflightState.INCONCLUSIVE,
    ],
)
def test_nonready_preflight_is_rejected(
    trusted_files,
    invalid_state: SudoPreflightState,
) -> None:
    """Only a READY preflight may be used for command binding."""

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(state=invalid_state),
            COMMAND,
        )


def test_ineligible_prerequisites_are_rejected(
    trusted_files,
) -> None:
    """All required prerequisites must have been verified."""

    with pytest.raises(
        SudoExecutionCommandError,
        match="prerequisites",
    ):
        build_sudo_execution_command(
            preflight(prerequisites_eligible=False),
            COMMAND,
        )


def test_prerequisite_method_mismatch_is_rejected(
    trusted_files,
) -> None:
    """Prerequisite evidence must refer to the same trusted method."""

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(
                prerequisites_method_id="transition.other",
            ),
            COMMAND,
        )


def test_preflight_method_mismatch_is_rejected(
    trusted_files,
) -> None:
    """Preflight cannot substitute a different transition method."""

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(method_id="transition.other"),
            COMMAND,
        )


@pytest.mark.parametrize(
    "invalid_state",
    [
        SudoCommandPermissionState.BLOCKED,
        SudoCommandPermissionState.UNAVAILABLE,
        SudoCommandPermissionState.INCONCLUSIVE,
    ],
)
def test_nonpermitted_sudo_evidence_is_rejected(
    trusted_files,
    invalid_state: SudoCommandPermissionState,
) -> None:
    """A failed sudo policy query cannot produce an execution binding."""

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(
                permission_result=permission(
                    state=invalid_state,
                ),
            ),
            COMMAND,
        )


def test_missing_permission_evidence_is_rejected(
    trusted_files,
) -> None:
    """READY without a permission observation is insufficient."""

    observation = replace(
        preflight(),
        permission=None,
    )

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            observation,
            COMMAND,
        )


def test_permission_method_mismatch_is_rejected(
    trusted_files,
) -> None:
    """Sudo permission must identify the exact trusted method."""

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(
                permission_result=permission(
                    method_id="transition.other",
                ),
            ),
            COMMAND,
        )


def test_modified_target_executable_is_rejected(
    trusted_files,
) -> None:
    """Permission for one executable cannot authorize another."""

    modified = ExactSudoCommand(
        executable="/usr/bin/id",
        arguments=TARGET_ARGUMENTS,
    )

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(),
            modified,
        )


def test_modified_target_arguments_are_rejected(
    trusted_files,
) -> None:
    """A changed socket path invalidates the inspected command."""

    modified = ExactSudoCommand(
        executable=TARGET_EXECUTABLE,
        arguments=(
            "-m",
            "envsight.child_helper",
            "--envsight-session-socket",
            "/tmp/other-session/socket",
        ),
    )

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(),
            modified,
        )


@pytest.mark.parametrize(
    "target_uid",
    [
        1,
        1000,
        True,
    ],
)
def test_modified_permission_target_uid_is_rejected(
    trusted_files,
    target_uid: int,
) -> None:
    """The permission result must explicitly identify integer UID zero."""

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(
                permission_result=permission(
                    target_uid=target_uid,
                ),
            ),
            COMMAND,
        )


@pytest.mark.parametrize(
    "target_user",
    [
        "nobody",
        "admin",
        "",
    ],
)
def test_modified_permission_target_user_is_rejected(
    trusted_files,
    target_user: str,
) -> None:
    """The requested sudo target user cannot be substituted."""

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(
                permission_result=permission(
                    target_user=target_user,
                ),
            ),
            COMMAND,
        )


@pytest.mark.parametrize(
    "sudo_executable",
    [
        None,
        "",
        "sudo",
        "./sudo",
    ],
)
def test_missing_or_relative_sudo_executable_is_rejected(
    trusted_files,
    sudo_executable: str | None,
) -> None:
    """The sudo executable must be an absolute inspected path."""

    with pytest.raises(SudoExecutionCommandError):
        build_sudo_execution_command(
            preflight(
                permission_result=permission(
                    sudo_executable=sudo_executable,
                ),
            ),
            COMMAND,
        )


def test_untrusted_sudo_executable_is_rejected() -> None:
    """A changed or untrusted sudo executable blocks command binding."""

    with patch(
        "envsight.sudo_execution_command._inspect_executable",
        return_value=(False, "Untrusted sudo executable."),
    ):
        with patch(
            "envsight.sudo_execution_command._trusted_target_executable"
        ) as target_check:
            with pytest.raises(
                SudoExecutionCommandError,
                match="sudo executable",
            ):
                build_sudo_execution_command(
                    preflight(),
                    COMMAND,
                )

            target_check.assert_not_called()


def test_untrusted_target_executable_is_rejected() -> None:
    """A changed or untrusted target executable blocks binding."""

    with (
        patch(
            "envsight.sudo_execution_command._inspect_executable",
            return_value=(True, "Trusted."),
        ),
        patch(
            "envsight.sudo_execution_command._trusted_target_executable",
            return_value=False,
        ),
    ):
        with pytest.raises(
            SudoExecutionCommandError,
            match="target executable",
        ):
            build_sudo_execution_command(
                preflight(),
                COMMAND,
            )


def test_unavailable_trusted_method_is_rejected(
    trusted_files,
) -> None:
    """A missing registered root method must block command binding."""

    registry = Mock()
    registry.get.return_value = None

    with patch(
        "envsight.sudo_execution_command.build_default_transition_registry",
        return_value=registry,
    ):
        with pytest.raises(
            SudoExecutionCommandError,
            match="Trusted sudo transition",
        ):
            build_sudo_execution_command(
                preflight(),
                COMMAND,
            )


def test_modified_registered_method_is_rejected(
    trusted_files,
) -> None:
    """A registered method targeting another UID cannot be accepted."""

    original = build_default_transition_registry().get(
        TRUSTED_SUDO_METHOD_ID
    )

    assert original is not None

    modified = replace(
        original,
        target_uid=1000,
    )

    registry = Mock()
    registry.get.return_value = modified

    with patch(
        "envsight.sudo_execution_command.build_default_transition_registry",
        return_value=registry,
    ):
        with pytest.raises(SudoExecutionCommandError):
            build_sudo_execution_command(
                preflight(),
                COMMAND,
            )


@pytest.mark.parametrize(
    "invalid_preflight",
    [
        None,
        object(),
        "ready",
    ],
)
def test_invalid_preflight_type_is_rejected(
    invalid_preflight: object,
) -> None:
    """Arbitrary objects cannot stand in for preflight observations."""

    with pytest.raises(TypeError):
        build_sudo_execution_command(
            invalid_preflight,  # type: ignore[arg-type]
            COMMAND,
        )


@pytest.mark.parametrize(
    "invalid_command",
    [
        None,
        object(),
        "/usr/bin/id",
    ],
)
def test_invalid_command_type_is_rejected(
    invalid_command: object,
) -> None:
    """An immutable ExactSudoCommand instance is mandatory."""

    with pytest.raises(TypeError):
        build_sudo_execution_command(
            preflight(),
            invalid_command,  # type: ignore[arg-type]
        )


def test_direct_command_constructor_rejects_wrong_method() -> None:
    """Direct construction cannot substitute an untrusted method."""

    with pytest.raises(SudoExecutionCommandError):
        SudoExecutionCommand(
            sudo_executable=SUDO_EXECUTABLE,
            target_command=COMMAND,
            method_id="transition.other",
        )


def test_direct_command_constructor_rejects_wrong_uid() -> None:
    """Direct construction cannot target a nonroot UID."""

    with pytest.raises(SudoExecutionCommandError):
        SudoExecutionCommand(
            sudo_executable=SUDO_EXECUTABLE,
            target_command=COMMAND,
            target_uid=1000,
        )


def test_direct_command_constructor_rejects_wrong_user() -> None:
    """Direct construction cannot select a different sudo target user."""

    with pytest.raises(SudoExecutionCommandError):
        SudoExecutionCommand(
            sudo_executable=SUDO_EXECUTABLE,
            target_command=COMMAND,
            target_user="nobody",
        )


def test_direct_command_constructor_rejects_relative_sudo() -> None:
    """A relative sudo executable is not accepted."""

    with pytest.raises(SudoExecutionCommandError):
        SudoExecutionCommand(
            sudo_executable="sudo",
            target_command=COMMAND,
        )


def test_direct_command_constructor_rejects_invalid_target() -> None:
    """The target must be represented by an ExactSudoCommand."""

    with pytest.raises(SudoExecutionCommandError):
        SudoExecutionCommand(
            sudo_executable=SUDO_EXECUTABLE,
            target_command="id",  # type: ignore[arg-type]
        )


def test_execution_binding_is_not_an_authorization_grant(
    trusted_files,
) -> None:
    """A successful binding cannot establish root execution."""

    result = build_sudo_execution_command(
        preflight(),
        COMMAND,
    )

    assert not result.root_transition_verified
    assert not hasattr(result, "launch")
    assert not hasattr(result, "execute")
    assert not hasattr(result, "authorization_grant")
    assert not hasattr(result, "verified_helper_pid")
