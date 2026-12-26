"""Security regression tests for EnvSight sudo launch binding.

These tests verify that the non-executing sudo coordinator binds
the exact approved helper command to the current EnvSight process
and its prepared Unix-domain socket endpoint.

Security boundaries covered:

- Readiness must succeed before launch-binding inspection.
- The parent PID must match the current process exactly.
- The socket path must match the actual prepared endpoint.
- Required options must be present exactly once.
- Missing, duplicate, and malformed options fail closed.
- An altered approved command is rejected.
- Closed or transferred endpoints cannot be reused.
- Binding inspection is single-use.
- Failed binding closes the prepared endpoint.
- Successful binding does not transfer endpoint ownership.
- Neither readiness nor binding proves root execution.
- Privileged execution remains disabled.

All authorization and sudo policy decisions are mocked.

The tests use real prepared socket endpoints but never invoke
sudo, launch a child process, or change privileges.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from envsight.child_launcher import (
    ChildLaunchConfig,
    PreparedChildSession,
    PreparedSessionState,
)
from envsight.policy import InspectionPolicy
from envsight.sudo_command_authorization import (
    ExactSudoCommand,
    SudoCommandPermissionResult,
    SudoCommandPermissionState,
    TRUSTED_SUDO_METHOD_ID,
)
from envsight.sudo_execution_command import (
    SudoExecutionCommand,
)
from envsight.sudo_executor import (
    SudoExecutor,
    SudoExecutorError,
    SudoExecutionReadinessState,
    SudoLaunchBindingState,
)
from envsight.sudo_transition_preflight import (
    SudoTransitionPreflight,
)
from envsight.transition_prerequisites import (
    PrerequisiteKind,
    PrerequisiteResult,
    PrerequisiteState,
    TransitionPrerequisiteAssessment,
)


pytestmark = pytest.mark.skipif(
    sys.platform != "linux"
    or not hasattr(socket, "SO_PEERCRED"),
    reason="Linux Unix-domain socket support is required.",
)


def _policy() -> InspectionPolicy:
    """Create an isolated policy instance for mocked verification."""

    return object.__new__(InspectionPolicy)


def _config(
    arguments: tuple[str, ...] | None = None,
) -> ChildLaunchConfig:
    """Construct a fixed helper command without executing it.

    PreparedChildSession appends the final session socket option
    after these configured arguments.
    """

    if arguments is None:
        arguments = (
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            str(os.getpid()),
        )

    return ChildLaunchConfig(
        executable=str(Path(sys.executable).resolve()),
        arguments=arguments,
        startup_timeout_seconds=10.0,
        session_timeout_seconds=1.0,
        max_messages=8,
    )


def _assessment() -> TransitionPrerequisiteAssessment:
    """Return synthetic verified prerequisite evidence."""

    return TransitionPrerequisiteAssessment(
        method_id=TRUSTED_SUDO_METHOD_ID,
        results=(
            PrerequisiteResult(
                identifier="sudo.authorization_verified",
                kind=PrerequisiteKind.AUTHORIZATION_VERIFIED,
                state=PrerequisiteState.VERIFIED,
                reason="Synthetic authorization evidence.",
            ),
        ),
    )


def _permission(
    command: ExactSudoCommand,
) -> SudoCommandPermissionResult:
    """Return synthetic permission for the exact requested command."""

    return SudoCommandPermissionResult(
        method_id=TRUSTED_SUDO_METHOD_ID,
        command=command,
        state=SudoCommandPermissionState.PERMITTED,
        reason="Synthetic sudo policy permission.",
        sudo_executable="/usr/bin/sudo",
        return_code=0,
        target_uid=0,
        target_user="root",
    )


@pytest.fixture
def verification_dependencies(monkeypatch):
    """Mock both authorization stages and the execution builder."""

    prerequisite_factory = Mock()
    prerequisite_factory.return_value.assess.return_value = (
        _assessment()
    )

    permission_factory = Mock()
    permission_factory.return_value.inspect.side_effect = (
        lambda method, command: _permission(command)
    )

    command_builder = Mock(
        side_effect=lambda result, command: SudoExecutionCommand(
            sudo_executable="/usr/bin/sudo",
            target_command=command,
        )
    )

    for module in (
        "envsight.sudo_transition_preflight",
        "envsight.sudo_executor",
    ):
        monkeypatch.setattr(
            module + ".build_authorized_prerequisite_verifier",
            prerequisite_factory,
        )

        monkeypatch.setattr(
            module + ".SudoCommandPermissionVerifier",
            permission_factory,
        )

    monkeypatch.setattr(
        "envsight.sudo_executor.build_sudo_execution_command",
        command_builder,
    )

    return {
        "prerequisites": prerequisite_factory,
        "permissions": permission_factory,
        "builder": command_builder,
    }


def _ready_executor(
    config: ChildLaunchConfig | None = None,
) -> tuple[SudoExecutor, SudoTransitionPreflight]:
    """Create a real prepared endpoint with mocked sudo evidence."""

    preflight = SudoTransitionPreflight(
        _policy(),
        _config() if config is None else config,
    )

    try:
        assert preflight.inspect().ready

        executor = SudoExecutor(preflight)

        assert executor.inspect().ready

        return executor, preflight

    except BaseException:
        preflight.close()
        raise


def _prepared(
    preflight: SudoTransitionPreflight,
) -> PreparedChildSession:
    """Return the concrete prepared session for lifecycle assertions."""

    prepared = preflight._prepared

    assert isinstance(prepared, PreparedChildSession)

    return prepared


def test_valid_binding_matches_current_pid_and_endpoint(
    verification_dependencies,
) -> None:
    """The approved command must bind both exact identities."""

    executor, preflight = _ready_executor()

    try:
        prepared = _prepared(preflight)
        exact_command = preflight.exact_command

        with patch(
            "subprocess.Popen",
            side_effect=AssertionError(
                "Launch binding must never create a process."
            ),
        ):
            binding = executor.inspect_launch_binding()

        assert binding.state == SudoLaunchBindingState.VERIFIED
        assert binding.verified
        assert binding.expected_parent_pid == os.getpid()
        assert binding.socket_path == prepared.endpoint

        assert binding.method_id == TRUSTED_SUDO_METHOD_ID

        assert executor.launch_binding is binding
        assert executor.readiness is not None
        assert executor.readiness.ready

        assert not binding.root_transition_verified
        assert not executor.root_transition_verified

        assert exact_command.argv == prepared.exact_command

        assert not preflight.closed
        assert not preflight.transferred

        assert prepared.state == PreparedSessionState.PREPARED
        assert os.path.exists(prepared.endpoint)

    finally:
        executor.close()


def test_valid_binding_does_not_repeat_sudo_inspection(
    verification_dependencies,
) -> None:
    """Binding validation must not silently perform another sudo query."""

    executor, preflight = _ready_executor()

    try:
        prerequisites = verification_dependencies[
            "prerequisites"
        ].return_value.assess

        permissions = verification_dependencies[
            "permissions"
        ].return_value.inspect

        assert prerequisites.call_count == 2
        assert permissions.call_count == 2

        assert executor.inspect_launch_binding().verified

        assert prerequisites.call_count == 2
        assert permissions.call_count == 2

        verification_dependencies[
            "builder"
        ].assert_called_once()

    finally:
        executor.close()


def test_binding_before_readiness_fails_closed(
    verification_dependencies,
) -> None:
    """A prepared preflight alone cannot establish launch binding."""

    preflight = SudoTransitionPreflight(
        _policy(),
        _config(),
    )

    assert preflight.inspect().ready

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    executor = SudoExecutor(preflight)

    binding = executor.inspect_launch_binding()

    assert binding.state == SudoLaunchBindingState.BLOCKED
    assert not binding.verified
    assert binding.expected_parent_pid is None
    assert binding.socket_path is None

    assert preflight.closed
    assert prepared.closed
    assert not os.path.exists(endpoint)


@pytest.mark.parametrize(
    "arguments",
    [
        (
            "-m",
            "envsight.child_helper",
        ),
        (
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            "999999999",
        ),
        (
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            "0",
        ),
        (
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            "-1",
        ),
        (
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            "not-a-pid",
        ),
        (
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            "",
        ),
        (
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid=1234",
        ),
    ],
)
def test_missing_or_wrong_parent_pid_blocks_binding(
    verification_dependencies,
    arguments,
) -> None:
    """Incorrect parent PID arguments cannot pass binding checks."""

    executor, preflight = _ready_executor(
        _config(arguments)
    )

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    binding = executor.inspect_launch_binding()

    assert binding.state == SudoLaunchBindingState.BLOCKED
    assert not binding.verified

    assert preflight.closed
    assert prepared.closed
    assert not os.path.exists(endpoint)


def test_duplicate_parent_pid_option_is_rejected(
    verification_dependencies,
) -> None:
    """Repeated parent identity options must fail closed."""

    arguments = (
        "-m",
        "envsight.child_helper",
        "--envsight-parent-pid",
        str(os.getpid()),
        "--envsight-parent-pid",
        str(os.getpid()),
    )

    executor, preflight = _ready_executor(
        _config(arguments)
    )

    endpoint = _prepared(preflight).endpoint

    binding = executor.inspect_launch_binding()

    assert not binding.verified
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_duplicate_socket_option_is_rejected(
    verification_dependencies,
) -> None:
    """A second socket option cannot override the prepared endpoint."""

    arguments = (
        "-m",
        "envsight.child_helper",
        "--envsight-parent-pid",
        str(os.getpid()),
        "--envsight-session-socket",
        "/tmp/untrusted-socket",
    )

    executor, preflight = _ready_executor(
        _config(arguments)
    )

    endpoint = _prepared(preflight).endpoint

    binding = executor.inspect_launch_binding()

    assert not binding.verified
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_parent_pid_option_without_value_is_rejected(
    verification_dependencies,
) -> None:
    """A parent PID option cannot consume the socket option as its value."""

    arguments = (
        "-m",
        "envsight.child_helper",
        "--envsight-parent-pid",
    )

    executor, preflight = _ready_executor(
        _config(arguments)
    )

    endpoint = _prepared(preflight).endpoint

    binding = executor.inspect_launch_binding()

    assert not binding.verified
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_socket_option_with_untrusted_value_is_rejected(
    verification_dependencies,
) -> None:
    """The socket path must be the exact prepared endpoint."""

    arguments = (
        "-m",
        "envsight.child_helper",
        "--envsight-parent-pid",
        str(os.getpid()),
        "--envsight-session-socket",
        "/tmp/not-the-prepared-endpoint",
    )

    executor, preflight = _ready_executor(
        _config(arguments)
    )

    endpoint = _prepared(preflight).endpoint

    binding = executor.inspect_launch_binding()

    assert not binding.verified
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_modified_readiness_command_is_rejected(
    verification_dependencies,
) -> None:
    """Binding cannot trust an altered command in readiness evidence."""

    executor, preflight = _ready_executor()

    endpoint = _prepared(preflight).endpoint
    readiness = executor.readiness

    assert readiness is not None
    assert readiness.command is not None

    altered_command = ExactSudoCommand(
        "/usr/bin/false"
    )

    executor._readiness = replace(
        readiness,
        command=replace(
            readiness.command,
            target_command=altered_command,
        ),
    )

    binding = executor.inspect_launch_binding()

    assert not binding.verified
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_closed_preflight_cannot_pass_binding(
    verification_dependencies,
) -> None:
    """A closed endpoint cannot be revived by prior READY evidence."""

    executor, preflight = _ready_executor()

    endpoint = _prepared(preflight).endpoint

    preflight.close()

    binding = executor.inspect_launch_binding()

    assert not binding.verified
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_closed_prepared_session_cannot_pass_binding(
    verification_dependencies,
) -> None:
    """The concrete prepared endpoint must remain live."""

    executor, preflight = _ready_executor()

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    prepared.close()

    binding = executor.inspect_launch_binding()

    assert not binding.verified
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_binding_inspection_is_single_use(
    verification_dependencies,
) -> None:
    """A successful binding observation cannot be repeated."""

    executor, preflight = _ready_executor()

    try:
        first = executor.inspect_launch_binding()

        assert first.verified

        with pytest.raises(
            SudoExecutorError,
            match="single-use",
        ):
            executor.inspect_launch_binding()

        assert executor.launch_binding is first

    finally:
        executor.close()


def test_failed_binding_inspection_is_single_use(
    verification_dependencies,
) -> None:
    """A failed binding cannot be retried against stale evidence."""

    executor, preflight = _ready_executor(
        _config(
            (
                "-m",
                "envsight.child_helper",
            )
        )
    )

    assert not executor.inspect_launch_binding().verified

    with pytest.raises(
        SudoExecutorError,
        match="single-use",
    ):
        executor.inspect_launch_binding()

    assert preflight.closed


def test_successful_binding_cleanup_is_explicit(
    verification_dependencies,
) -> None:
    """Successful binding must not transfer endpoint ownership."""

    executor, preflight = _ready_executor()

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    assert executor.inspect_launch_binding().verified

    assert os.path.exists(endpoint)
    assert not preflight.transferred

    executor.close()

    assert preflight.closed
    assert prepared.closed
    assert not os.path.exists(endpoint)


def test_context_manager_closes_bound_endpoint(
    verification_dependencies,
) -> None:
    """Context exit must clean up a successfully bound endpoint."""

    executor, preflight = _ready_executor()

    endpoint = _prepared(preflight).endpoint

    with executor:
        assert executor.inspect_launch_binding().verified
        assert os.path.exists(endpoint)

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_execute_remains_disabled_after_verified_binding(
    verification_dependencies,
) -> None:
    """Verified binding must not enable sudo execution."""

    executor, preflight = _ready_executor()

    endpoint = _prepared(preflight).endpoint

    assert executor.inspect_launch_binding().verified

    with patch.object(
        subprocess,
        "Popen",
        side_effect=AssertionError(
            "A sudo subprocess must not be launched."
        ),
    ):
        with pytest.raises(
            SudoExecutorError,
            match="disabled",
        ):
            executor.execute()

    assert preflight.closed
    assert not os.path.exists(endpoint)
    assert not executor.root_transition_verified


def test_binding_does_not_claim_verified_root(
    verification_dependencies,
) -> None:
    """Command binding is not effective UID or provenance evidence."""

    executor, preflight = _ready_executor()

    try:
        binding = executor.inspect_launch_binding()

        assert binding.verified
        assert not binding.root_transition_verified
        assert not executor.root_transition_verified

        readiness = executor.readiness

        assert readiness is not None
        assert readiness.state == SudoExecutionReadinessState.READY
        assert not readiness.root_transition_verified

    finally:
        executor.close()
