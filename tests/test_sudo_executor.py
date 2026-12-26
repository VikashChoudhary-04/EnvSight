"""Security regression tests for EnvSight sudo executor integration.

Verify that the sudo execution coordinator binds an authorized,
prepared helper command to a fixed, non-executing process-launch
specification.

Security boundaries covered:

- Launch-specification inspection requires successful readiness.
- Verified launch binding is required before specification creation.
- The approved helper command must match the prepared command.
- The socket-owner PID and endpoint must remain current.
- The prepared endpoint must remain live and owned by preflight.
- The factory must preserve the exact approved sudo argv.
- Subprocess launch settings must remain fixed and noninteractive.
- Unsafe factory results are rejected.
- Failed specification validation closes the prepared endpoint.
- Specification inspection is single-use.
- Successful inspection does not transfer endpoint ownership.
- Neither readiness nor specification proves root execution.
- Privileged execution remains disabled.

Authorization and sudo permission decisions are mocked.

Tests create real prepared Unix-domain socket endpoints but never
invoke sudo, launch a helper, or change process credentials.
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
    SUDO_EXECUTION_ARGUMENTS,
    SudoExecutionCommand,
)
from envsight.sudo_executor import (
    SudoExecutor,
    SudoExecutorError,
    SudoLaunchSpecificationState,
)
from envsight.sudo_process_factory import (
    SudoProcessFactory,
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


def _config() -> ChildLaunchConfig:
    """Construct the exact helper command without executing it."""

    return ChildLaunchConfig(
        executable=str(Path(sys.executable).resolve()),
        arguments=(
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            str(os.getpid()),
        ),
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
    """Return synthetic sudo permission for the exact command."""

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
    """Replace authorization decisions with deterministic evidence.

    The preflight and executor both use the mocked prerequisite
    and permission providers.

    The execution-command builder is mocked so these tests focus
    on integration and lifecycle rather than filesystem trust.
    """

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


def _ready_executor() -> tuple[SudoExecutor, SudoTransitionPreflight]:
    """Create a live preflight and successful readiness observation."""

    preflight = SudoTransitionPreflight(
        _policy(),
        _config(),
    )

    try:
        assert preflight.inspect().ready

        executor = SudoExecutor(preflight)

        assert executor.inspect().ready

        return executor, preflight

    except BaseException:
        preflight.close()
        raise


def _bound_executor() -> tuple[SudoExecutor, SudoTransitionPreflight]:
    """Create a coordinator with verified exact launch binding."""

    executor, preflight = _ready_executor()

    try:
        assert executor.inspect_launch_binding().verified

        return executor, preflight

    except BaseException:
        preflight.close()
        raise


def _prepared(
    preflight: SudoTransitionPreflight,
) -> PreparedChildSession:
    """Return the concrete prepared session for lifecycle checks."""

    prepared = preflight._prepared

    assert isinstance(prepared, PreparedChildSession)

    return prepared


def test_valid_specification_preserves_exact_approved_argv(
    verification_dependencies,
) -> None:
    """The integrated factory must preserve the approved command."""

    executor, preflight = _bound_executor()

    try:
        prepared = _prepared(preflight)
        readiness = executor.readiness

        assert readiness is not None
        assert readiness.command is not None

        with patch(
            "subprocess.Popen",
            side_effect=AssertionError(
                "Specification inspection must not launch a process."
            ),
        ) as popen:
            result = executor.inspect_launch_specification()

        popen.assert_not_called()

        assert result.state == SudoLaunchSpecificationState.PREPARED
        assert result.prepared
        assert result.method_id == TRUSTED_SUDO_METHOD_ID

        spec = result.specification

        assert spec is not None
        assert spec.prepared

        assert spec.argv == readiness.command.argv
        assert spec.argv == (
            "/usr/bin/sudo",
            *SUDO_EXECUTION_ARGUMENTS,
            *prepared.exact_command,
        )

        assert executor.launch_specification is result

        assert not result.root_transition_verified
        assert not spec.root_transition_verified
        assert not executor.root_transition_verified

    finally:
        executor.close()


def test_specification_enforces_fixed_subprocess_controls(
    verification_dependencies,
) -> None:
    """The integrated specification must use safe launch settings."""

    executor, preflight = _bound_executor()

    try:
        result = executor.inspect_launch_specification()

        assert result.prepared
        assert result.specification is not None

        spec = result.specification

        assert spec.cwd == "/"
        assert spec.environment == (
            ("LANG", "C"),
            ("LC_ALL", "C"),
            ("PATH", "/usr/sbin:/usr/bin:/sbin:/bin"),
        )

        assert spec.shell is False
        assert spec.close_fds is True
        assert spec.start_new_session is True

        assert spec.stdin_devnull is True
        assert spec.stdout_devnull is True
        assert spec.stderr_devnull is True

    finally:
        executor.close()


def test_specification_does_not_repeat_authorization_queries(
    verification_dependencies,
) -> None:
    """Structural factory integration must not requery sudo policy."""

    executor, preflight = _bound_executor()

    try:
        prerequisites = verification_dependencies[
            "prerequisites"
        ].return_value.assess

        permissions = verification_dependencies[
            "permissions"
        ].return_value.inspect

        assert prerequisites.call_count == 2
        assert permissions.call_count == 2

        assert executor.inspect_launch_specification().prepared

        assert prerequisites.call_count == 2
        assert permissions.call_count == 2

        verification_dependencies[
            "builder"
        ].assert_called_once()

    finally:
        executor.close()


def test_specification_before_readiness_fails_closed(
    verification_dependencies,
) -> None:
    """Preflight readiness alone is not executor authorization."""

    preflight = SudoTransitionPreflight(
        _policy(),
        _config(),
    )

    assert preflight.inspect().ready

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    executor = SudoExecutor(preflight)

    result = executor.inspect_launch_specification()

    assert result.state == SudoLaunchSpecificationState.BLOCKED
    assert not result.prepared
    assert result.specification is None

    assert preflight.closed
    assert prepared.closed
    assert not os.path.exists(endpoint)


def test_specification_without_launch_binding_fails_closed(
    verification_dependencies,
) -> None:
    """Successful readiness cannot bypass launch-binding inspection."""

    executor, preflight = _ready_executor()

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    result = executor.inspect_launch_specification()

    assert result.state == SudoLaunchSpecificationState.BLOCKED
    assert not result.prepared
    assert result.specification is None

    assert preflight.closed
    assert prepared.closed
    assert not os.path.exists(endpoint)


def test_stale_parent_pid_binding_fails_closed(
    verification_dependencies,
) -> None:
    """An altered owner PID cannot authorize a launch specification."""

    executor, preflight = _bound_executor()

    endpoint = _prepared(preflight).endpoint
    binding = executor.launch_binding

    assert binding is not None

    executor._launch_binding = replace(
        binding,
        expected_parent_pid=os.getpid() + 1,
    )

    result = executor.inspect_launch_specification()

    assert not result.prepared
    assert result.specification is None

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_stale_socket_binding_fails_closed(
    verification_dependencies,
) -> None:
    """A substituted socket path cannot pass integration checks."""

    executor, preflight = _bound_executor()

    endpoint = _prepared(preflight).endpoint
    binding = executor.launch_binding

    assert binding is not None

    executor._launch_binding = replace(
        binding,
        socket_path="/tmp/envsight-untrusted-endpoint.sock",
    )

    result = executor.inspect_launch_specification()

    assert not result.prepared
    assert result.specification is None

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_modified_approved_command_fails_closed(
    verification_dependencies,
) -> None:
    """A changed execution target must not reach the process factory."""

    executor, preflight = _bound_executor()

    endpoint = _prepared(preflight).endpoint
    readiness = executor.readiness

    assert readiness is not None
    assert readiness.command is not None

    executor._readiness = replace(
        readiness,
        command=replace(
            readiness.command,
            target_command=ExactSudoCommand(
                "/usr/bin/false",
            ),
        ),
    )

    result = executor.inspect_launch_specification()

    assert not result.prepared
    assert result.specification is None

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_closed_preflight_cannot_prepare_specification(
    verification_dependencies,
) -> None:
    """Prior verification cannot revive a closed preflight."""

    executor, preflight = _bound_executor()

    endpoint = _prepared(preflight).endpoint

    preflight.close()

    result = executor.inspect_launch_specification()

    assert not result.prepared
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_closed_prepared_endpoint_cannot_prepare_specification(
    verification_dependencies,
) -> None:
    """The actual socket endpoint must remain available."""

    executor, preflight = _bound_executor()

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    prepared.close()

    result = executor.inspect_launch_specification()

    assert not result.prepared
    assert preflight.closed
    assert prepared.closed
    assert not os.path.exists(endpoint)


def test_specification_inspection_is_single_use(
    verification_dependencies,
) -> None:
    """A successful specification cannot be requested repeatedly."""

    executor, preflight = _bound_executor()

    try:
        first = executor.inspect_launch_specification()

        assert first.prepared

        with pytest.raises(
            SudoExecutorError,
            match="single-use",
        ):
            executor.inspect_launch_specification()

        assert executor.launch_specification is first

    finally:
        executor.close()


def test_failed_specification_inspection_is_single_use(
    verification_dependencies,
) -> None:
    """Failed inspection cannot be retried with stale evidence."""

    executor, preflight = _ready_executor()

    first = executor.inspect_launch_specification()

    assert not first.prepared

    with pytest.raises(
        SudoExecutorError,
        match="single-use",
    ):
        executor.inspect_launch_specification()

    assert preflight.closed


def test_successful_specification_preserves_endpoint_ownership(
    verification_dependencies,
) -> None:
    """Preparing argv must not transfer or consume the endpoint."""

    executor, preflight = _bound_executor()

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    result = executor.inspect_launch_specification()

    assert result.prepared

    assert not preflight.closed
    assert not preflight.transferred

    assert prepared.state == PreparedSessionState.PREPARED
    assert os.path.exists(endpoint)

    executor.close()

    assert preflight.closed
    assert prepared.closed
    assert not os.path.exists(endpoint)


def test_context_manager_cleans_up_prepared_specification(
    verification_dependencies,
) -> None:
    """Context exit must clean up an unused prepared endpoint."""

    executor, preflight = _bound_executor()

    endpoint = _prepared(preflight).endpoint

    with executor:
        result = executor.inspect_launch_specification()

        assert result.prepared
        assert os.path.exists(endpoint)

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_factory_launch_is_never_called_during_inspection(
    verification_dependencies,
) -> None:
    """The executor must never call the disabled factory launcher."""

    executor, preflight = _bound_executor()

    try:
        with patch.object(
            SudoProcessFactory,
            "launch",
            side_effect=AssertionError(
                "Specification inspection called factory.launch()."
            ),
        ) as launch:
            result = executor.inspect_launch_specification()

        assert result.prepared
        launch.assert_not_called()

    finally:
        executor.close()


def test_unsafe_factory_specification_fails_closed(
    verification_dependencies,
) -> None:
    """The coordinator must reject unsafe factory output."""

    executor, preflight = _bound_executor()

    endpoint = _prepared(preflight).endpoint

    original_spec = SudoProcessFactory(
        executor.readiness.command,
        _prepared(preflight).exact_command,
    ).specification

    unsafe_spec = replace(
        original_spec,
        shell=True,
    )

    with patch(
        "envsight.sudo_executor.SudoProcessFactory"
    ) as factory_class:
        factory_class.return_value.specification = unsafe_spec
        factory_class.return_value.root_transition_verified = False

        result = executor.inspect_launch_specification()

    assert not result.prepared
    assert result.specification is None

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_execute_remains_disabled_after_prepared_specification(
    verification_dependencies,
) -> None:
    """A prepared specification cannot enable privileged execution."""

    executor, preflight = _bound_executor()

    endpoint = _prepared(preflight).endpoint

    assert executor.inspect_launch_specification().prepared

    with patch.object(
        subprocess,
        "Popen",
        side_effect=AssertionError(
            "A sudo subprocess must not be launched."
        ),
    ) as popen:
        with pytest.raises(
            SudoExecutorError,
            match="disabled",
        ):
            executor.execute()

    popen.assert_not_called()

    assert preflight.closed
    assert not os.path.exists(endpoint)
    assert not executor.root_transition_verified


def test_prepared_specification_never_claims_verified_root(
    verification_dependencies,
) -> None:
    """Specification preparation is not kernel identity evidence."""

    executor, preflight = _bound_executor()

    try:
        result = executor.inspect_launch_specification()

        assert result.prepared
        assert result.specification is not None

        assert not result.root_transition_verified
        assert not result.specification.root_transition_verified
        assert not executor.root_transition_verified

    finally:
        executor.close()
