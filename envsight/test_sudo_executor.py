"""Regression tests for EnvSight's fail-closed sudo executor.

Exercise the non-executing readiness coordinator using real prepared
Unix-domain socket endpoints and mocked authorization dependencies.

No test invokes sudo, launches a child process, or changes privileges.

Security coverage:

- Successful readiness requires refreshed prerequisite evidence.
- Successful readiness requires refreshed exact-command permission.
- The execution command must match the prepared helper command.
- Changed sudo executable evidence is rejected.
- Changed target identity or method evidence is rejected.
- Missing or inconsistent original evidence is rejected.
- Invalid or unavailable prepared endpoints are rejected.
- Failed readiness closes the prepared endpoint.
- Successful readiness does not transfer endpoint ownership.
- Readiness inspection is single-use.
- Explicit execution always fails closed.
- Context-manager cleanup remains effective.
- Readiness never claims successful root acquisition.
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
    SudoExecutionReadinessState,
    SudoExecutor,
    SudoExecutorError,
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


def _config() -> ChildLaunchConfig:
    """Build a fixed helper configuration that is never executed."""

    return ChildLaunchConfig(
        executable=str(Path(sys.executable).resolve()),
        arguments=(
            "-m",
            "envsight.child_helper",
        ),
        startup_timeout_seconds=10.0,
        session_timeout_seconds=1.0,
        max_messages=8,
    )


def _policy() -> InspectionPolicy:
    """Supply a policy object for isolated mocked verification."""

    return object.__new__(InspectionPolicy)


def _assessment(
    state: PrerequisiteState = PrerequisiteState.VERIFIED,
) -> TransitionPrerequisiteAssessment:
    """Construct deterministic prerequisite assessment evidence."""

    return TransitionPrerequisiteAssessment(
        method_id=TRUSTED_SUDO_METHOD_ID,
        results=(
            PrerequisiteResult(
                identifier="sudo.authorization_verified",
                kind=PrerequisiteKind.AUTHORIZATION_VERIFIED,
                state=state,
                reason="Synthetic prerequisite evidence.",
            ),
        ),
    )


def _permission(
    command: ExactSudoCommand,
    *,
    state: SudoCommandPermissionState = (
        SudoCommandPermissionState.PERMITTED
    ),
    method_id: str = TRUSTED_SUDO_METHOD_ID,
    target_uid: int = 0,
    target_user: str = "root",
    sudo_executable: str = "/usr/bin/sudo",
) -> SudoCommandPermissionResult:
    """Construct permission evidence without executing sudo."""

    return SudoCommandPermissionResult(
        method_id=method_id,
        command=command,
        state=state,
        reason="Synthetic exact-command sudo permission.",
        sudo_executable=sudo_executable,
        return_code=(
            0
            if state == SudoCommandPermissionState.PERMITTED
            else 1
        ),
        target_uid=target_uid,
        target_user=target_user,
    )


@pytest.fixture
def dependencies(monkeypatch):
    """Mock authorization and command construction in both stages.

    The actual PreparedChildSession is retained so endpoint
    lifecycle checks and filesystem cleanup are exercised.
    """

    prerequisite_factory = Mock()
    prerequisite_factory.return_value.assess.return_value = (
        _assessment()
    )

    permission_verifier = Mock()

    permission_verifier.return_value.inspect.side_effect = (
        lambda method, command: _permission(command)
    )

    command_builder = Mock()

    command_builder.side_effect = (
        lambda result, command: SudoExecutionCommand(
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
            permission_verifier,
        )

    monkeypatch.setattr(
        "envsight.sudo_executor.build_sudo_execution_command",
        command_builder,
    )

    return {
        "prerequisites": prerequisite_factory,
        "permissions": permission_verifier,
        "builder": command_builder,
    }


def _ready_preflight() -> SudoTransitionPreflight:
    """Create and inspect a real prepared endpoint."""

    preflight = SudoTransitionPreflight(
        _policy(),
        _config(),
    )

    assert preflight.inspect().ready

    return preflight


def _prepared(
    preflight: SudoTransitionPreflight,
) -> PreparedChildSession:
    """Return the concrete endpoint retained by the preflight."""

    prepared = preflight._prepared

    assert isinstance(prepared, PreparedChildSession)

    return prepared


def test_successful_readiness_rechecks_authorization(
    dependencies,
) -> None:
    """Both inspection stages must independently query dependencies."""

    preflight = _ready_preflight()

    try:
        prepared = _prepared(preflight)
        endpoint = prepared.endpoint
        exact_command = preflight.exact_command

        executor = SudoExecutor(preflight)

        with patch(
            "subprocess.Popen",
            side_effect=AssertionError(
                "Readiness must not launch a subprocess."
            ),
        ):
            readiness = executor.inspect()

        assert readiness.state == SudoExecutionReadinessState.READY
        assert readiness.ready
        assert not readiness.root_transition_verified
        assert not executor.root_transition_verified

        assert readiness.command is not None
        assert readiness.command.target_command == exact_command
        assert readiness.command.argv[-len(exact_command.argv):] == (
            exact_command.argv
        )

        assert (
            dependencies["prerequisites"]
            .return_value.assess.call_count == 2
        )

        assert (
            dependencies["permissions"]
            .return_value.inspect.call_count == 2
        )

        dependencies["builder"].assert_called_once_with(
            preflight.result,
            exact_command,
        )

        assert not preflight.closed
        assert not preflight.transferred
        assert prepared.state == PreparedSessionState.PREPARED
        assert os.path.exists(endpoint)

    finally:
        preflight.close()


def test_successful_readiness_keeps_endpoint_owned_by_preflight(
    dependencies,
) -> None:
    """Readiness must not consume or transfer the prepared endpoint."""

    preflight = _ready_preflight()

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    try:
        readiness = SudoExecutor(preflight).inspect()

        assert readiness.ready
        assert not preflight.closed
        assert not preflight.transferred
        assert not prepared.closed
        assert os.path.exists(endpoint)

    finally:
        preflight.close()

    assert prepared.closed
    assert not os.path.exists(endpoint)


@pytest.mark.parametrize(
    "state",
    [
        PrerequisiteState.BLOCKED,
        PrerequisiteState.INCONCLUSIVE,
    ],
)
def test_refreshed_prerequisites_must_remain_verified(
    dependencies,
    state,
) -> None:
    """A changed authorization outcome invalidates readiness."""

    preflight = _ready_preflight()

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    dependencies[
        "prerequisites"
    ].return_value.assess.return_value = _assessment(state)

    readiness = SudoExecutor(preflight).inspect()

    assert readiness.state == SudoExecutionReadinessState.BLOCKED
    assert not readiness.ready
    assert readiness.command is None
    assert preflight.closed
    assert not os.path.exists(endpoint)

    dependencies["builder"].assert_not_called()


@pytest.mark.parametrize(
    "state",
    [
        SudoCommandPermissionState.BLOCKED,
        SudoCommandPermissionState.UNAVAILABLE,
        SudoCommandPermissionState.INCONCLUSIVE,
    ],
)
def test_refreshed_permission_must_remain_permitted(
    dependencies,
    state,
) -> None:
    """Revoked or inconclusive sudo policy must block readiness."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    dependencies[
        "permissions"
    ].return_value.inspect.side_effect = (
        lambda method, command: _permission(
            command,
            state=state,
        )
    )

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed
    assert not os.path.exists(endpoint)

    dependencies["builder"].assert_not_called()


@pytest.mark.parametrize(
    "mismatch",
    [
        "command",
        "method",
        "target_uid",
        "target_user",
        "sudo_executable",
    ],
)
def test_refreshed_permission_mismatch_fails_closed(
    dependencies,
    mismatch,
) -> None:
    """Fresh permission evidence must match the original request."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    def changed_permission(method, command):
        overrides = {}

        if mismatch == "command":
            overrides["command"] = ExactSudoCommand(
                "/usr/bin/false"
            )
        elif mismatch == "method":
            overrides["method_id"] = "transition.untrusted"
        elif mismatch == "target_uid":
            overrides["target_uid"] = 1000
        elif mismatch == "target_user":
            overrides["target_user"] = "nobody"
        else:
            overrides["sudo_executable"] = "/usr/local/bin/sudo"

        requested_command = overrides.pop(
            "command",
            command,
        )

        return _permission(
            requested_command,
            **overrides,
        )

    dependencies[
        "permissions"
    ].return_value.inspect.side_effect = changed_permission

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed
    assert not os.path.exists(endpoint)

    dependencies["builder"].assert_not_called()


def test_original_permission_evidence_mismatch_fails_closed(
    dependencies,
) -> None:
    """Changed original evidence cannot be repaired by fresh checks."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    result = preflight.result

    assert result is not None
    assert result.permission is not None

    preflight._result = replace(
        result,
        permission=replace(
            result.permission,
            target_uid=1000,
        ),
    )

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed
    assert not os.path.exists(endpoint)

    dependencies["builder"].assert_not_called()


def test_missing_original_permission_fails_closed(
    dependencies,
) -> None:
    """A READY label alone is insufficient permission evidence."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint
    result = preflight.result

    assert result is not None

    preflight._result = replace(
        result,
        permission=None,
    )

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_original_prerequisites_must_remain_consistent(
    dependencies,
) -> None:
    """Changed prerequisite evidence invalidates the original result."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint
    result = preflight.result

    assert result is not None

    preflight._result = replace(
        result,
        prerequisites=_assessment(
            PrerequisiteState.BLOCKED,
        ),
    )

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_closed_prepared_endpoint_fails_closed(
    dependencies,
) -> None:
    """A stale READY result cannot revive a closed endpoint."""

    preflight = _ready_preflight()

    prepared = _prepared(preflight)
    endpoint = prepared.endpoint

    prepared.close()

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_preflight_closed_before_readiness_is_rejected(
    dependencies,
) -> None:
    """An already-closed preflight cannot be used for readiness."""

    preflight = _ready_preflight()
    preflight.close()

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert readiness.command is None


def test_uninspected_preflight_is_rejected(
    dependencies,
) -> None:
    """An executor cannot manufacture its own READY preflight."""

    preflight = SudoTransitionPreflight(
        _policy(),
        _config(),
    )

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed

    dependencies["builder"].assert_not_called()


def test_command_builder_failure_closes_endpoint(
    dependencies,
) -> None:
    """An untrusted or unbuildable command cannot retain its endpoint."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    dependencies["builder"].side_effect = ValueError(
        "Executable trust inspection failed."
    )

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed
    assert not os.path.exists(endpoint)


@pytest.mark.parametrize(
    "mismatch",
    [
        "command",
        "method",
        "target_uid",
        "target_user",
        "sudo_executable",
    ],
)
def test_inconsistent_built_execution_command_is_rejected(
    dependencies,
    mismatch,
) -> None:
    """The executor must reject inconsistent command-builder output."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    def inconsistent_builder(result, command):
        overrides = {
            "sudo_executable": "/usr/bin/sudo",
            "target_command": command,
        }

        if mismatch == "command":
            overrides["target_command"] = ExactSudoCommand(
                "/usr/bin/false"
            )
        elif mismatch == "method":
            # The immutable constructor rejects an untrusted method.
            overrides["method_id"] = "transition.untrusted"
        elif mismatch == "target_uid":
            overrides["target_uid"] = 1000
        elif mismatch == "target_user":
            overrides["target_user"] = "nobody"
        else:
            overrides["sudo_executable"] = "/usr/local/bin/sudo"

        return SudoExecutionCommand(**overrides)

    dependencies["builder"].side_effect = inconsistent_builder

    readiness = SudoExecutor(preflight).inspect()

    assert not readiness.ready
    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_readiness_inspection_is_single_use(
    dependencies,
) -> None:
    """A successful coordinator cannot repeat its checks."""

    preflight = _ready_preflight()
    executor = SudoExecutor(preflight)

    try:
        assert executor.inspect().ready

        with pytest.raises(
            SudoExecutorError,
            match="single-use",
        ):
            executor.inspect()

        assert (
            dependencies["permissions"]
            .return_value.inspect.call_count == 2
        )

    finally:
        executor.close()


def test_failed_readiness_is_single_use(
    dependencies,
) -> None:
    """A blocked coordinator cannot retry using stale state."""

    preflight = _ready_preflight()

    dependencies[
        "prerequisites"
    ].return_value.assess.return_value = _assessment(
        PrerequisiteState.BLOCKED
    )

    executor = SudoExecutor(preflight)

    assert not executor.inspect().ready

    with pytest.raises(
        SudoExecutorError,
        match="single-use",
    ):
        executor.inspect()

    assert preflight.closed


def test_execute_always_fails_closed(
    dependencies,
) -> None:
    """The current executor must never launch a privileged process."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    executor = SudoExecutor(preflight)

    assert executor.inspect().ready

    with patch(
        "subprocess.Popen",
        side_effect=AssertionError(
            "Privileged execution must remain disabled."
        ),
    ):
        with pytest.raises(
            SudoExecutorError,
            match="disabled",
        ):
            executor.execute()

    assert preflight.closed
    assert not preflight.transferred
    assert not os.path.exists(endpoint)
    assert not executor.root_transition_verified


def test_execute_without_readiness_also_fails_closed(
    dependencies,
) -> None:
    """Calling execute directly must not bypass readiness checks."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    executor = SudoExecutor(preflight)

    with pytest.raises(
        SudoExecutorError,
        match="disabled",
    ):
        executor.execute()

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_context_manager_discards_untransferred_endpoint(
    dependencies,
) -> None:
    """Exiting the executor scope must close the prepared endpoint."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    with SudoExecutor(preflight) as executor:
        assert executor.inspect().ready
        assert os.path.exists(endpoint)

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_context_manager_closes_after_exception(
    dependencies,
) -> None:
    """An exception in the caller cannot leak the prepared socket."""

    preflight = _ready_preflight()

    endpoint = _prepared(preflight).endpoint

    with pytest.raises(ZeroDivisionError):
        with SudoExecutor(preflight) as executor:
            assert executor.inspect().ready
            raise ZeroDivisionError

    assert preflight.closed
    assert not os.path.exists(endpoint)


def test_constructor_rejects_invalid_preflight() -> None:
    """Only the concrete preflight API is accepted."""

    with pytest.raises(TypeError):
        SudoExecutor(object())


def test_readiness_never_proves_root_transition(
    dependencies,
) -> None:
    """READY is not evidence of effective root identity."""

    preflight = _ready_preflight()

    try:
        executor = SudoExecutor(preflight)
        readiness = executor.inspect()

        assert readiness.ready
        assert not readiness.root_transition_verified
        assert not executor.root_transition_verified

        assert readiness.command is not None
        assert not readiness.command.root_transition_verified

    finally:
        preflight.close()
