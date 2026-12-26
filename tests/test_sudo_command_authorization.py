"""Regression tests for EnvSight's exact-command sudo authorization.

No test invokes the real sudo executable or attempts privilege escalation.

Coverage includes:

- Immutable exact-command validation.
- Constructor and resource-limit validation.
- Trusted transition-method enforcement.
- Explicit operator authorization requirements.
- Root target UID enforcement.
- Trusted target executable enforcement.
- Missing and untrusted sudo executables.
- Exact root-target sudo command-vector construction.
- Noninteractive, shell-free subprocess configuration.
- Successful policy checks without claiming verified root.
- Nonzero sudo exits and inconclusive results.
- Streaming capture timeouts and output overflow.
- Process-launch and capture failures.
- Process-group cleanup and pipe closure.
- Binding results to the exact inspected command and root target.
- Rejection of arbitrary command substitution.

All sudo-related subprocess launches are mocked. The tests do not
execute privileged commands or authenticate to sudo.
"""

from __future__ import annotations

import subprocess
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

from envsight.models import OperationalProfile
from envsight.policy import Authorization, InspectionPolicy
from envsight.sudo_command_authorization import (
    ExactSudoCommand,
    ROOT_TARGET_UID,
    ROOT_TARGET_USER,
    SUDO_QUERY_ARGUMENTS,
    SudoCommandPermissionResult,
    SudoCommandPermissionState,
    SudoCommandPermissionVerifier,
)
from envsight.sudo_verification import _CaptureResult
from envsight.transition_methods import (
    build_default_transition_registry,
)


METHOD_ID = "transition.sudo.root"
SUDO_PATH = "/usr/bin/sudo"
TARGET_PATH = "/usr/bin/id"


@pytest.fixture
def sudo_method():
    """Return the registered, enabled sudo transition method."""

    method = build_default_transition_registry().get(METHOD_ID)

    assert method is not None
    assert method.target_uid == ROOT_TARGET_UID
    return method


@pytest.fixture
def authorized_policy():
    """Construct an explicitly authorized Extended assessment policy.

    This fixture provides only operator-scope authorization.

    It does not establish operating-system permission or grant root.
    """

    authorization = Authorization(
        privilege_transitions_allowed=True,
        authorized_transition_names=frozenset({METHOD_ID}),
        authorization_source="test_operator_approval",
        authorization_reference="test-scope-001",
    )

    return InspectionPolicy(
        profile=OperationalProfile.EXTENDED,
        operation="assess-privesc",
        authorization=authorization,
    )


@pytest.fixture
def exact_command():
    """Return a harmless, fixed command for sudo-policy inspection."""

    return ExactSudoCommand(
        executable=TARGET_PATH,
        arguments=("-u",),
    )


@pytest.fixture
def trusted_executables():
    """Mock executable trust checks without using host filesystem state.

    This fixture affects only the module under test.

    No real sudo executable is discovered or executed.
    """

    with (
        patch(
            "envsight.sudo_command_authorization."
            "_trusted_target_executable",
            return_value=True,
        ) as target_trust,
        patch(
            "envsight.sudo_command_authorization."
            "_select_executable",
            return_value=(
                SUDO_PATH,
                "Trusted sudo executable available.",
            ),
        ) as select_sudo,
        patch(
            "envsight.sudo_command_authorization."
            "_inspect_executable",
            return_value=(
                True,
                "Sudo executable passed trust checks.",
            ),
        ) as inspect_sudo,
    ):
        yield target_trust, select_sudo, inspect_sudo


def make_process(
    *,
    return_code: int = 0,
):
    """Construct a deterministic mock for a completed subprocess."""

    process = MagicMock()

    process.pid = 54321
    process.returncode = return_code
    process.poll.return_value = return_code

    process.stdout = MagicMock()
    process.stderr = MagicMock()

    return process


def make_capture(
    *,
    stdout: bytes = b"",
    stderr: bytes = b"",
    timed_out: bool = False,
    output_exceeded: bool = False,
):
    """Construct a streaming capture result."""

    return _CaptureResult(
        stdout=stdout,
        stderr=stderr,
        timed_out=timed_out,
        output_exceeded=output_exceeded,
    )


def inspect_with_mock_subprocess(
    verifier,
    method,
    command,
    *,
    process=None,
    capture=None,
):
    """Inspect a command while replacing all subprocess activity.

    Return the inspection result and mocks so tests can verify the
    exact invocation and cleanup behavior.
    """

    if process is None:
        process = make_process()

    if capture is None:
        capture = make_capture(
            stdout=b"Command permitted.\n"
        )

    with (
        patch(
            "envsight.sudo_command_authorization."
            "subprocess.Popen",
            return_value=process,
        ) as popen,
        patch(
            "envsight.sudo_command_authorization."
            "_capture_streaming",
            return_value=capture,
        ) as streaming,
        patch(
            "envsight.sudo_command_authorization."
            "_terminate_process_group",
        ) as terminate,
    ):
        result = verifier.inspect(method, command)

    return result, popen, streaming, terminate, process


@pytest.mark.parametrize(
    "executable",
    [
        "",
        "usr/bin/id",
        "./id",
        "../id",
        "/usr/../bin/id",
        "/usr/bin/./id",
        "/usr/bin/id\x00extra",
        123,
        None,
    ],
)
def test_exact_command_rejects_invalid_executable(executable):
    """Require an absolute, canonical executable path."""

    with pytest.raises(ValueError):
        ExactSudoCommand(executable=executable)


@pytest.mark.parametrize(
    "arguments",
    [
        ["-u"],
        "-u",
        None,
        ("safe", 123),
        ("safe", None),
        ("safe\x00unsafe",),
    ],
)
def test_exact_command_rejects_invalid_arguments(arguments):
    """Reject mutable or malformed argument collections."""

    with pytest.raises(ValueError):
        ExactSudoCommand(
            executable=TARGET_PATH,
            arguments=arguments,
        )


def test_exact_command_preserves_argument_boundaries():
    """Arguments must remain distinct, ordered argv elements."""

    command = ExactSudoCommand(
        executable=TARGET_PATH,
        arguments=(
            "--",
            "argument with spaces",
            "literal;semicolon",
        ),
    )

    assert command.argv == (
        TARGET_PATH,
        "--",
        "argument with spaces",
        "literal;semicolon",
    )


def test_exact_command_is_immutable(exact_command):
    """Prevent mutation of the reviewed command after construction."""

    with pytest.raises(AttributeError):
        exact_command.executable = "/bin/sh"

    with pytest.raises(AttributeError):
        exact_command.arguments = ("-a",)


def test_root_target_constants_are_explicit():
    """The supported sudo target is root, not an implicit default."""

    assert ROOT_TARGET_UID == 0
    assert ROOT_TARGET_USER == "root"
    assert SUDO_QUERY_ARGUMENTS == (
        "-n",
        "-l",
        "-u",
        "root",
        "--",
    )


def test_constructor_accepts_valid_limits(authorized_policy):
    """Accept supported inspection resource limits."""

    verifier = SudoCommandPermissionVerifier(
        authorized_policy,
        timeout_seconds=3,
        max_output_bytes=4096,
    )

    assert verifier.timeout_seconds == 3
    assert verifier.max_output_bytes == 4096


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        16,
        True,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_constructor_rejects_invalid_timeouts(
    authorized_policy,
    timeout,
):
    """Reject non-finite and out-of-range timeout values."""

    with pytest.raises(ValueError):
        SudoCommandPermissionVerifier(
            authorized_policy,
            timeout_seconds=timeout,
        )


@pytest.mark.parametrize(
    "maximum",
    [
        0,
        -1,
        65537,
        True,
        1.5,
    ],
)
def test_constructor_rejects_invalid_output_limits(
    authorized_policy,
    maximum,
):
    """Reject invalid streaming-output budgets."""

    with pytest.raises(ValueError):
        SudoCommandPermissionVerifier(
            authorized_policy,
            max_output_bytes=maximum,
        )


def test_constructor_rejects_invalid_policy():
    """Require a structured inspection policy."""

    with pytest.raises(TypeError):
        SudoCommandPermissionVerifier("extended")


def test_inspect_rejects_invalid_method(
    authorized_policy,
    exact_command,
):
    """Reject unstructured transition-method input."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    with pytest.raises(TypeError):
        verifier.inspect(METHOD_ID, exact_command)


def test_inspect_rejects_invalid_command(
    authorized_policy,
    sudo_method,
):
    """Reject commands not represented by ExactSudoCommand."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    with pytest.raises(TypeError):
        verifier.inspect(sudo_method, (TARGET_PATH, "-u"))


def test_result_never_claims_verified_root(exact_command):
    """A successful sudo query never verifies elevated identity."""

    result = SudoCommandPermissionResult(
        method_id=METHOD_ID,
        command=exact_command,
        state=SudoCommandPermissionState.PERMITTED,
        reason="Exact-command policy query succeeded.",
    )

    assert result.permitted is True
    assert result.target_uid == 0
    assert result.target_user == "root"
    assert result.root_transition_verified is False
    assert result.target_identity_verified is False


def test_unregistered_method_is_blocked(
    authorized_policy,
    sudo_method,
    exact_command,
):
    """Reject a modified transition-method definition."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    modified_method = replace(
        sudo_method,
        identifier="transition.unregistered.root",
    )

    with patch(
        "envsight.sudo_command_authorization.subprocess.Popen",
    ) as popen:
        result = verifier.inspect(
            modified_method,
            exact_command,
        )

    assert result.state == SudoCommandPermissionState.BLOCKED
    assert result.permitted is False
    popen.assert_not_called()


def test_modified_registered_method_is_blocked(
    authorized_policy,
    sudo_method,
    exact_command,
):
    """Reject changes to the trusted method definition."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    modified_method = replace(
        sudo_method,
        enabled=False,
    )

    with patch(
        "envsight.sudo_command_authorization.subprocess.Popen",
    ) as popen:
        result = verifier.inspect(
            modified_method,
            exact_command,
        )

    assert result.state == SudoCommandPermissionState.BLOCKED
    popen.assert_not_called()


def test_modified_target_uid_is_blocked(
    authorized_policy,
    sudo_method,
    exact_command,
):
    """A modified target UID must never reach sudo inspection."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    modified_method = replace(
        sudo_method,
        target_uid=1000,
    )

    with patch(
        "envsight.sudo_command_authorization.subprocess.Popen",
    ) as popen:
        result = verifier.inspect(
            modified_method,
            exact_command,
        )

    assert result.state == SudoCommandPermissionState.BLOCKED
    assert result.permitted is False
    assert result.root_transition_verified is False
    popen.assert_not_called()


def test_operator_authorization_is_required(
    sudo_method,
    exact_command,
):
    """Default-deny operator scope must block sudo inspection."""

    policy = InspectionPolicy(
        profile=OperationalProfile.EXTENDED,
        operation="assess-privesc",
    )

    verifier = SudoCommandPermissionVerifier(policy)

    with patch(
        "envsight.sudo_command_authorization.subprocess.Popen",
    ) as popen:
        result = verifier.inspect(sudo_method, exact_command)

    assert result.state == SudoCommandPermissionState.BLOCKED
    assert result.permitted is False
    popen.assert_not_called()


def test_standalone_profile_blocks_inspection(
    sudo_method,
    exact_command,
):
    """Standalone mode must not perform transition authorization."""

    policy = InspectionPolicy(
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
    )

    verifier = SudoCommandPermissionVerifier(policy)

    with patch(
        "envsight.sudo_command_authorization.subprocess.Popen",
    ) as popen:
        result = verifier.inspect(sudo_method, exact_command)

    assert result.state == SudoCommandPermissionState.BLOCKED
    popen.assert_not_called()


def test_untrusted_target_is_blocked(
    authorized_policy,
    sudo_method,
    exact_command,
):
    """Reject a target executable that fails trust checks."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    with (
        patch(
            "envsight.sudo_command_authorization."
            "_trusted_target_executable",
            return_value=False,
        ),
        patch(
            "envsight.sudo_command_authorization.subprocess.Popen",
        ) as popen,
    ):
        result = verifier.inspect(sudo_method, exact_command)

    assert result.state == SudoCommandPermissionState.BLOCKED
    assert result.permitted is False
    popen.assert_not_called()


def test_missing_sudo_is_unavailable(
    authorized_policy,
    sudo_method,
    exact_command,
):
    """Missing sudo must not produce a positive permission result."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    with (
        patch(
            "envsight.sudo_command_authorization."
            "_trusted_target_executable",
            return_value=True,
        ),
        patch(
            "envsight.sudo_command_authorization."
            "_select_executable",
            return_value=(None, "Sudo executable not found."),
        ),
        patch(
            "envsight.sudo_command_authorization.subprocess.Popen",
        ) as popen,
    ):
        result = verifier.inspect(sudo_method, exact_command)

    assert result.state == SudoCommandPermissionState.UNAVAILABLE
    assert result.permitted is False
    popen.assert_not_called()


def test_untrusted_sudo_is_unavailable(
    authorized_policy,
    sudo_method,
    exact_command,
):
    """Reject sudo when its executable fails revalidation."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    with (
        patch(
            "envsight.sudo_command_authorization."
            "_trusted_target_executable",
            return_value=True,
        ),
        patch(
            "envsight.sudo_command_authorization."
            "_select_executable",
            return_value=(SUDO_PATH, "Sudo found."),
        ),
        patch(
            "envsight.sudo_command_authorization."
            "_inspect_executable",
            return_value=(False, "Sudo executable changed."),
        ),
        patch(
            "envsight.sudo_command_authorization.subprocess.Popen",
        ) as popen,
    ):
        result = verifier.inspect(sudo_method, exact_command)

    assert result.state == SudoCommandPermissionState.UNAVAILABLE
    assert result.permitted is False
    popen.assert_not_called()


def test_successful_query_uses_exact_command(
    authorized_policy,
    sudo_method,
    trusted_executables,
):
    """Inspect the complete command with explicit root target."""

    command = ExactSudoCommand(
        executable=TARGET_PATH,
        arguments=(
            "--",
            "value with spaces",
            "literal;semicolon",
        ),
    )

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    result, popen, streaming, terminate, process = (
        inspect_with_mock_subprocess(
            verifier,
            sudo_method,
            command,
        )
    )

    assert result.state == SudoCommandPermissionState.PERMITTED
    assert result.permitted is True
    assert result.root_transition_verified is False
    assert result.target_identity_verified is False
    assert result.target_uid == ROOT_TARGET_UID
    assert result.target_user == ROOT_TARGET_USER
    assert result.command is command
    assert result.method_id == METHOD_ID
    assert result.return_code == 0

    popen.assert_called_once()

    arguments = popen.call_args.args[0]
    options = popen.call_args.kwargs

    assert arguments == (
        SUDO_PATH,
        "-n",
        "-l",
        "-u",
        "root",
        "--",
        TARGET_PATH,
        "--",
        "value with spaces",
        "literal;semicolon",
    )

    assert options["shell"] is False
    assert options["stdin"] == subprocess.DEVNULL
    assert options["stdout"] == subprocess.PIPE
    assert options["stderr"] == subprocess.PIPE
    assert options["start_new_session"] is True
    assert options["close_fds"] is True
    assert options["cwd"] == "/"

    assert options["env"] == {
        "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
        "LANG": "C",
        "LC_ALL": "C",
    }

    streaming.assert_called_once_with(
        process,
        timeout_seconds=5.0,
        maximum_bytes=16384,
    )

    terminate.assert_not_called()
    process.stdout.close.assert_called_once()
    process.stderr.close.assert_called_once()


def test_dynamic_session_socket_is_preserved_exactly(
    authorized_policy,
    sudo_method,
    trusted_executables,
):
    """The final session endpoint must appear in the inspected argv."""

    endpoint = "/tmp/envsight-session-example/peer.sock"

    command = ExactSudoCommand(
        executable=TARGET_PATH,
        arguments=(
            "--envsight-session-socket",
            endpoint,
        ),
    )

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    result, popen, _, _, _ = inspect_with_mock_subprocess(
        verifier,
        sudo_method,
        command,
    )

    assert result.permitted is True
    assert result.command is command

    assert popen.call_args.args[0] == (
        SUDO_PATH,
        "-n",
        "-l",
        "-u",
        "root",
        "--",
        TARGET_PATH,
        "--envsight-session-socket",
        endpoint,
    )


def test_nonzero_sudo_exit_is_inconclusive(
    authorized_policy,
    sudo_method,
    exact_command,
    trusted_executables,
):
    """A failed query cannot establish command permission."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    process = make_process(return_code=1)

    result, _, _, _, _ = inspect_with_mock_subprocess(
        verifier,
        sudo_method,
        exact_command,
        process=process,
        capture=make_capture(
            stderr=b"Permission denied.",
        ),
    )

    assert result.state == SudoCommandPermissionState.INCONCLUSIVE
    assert result.permitted is False
    assert result.return_code == 1
    assert result.root_transition_verified is False
    assert result.target_identity_verified is False


def test_timeout_is_inconclusive_and_cleans_up(
    authorized_policy,
    sudo_method,
    exact_command,
    trusted_executables,
):
    """A timeout must request process-group cleanup."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    result, _, _, terminate, process = (
        inspect_with_mock_subprocess(
            verifier,
            sudo_method,
            exact_command,
            capture=make_capture(timed_out=True),
        )
    )

    assert result.state == SudoCommandPermissionState.INCONCLUSIVE
    assert result.permitted is False

    terminate.assert_called_once_with(process)

    process.stdout.close.assert_called_once()
    process.stderr.close.assert_called_once()


def test_output_overflow_is_inconclusive_and_cleans_up(
    authorized_policy,
    sudo_method,
    exact_command,
    trusted_executables,
):
    """Output overflow must fail closed and clean up the process group."""

    verifier = SudoCommandPermissionVerifier(
        authorized_policy,
        max_output_bytes=1024,
    )

    result, _, streaming, terminate, process = (
        inspect_with_mock_subprocess(
            verifier,
            sudo_method,
            exact_command,
            capture=make_capture(output_exceeded=True),
        )
    )

    assert result.state == SudoCommandPermissionState.INCONCLUSIVE
    assert result.permitted is False

    streaming.assert_called_once_with(
        process,
        timeout_seconds=5.0,
        maximum_bytes=1024,
    )

    terminate.assert_called_once_with(process)


def test_running_process_is_cleaned_up(
    authorized_policy,
    sudo_method,
    exact_command,
    trusted_executables,
):
    """A process still running after capture must be terminated."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    process = make_process(return_code=0)
    process.poll.return_value = None

    result, _, _, terminate, _ = (
        inspect_with_mock_subprocess(
            verifier,
            sudo_method,
            exact_command,
            process=process,
        )
    )

    assert result.state == SudoCommandPermissionState.PERMITTED
    terminate.assert_called_once_with(process)


def test_launch_failure_is_inconclusive(
    authorized_policy,
    sudo_method,
    exact_command,
    trusted_executables,
):
    """A subprocess launch failure cannot become permission."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    with (
        patch(
            "envsight.sudo_command_authorization.subprocess.Popen",
            side_effect=OSError("Execution denied."),
        ),
        patch(
            "envsight.sudo_command_authorization."
            "_terminate_process_group",
        ) as terminate,
    ):
        result = verifier.inspect(sudo_method, exact_command)

    assert result.state == SudoCommandPermissionState.INCONCLUSIVE
    assert result.permitted is False
    terminate.assert_not_called()


def test_capture_failure_is_inconclusive_and_cleans_up(
    authorized_policy,
    sudo_method,
    exact_command,
    trusted_executables,
):
    """Capture failures must request cleanup and fail closed."""

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    process = make_process()

    with (
        patch(
            "envsight.sudo_command_authorization.subprocess.Popen",
            return_value=process,
        ),
        patch(
            "envsight.sudo_command_authorization._capture_streaming",
            side_effect=OSError("Pipe read failed."),
        ),
        patch(
            "envsight.sudo_command_authorization."
            "_terminate_process_group",
        ) as terminate,
    ):
        result = verifier.inspect(sudo_method, exact_command)

    assert result.state == SudoCommandPermissionState.INCONCLUSIVE
    assert result.permitted is False

    terminate.assert_called_once_with(process)
    process.stdout.close.assert_called_once()
    process.stderr.close.assert_called_once()


def test_result_is_bound_to_inspected_command(
    authorized_policy,
    sudo_method,
    trusted_executables,
):
    """Permission for one command must not authorize another command."""

    first_command = ExactSudoCommand(
        executable=TARGET_PATH,
        arguments=("-u",),
    )

    second_command = ExactSudoCommand(
        executable=TARGET_PATH,
        arguments=("-g",),
    )

    verifier = SudoCommandPermissionVerifier(authorized_policy)

    result, _, _, _, _ = inspect_with_mock_subprocess(
        verifier,
        sudo_method,
        first_command,
    )

    assert result.permitted is True
    assert result.command == first_command
    assert result.command != second_command
    assert result.target_uid == 0
    assert result.target_user == "root"
    assert result.root_transition_verified is False


def test_permission_result_is_not_execution_authorization(
    exact_command,
):
    """A positive query result exposes no verified privilege identity."""

    result = SudoCommandPermissionResult(
        method_id=METHOD_ID,
        command=exact_command,
        state=SudoCommandPermissionState.PERMITTED,
        reason="Policy query succeeded.",
        sudo_executable=SUDO_PATH,
        return_code=0,
    )

    assert result.permitted is True
    assert result.target_uid == ROOT_TARGET_UID
    assert result.target_user == ROOT_TARGET_USER
    assert result.root_transition_verified is False
    assert result.target_identity_verified is False

    # The result contains no child process, session, or UID evidence.
    assert not hasattr(result, "process")
    assert not hasattr(result, "session")
    assert not hasattr(result, "effective_uid")
