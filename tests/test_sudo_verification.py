
"""Tests for EnvSight's noninteractive sudo permission verification.

No test invokes the real sudo executable or attempts privilege escalation.

Coverage includes:

- Constructor and resource-limit validation.
- Trusted transition-method enforcement.
- Missing and untrusted executables.
- Successful and unsuccessful policy inspection.
- Bounded output handling.
- Timeout and process cleanup.
- Subprocess launch failures.
- Real subprocess streaming and output overflow.
- The invariant that policy inspection never verifies root access.

Mock-based tests explicitly select the mock compatibility path.
Real subprocess tests exercise the production streaming reader.
"""

from __future__ import annotations

import subprocess
import sys

from unittest.mock import MagicMock, patch

import pytest

from envsight.sudo_verification import (
    SudoPermissionVerifier,
    SudoVerificationResult,
    SudoVerificationState,
    _capture_bounded_output,
    _capture_streaming,
    _terminate_process_group,
    inspect_builtin_sudo,
)
from envsight.transition_methods import (
    build_default_transition_registry,
)


@pytest.fixture
def sudo_method():
    """Return the registered built-in sudo transition method."""

    method = build_default_transition_registry().get(
        "transition.sudo.root"
    )

    assert method is not None
    return method


@pytest.fixture
def trusted_executable():
    """Simulate trusted sudo executable checks without filesystem access."""

    with (
        patch(
            "envsight.sudo_verification._select_executable",
            return_value=(
                "/usr/bin/sudo",
                "Trusted executable available.",
            ),
        ),
        patch(
            "envsight.sudo_verification._inspect_executable",
            return_value=(
                True,
                "Executable passed trust checks.",
            ),
        ),
    ):
        yield "/usr/bin/sudo"


def make_process(
    *,
    return_code: int = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
):
    """Create a deterministic mocked subprocess."""

    process = MagicMock()

    process.returncode = return_code
    process.communicate.return_value = (stdout, stderr)
    process.poll.return_value = return_code
    process.pid = 12345

    return process


def inspect_with_mock_process(verifier, method, process):
    """Run inspection using the explicit mock compatibility path.

    Patching subprocess.Popen changes the object referenced by
    isinstance(process, subprocess.Popen) in the implementation.

    Therefore, tests must explicitly select the mocked-process path
    rather than relying on runtime type detection of a patched class.
    """

    with (
        patch(
            "envsight.sudo_verification.subprocess.Popen",
            return_value=process,
        ) as popen,
        patch(
            "envsight.sudo_verification._has_real_pipes",
            return_value=False,
        ),
    ):
        result = verifier.inspect(method)

    return result, popen


def test_constructor_accepts_valid_limits():
    """Accept supported timeout and output limits."""

    verifier = SudoPermissionVerifier(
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
def test_constructor_rejects_invalid_timeouts(timeout):
    """Reject non-finite and out-of-range timeouts."""

    with pytest.raises(ValueError):
        SudoPermissionVerifier(timeout_seconds=timeout)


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
def test_constructor_rejects_invalid_output_limits(maximum):
    """Reject invalid output budgets."""

    with pytest.raises(ValueError):
        SudoPermissionVerifier(max_output_bytes=maximum)


def test_result_never_claims_verified_root():
    """Successful policy inspection is not root verification."""

    result = SudoVerificationResult(
        method_id="transition.sudo.root",
        state=SudoVerificationState.AVAILABLE,
        reason="Policy listing succeeded.",
    )

    assert result.listing_available is True
    assert result.root_transition_verified is False


def test_rejects_invalid_method_type():
    """Reject unstructured transition-method input."""

    verifier = SudoPermissionVerifier()

    with pytest.raises(TypeError):
        verifier.inspect("transition.sudo.root")


def test_missing_executable_is_unavailable(sudo_method):
    """Missing executable cannot authorize inspection."""

    verifier = SudoPermissionVerifier()

    with patch(
        "envsight.sudo_verification._select_executable",
        return_value=(None, "Executable not found."),
    ):
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.UNAVAILABLE
    assert result.root_transition_verified is False


def test_revalidation_failure_is_unavailable(
    sudo_method,
    trusted_executable,
):
    """Reject an executable that fails its final trust check."""

    verifier = SudoPermissionVerifier()

    with patch(
        "envsight.sudo_verification._inspect_executable",
        return_value=(False, "Executable changed."),
    ):
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.UNAVAILABLE
    assert "Executable changed" in result.reason


def test_successful_listing_is_not_root_verification(
    sudo_method,
    trusted_executable,
):
    """Accept a successful listing without claiming root access."""

    verifier = SudoPermissionVerifier()

    process = make_process(
        return_code=0,
        stdout=b"Matching Defaults entries\n",
    )

    result, popen = inspect_with_mock_process(
        verifier,
        sudo_method,
        process,
    )

    assert result.state == SudoVerificationState.AVAILABLE
    assert result.listing_available is True
    assert result.root_transition_verified is False

    arguments = popen.call_args.args[0]

    assert arguments == ("/usr/bin/sudo", "-n", "-l")
    assert popen.call_args.kwargs["shell"] is False
    assert popen.call_args.kwargs["stdin"] == subprocess.DEVNULL
    assert popen.call_args.kwargs["start_new_session"] is True
    assert popen.call_args.kwargs["close_fds"] is True


def test_nonzero_exit_is_inconclusive(
    sudo_method,
    trusted_executable,
):
    """Do not infer authorization or denial from an exit code alone."""

    verifier = SudoPermissionVerifier()

    process = make_process(
        return_code=1,
        stderr=b"Authentication required.",
    )

    result, _ = inspect_with_mock_process(
        verifier,
        sudo_method,
        process,
    )

    assert result.state == SudoVerificationState.INCONCLUSIVE
    assert result.return_code == 1
    assert result.root_transition_verified is False


def test_bounded_output_helper():
    """Retain no more than the configured output byte budget."""

    output, truncated = _capture_bounded_output(
        b"abcdef",
        b"ghijkl",
        maximum_bytes=8,
    )

    assert truncated is True
    assert len(output.encode("utf-8")) <= 8


def test_truncated_output_is_inconclusive(
    sudo_method,
    trusted_executable,
):
    """Oversized output cannot be interpreted as a successful listing."""

    verifier = SudoPermissionVerifier(
        max_output_bytes=4,
    )

    process = make_process(
        return_code=0,
        stdout=b"0123456789",
    )

    result, _ = inspect_with_mock_process(
        verifier,
        sudo_method,
        process,
    )

    assert result.state == SudoVerificationState.INCONCLUSIVE
    assert result.output_truncated is True
    assert len(result.output.encode("utf-8")) <= 4
    assert result.root_transition_verified is False


def test_timeout_is_inconclusive(
    sudo_method,
    trusted_executable,
):
    """Timeout must remain inconclusive and request process cleanup."""

    verifier = SudoPermissionVerifier(
        timeout_seconds=1,
    )

    process = make_process()

    process.communicate.side_effect = subprocess.TimeoutExpired(
        cmd=("/usr/bin/sudo", "-n", "-l"),
        timeout=1,
    )

    process.poll.return_value = None

    with (
        patch(
            "envsight.sudo_verification.subprocess.Popen",
            return_value=process,
        ),
        patch(
            "envsight.sudo_verification._has_real_pipes",
            return_value=False,
        ),
        patch(
            "envsight.sudo_verification._terminate_process_group",
        ) as terminate,
    ):
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.INCONCLUSIVE
    assert result.root_transition_verified is False

    # Cleanup may be requested by the timeout handler and finally block.
    # The cleanup implementation must be safe to invoke repeatedly.
    assert terminate.call_count >= 1

    for call in terminate.call_args_list:
        assert call.args == (process,)


def test_launch_failure_is_inconclusive(
    sudo_method,
    trusted_executable,
):
    """Process-launch failures must not become positive results."""

    verifier = SudoPermissionVerifier()

    with patch(
        "envsight.sudo_verification.subprocess.Popen",
        side_effect=OSError("Execution denied."),
    ):
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.INCONCLUSIVE
    assert result.root_transition_verified is False


def test_convenience_function_uses_builtin_method():
    """The convenience API delegates to the registered sudo method."""

    expected = SudoVerificationResult(
        method_id="transition.sudo.root",
        state=SudoVerificationState.INCONCLUSIVE,
        reason="Test result.",
    )

    with patch(
        "envsight.sudo_verification.SudoPermissionVerifier.inspect",
        return_value=expected,
    ) as inspect:
        result = inspect_builtin_sudo()

    assert result is expected
    inspect.assert_called_once()


def test_real_subprocess_output_is_bounded_during_capture():
    """Exercise streaming capture with a real, nonprivileged subprocess.

    The child writes substantially more data than the configured budget.

    The streaming reader must detect overflow without buffering the
    complete output.
    """

    process = subprocess.Popen(
        (
            sys.executable,
            "-c",
            (
                "import sys; "
                "sys.stdout.buffer.write(b'A' * 1000000); "
                "sys.stdout.flush()"
            ),
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        start_new_session=True,
        close_fds=True,
    )

    try:
        capture = _capture_streaming(
            process,
            timeout_seconds=3,
            maximum_bytes=1024,
        )

        assert capture.output_exceeded is True
        assert capture.timed_out is False
        assert len(capture.stdout) + len(capture.stderr) <= 1024

    finally:
        _terminate_process_group(process)

        if process.stdout is not None:
            process.stdout.close()

        if process.stderr is not None:
            process.stderr.close()


def test_real_subprocess_timeout_is_detected():
    """Exercise the monotonic deadline using a harmless sleeping child."""

    process = subprocess.Popen(
        (
            sys.executable,
            "-c",
            "import time; time.sleep(5)",
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        start_new_session=True,
        close_fds=True,
    )

    try:
        capture = _capture_streaming(
            process,
            timeout_seconds=0.2,
            maximum_bytes=1024,
        )

        assert capture.timed_out is True
        assert capture.output_exceeded is False

    finally:
        _terminate_process_group(process)

        if process.stdout is not None:
            process.stdout.close()

        if process.stderr is not None:
            process.stderr.close()


def test_real_subprocess_small_output_succeeds():
    """Small real-process output should be captured completely."""

    process = subprocess.Popen(
        (
            sys.executable,
            "-c",
            "print('safe-output')",
        ),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
        start_new_session=True,
        close_fds=True,
    )

    try:
        capture = _capture_streaming(
            process,
            timeout_seconds=3,
            maximum_bytes=1024,
        )

        assert capture.timed_out is False
        assert capture.output_exceeded is False
        assert capture.stdout == b"safe-output\n"
        assert capture.stderr == b""
        assert process.returncode == 0

    finally:
        _terminate_process_group(process)

        if process.stdout is not None:
            process.stdout.close()

        if process.stderr is not None:
            process.stderr.close()
