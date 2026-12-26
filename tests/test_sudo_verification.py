"""Tests for EnvSight's noninteractive sudo permission verification.

These tests never invoke the real sudo executable or attempt escalation.

They cover:

- Constructor validation.
- Trusted method enforcement.
- Missing or untrusted executables.
- Successful and unsuccessful policy inspection.
- Output truncation.
- Timeout handling and process cleanup.
- Process-launch failures.
- The invariant that policy listing never verifies root access.

The streaming-output regression tests are marked as expected failures
until the corresponding implementation is hardened.
"""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

import pytest

from envsight.sudo_verification import (
    SudoPermissionVerifier,
    SudoVerificationResult,
    SudoVerificationState,
    _capture_bounded_output,
    inspect_builtin_sudo,
)
from envsight.transition_methods import (
    build_default_transition_registry,
)


@pytest.fixture
def sudo_method():
    """Return the built-in, trusted sudo method."""

    method = build_default_transition_registry().get(
        "transition.sudo.root"
    )
    assert method is not None
    return method


@pytest.fixture
def trusted_executable():
    """Simulate a trusted executable without inspecting the host."""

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
    """Construct a mocked subprocess with deterministic output."""

    process = MagicMock()
    process.returncode = return_code
    process.communicate.return_value = (stdout, stderr)
    process.poll.return_value = return_code
    process.pid = 12345
    return process


def test_constructor_accepts_valid_limits():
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
        float("nan"),
    ],
)
def test_constructor_rejects_invalid_timeouts(timeout):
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
    with pytest.raises(ValueError):
        SudoPermissionVerifier(max_output_bytes=maximum)


def test_result_never_claims_verified_root():
    result = SudoVerificationResult(
        method_id="transition.sudo.root",
        state=SudoVerificationState.AVAILABLE,
        reason="Policy listing succeeded.",
    )

    assert result.listing_available is True
    assert result.root_transition_verified is False


def test_rejects_invalid_method_type():
    verifier = SudoPermissionVerifier()

    with pytest.raises(TypeError):
        verifier.inspect("transition.sudo.root")


def test_missing_executable_is_unavailable(sudo_method):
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
    verifier = SudoPermissionVerifier()
    process = make_process(
        return_code=0,
        stdout=b"Matching Defaults entries\n",
    )

    with patch(
        "envsight.sudo_verification.subprocess.Popen",
        return_value=process,
    ) as popen:
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.AVAILABLE
    assert result.listing_available is True
    assert result.root_transition_verified is False

    arguments = popen.call_args.args[0]

    assert arguments == ("/usr/bin/sudo", "-n", "-l")
    assert popen.call_args.kwargs["shell"] is False
    assert popen.call_args.kwargs["stdin"] == subprocess.DEVNULL
    assert popen.call_args.kwargs["start_new_session"] is True


def test_nonzero_exit_is_inconclusive(
    sudo_method,
    trusted_executable,
):
    verifier = SudoPermissionVerifier()
    process = make_process(
        return_code=1,
        stderr=b"Authentication required.",
    )

    with patch(
        "envsight.sudo_verification.subprocess.Popen",
        return_value=process,
    ):
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.INCONCLUSIVE
    assert result.return_code == 1
    assert result.root_transition_verified is False


def test_bounded_output_helper():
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
    verifier = SudoPermissionVerifier(max_output_bytes=4)
    process = make_process(
        return_code=0,
        stdout=b"0123456789",
    )

    with patch(
        "envsight.sudo_verification.subprocess.Popen",
        return_value=process,
    ):
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.INCONCLUSIVE
    assert result.output_truncated is True
    assert len(result.output.encode("utf-8")) <= 4


def test_timeout_is_inconclusive(
    sudo_method,
    trusted_executable,
):
    verifier = SudoPermissionVerifier(timeout_seconds=1)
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
            "envsight.sudo_verification._terminate_process_group",
        ) as terminate,
    ):
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.INCONCLUSIVE
    terminate.assert_called_once_with(process)


def test_launch_failure_is_inconclusive(
    sudo_method,
    trusted_executable,
):
    verifier = SudoPermissionVerifier()

    with patch(
        "envsight.sudo_verification.subprocess.Popen",
        side_effect=OSError("Execution denied."),
    ):
        result = verifier.inspect(sudo_method)

    assert result.state == SudoVerificationState.INCONCLUSIVE
    assert result.root_transition_verified is False


def test_convenience_function_uses_builtin_method():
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


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Streaming output enforcement is not implemented yet."
    ),
)
def test_output_is_bounded_during_capture(
    sudo_method,
    trusted_executable,
):
    """Future regression: do not use unbounded communicate().

    This test becomes mandatory when streaming capture is implemented.
    """

    verifier = SudoPermissionVerifier(max_output_bytes=1024)
    process = make_process(stdout=b"safe")

    with patch(
        "envsight.sudo_verification.subprocess.Popen",
        return_value=process,
    ):
        verifier.inspect(sudo_method)

    # The current implementation calls communicate(), which buffers
    # the complete output before applying its configured limit.
    assert process.communicate.call_count == 0
