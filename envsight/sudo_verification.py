
"""EnvSight — bounded, noninteractive sudo permission verification.

Inspect sudo policy availability without executing privileged commands.

This module is deliberately separate from transition execution.

Security properties:

- Only the trusted built-in sudo transition method is supported.
- Executable candidates come exclusively from the trusted method registry.
- Filesystem trust checks are repeated immediately before inspection.
- The only permitted command arguments are "-n" and "-l".
- No shell, password input, or interactive authentication is used.
- Standard input is disconnected.
- Execution time and captured output are bounded.
- Child processes are terminated on timeout.
- Raw sudo output is not treated as executable authorization.
- A successful policy listing never proves root access.
- Unknown, ambiguous, and failed checks do not become positive grants.

This is an inspection component, not a privilege-escalation executor.
"""

from __future__ import annotations

import os
import signal
import subprocess

from dataclasses import dataclass
from enum import Enum

from .transition_methods import (
    TransitionMethod,
    build_default_transition_registry,
)
from .transition_prerequisites import (
    _inspect_executable,
    _select_executable,
)


class SudoVerificationState(str, Enum):
    """Classification of a noninteractive sudo policy inspection."""

    AVAILABLE = "available"
    AUTHENTICATION_REQUIRED = "authentication_required"
    DENIED = "denied"
    INCONCLUSIVE = "inconclusive"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class SudoVerificationResult:
    """Bounded result of inspecting sudo policy availability.

    AVAILABLE means that the policy-listing command completed successfully.

    It does not mean that any particular privileged command is permitted,
    that authentication is unnecessary for execution, or that root access
    has been established.
    """

    method_id: str
    state: SudoVerificationState
    reason: str
    executable: str | None = None
    return_code: int | None = None
    output: str = ""
    output_truncated: bool = False

    @property
    def listing_available(self) -> bool:
        """Whether sudo returned a successful policy listing."""

        return self.state == SudoVerificationState.AVAILABLE

    @property
    def root_transition_verified(self) -> bool:
        """Policy inspection alone never verifies a root transition."""

        return False


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    """Terminate a timed-out inspection process and its process group."""

    if process.poll() is not None:
        return

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        try:
            process.kill()
        except OSError:
            pass

    try:
        process.wait(timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        pass


def _capture_bounded_output(
    stdout: bytes,
    stderr: bytes,
    *,
    maximum_bytes: int,
) -> tuple[str, bool]:
    """Decode bounded diagnostic output.

    Sudo diagnostics may contain environment-specific details.
    Callers must avoid automatically publishing this output in reports.
    """

    combined = stdout + (b"\n" if stdout and stderr else b"") + stderr
    truncated = len(combined) > maximum_bytes
    bounded = combined[:maximum_bytes]

    return bounded.decode("utf-8", errors="replace"), truncated


class SudoPermissionVerifier:
    """Inspect the built-in sudo method using a fixed command.

    The verifier does not accept arbitrary commands or argument lists.

    The result must not be used as a replacement for exact-command
    authorization or independently verified elevated identity.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = 5.0,
        max_output_bytes: int = 16384,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not 0 < timeout_seconds <= 15
        ):
            raise ValueError(
                "Timeout must be greater than zero and at most 15 seconds."
            )

        if (
            type(max_output_bytes) is not int
            or not 0 < max_output_bytes <= 65536
        ):
            raise ValueError(
                "Maximum output must be between 1 and 65536 bytes."
            )

        self.timeout_seconds = float(timeout_seconds)
        self.max_output_bytes = max_output_bytes
        self._registry = build_default_transition_registry()

    def inspect(
        self,
        method: TransitionMethod,
    ) -> SudoVerificationResult:
        """Perform one bounded, noninteractive sudo policy inspection.

        This method intentionally does not consult operator authorization.
        The caller must authorize even this inspection under the active
        assessment policy before invoking it.

        No privilege transition is attempted.
        """

        if not isinstance(method, TransitionMethod):
            raise TypeError("A TransitionMethod is required.")

        registered = self._registry.get(method.identifier)

        if registered is None or registered != method:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.DENIED,
                reason="Method does not match a trusted registry definition.",
            )

        if method.identifier != "transition.sudo.root" or not method.enabled:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.DENIED,
                reason="Only the enabled built-in sudo method is supported.",
            )

        executable, reason = _select_executable(method)

        if executable is None:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.UNAVAILABLE,
                reason=reason,
            )

        # Repeat filesystem checks as close as possible to process launch.
        # This is not a complete defense against filesystem replacement
        # races; future execution components require their own checks.
        trusted, reason = _inspect_executable(executable)

        if not trusted:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.UNAVAILABLE,
                reason=reason,
                executable=executable,
            )

        process: subprocess.Popen[bytes] | None = None

        try:
            # -n: never request interactive authentication.
            # -l: list permitted commands; do not execute them.
            #
            # No shell is involved. Standard input is disconnected.
            process = subprocess.Popen(
                (executable, "-n", "-l"),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                start_new_session=True,
                close_fds=True,
                cwd="/",
            )

            try:
                stdout, stderr = process.communicate(
                    timeout=self.timeout_seconds
                )
            except subprocess.TimeoutExpired:
                _terminate_process_group(process)

                return SudoVerificationResult(
                    method_id=method.identifier,
                    state=SudoVerificationState.INCONCLUSIVE,
                    reason="Sudo policy inspection exceeded its timeout.",
                    executable=executable,
                )

        except (OSError, ValueError):
            if process is not None:
                _terminate_process_group(process)

            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.INCONCLUSIVE,
                reason="Sudo policy inspection could not be started.",
                executable=executable,
            )

        output, truncated = _capture_bounded_output(
            stdout,
            stderr,
            maximum_bytes=self.max_output_bytes,
        )

        # A truncated listing cannot be safely interpreted as complete.
        if truncated:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.INCONCLUSIVE,
                reason="Sudo policy output exceeded the configured limit.",
                executable=executable,
                return_code=process.returncode,
                output=output,
                output_truncated=True,
            )

        if process.returncode == 0:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.AVAILABLE,
                reason=(
                    "Noninteractive sudo policy listing succeeded. "
                    "Exact-command permission and root access remain unverified."
                ),
                executable=executable,
                return_code=process.returncode,
                output=output,
            )

        # Sudo diagnostics differ between distributions, configurations,
        # locales, and authentication modules. Do not infer exact command
        # permissions from a nonzero exit code.
        return SudoVerificationResult(
            method_id=method.identifier,
            state=SudoVerificationState.INCONCLUSIVE,
            reason=(
                "Noninteractive sudo policy inspection did not succeed. "
                "Authentication requirements or policy denial could not "
                "be established reliably."
            ),
            executable=executable,
            return_code=process.returncode,
            output=output,
        )


def inspect_builtin_sudo(
    *,
    timeout_seconds: float = 5.0,
    max_output_bytes: int = 16384,
) -> SudoVerificationResult:
    """Convenience inspection for the trusted built-in sudo method.

    The caller remains responsible for enforcing the active inspection
    policy before invoking this function.
    """

    registry = build_default_transition_registry()
    method = registry.get("transition.sudo.root")

    if method is None:
        return SudoVerificationResult(
            method_id="transition.sudo.root",
            state=SudoVerificationState.UNAVAILABLE,
            reason="Built-in sudo transition method is unavailable.",
        )

    verifier = SudoPermissionVerifier(
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
    )

    return verifier.inspect(method)
