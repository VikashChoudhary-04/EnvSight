"""EnvSight — bounded, noninteractive sudo permission verification.

Inspect sudo policy availability without executing privileged commands.

Security properties:

- Only the trusted built-in sudo transition method is supported.
- Executable paths come exclusively from the trusted method registry.
- Filesystem trust checks are repeated before inspection.
- The only permitted sudo arguments are "-n" and "-l".
- No shell, password input, or interactive authentication is used.
- Standard input is disconnected.
- Real subprocess output is bounded during capture, not afterward.
- Execution time is bounded using a monotonic deadline.
- Process-group cleanup does not depend on the leader remaining alive.
- Sudo output is never treated as executable authorization.
- Successful policy listing never proves root access.
- Ambiguous and failed checks never become positive grants.

Process groups provide best-effort cleanup, not a security sandbox.
Descendants that create independent sessions are not contained.

This module is an inspection component, not a privilege-escalation
executor. Its caller must enforce the active inspection policy.
"""

from __future__ import annotations

import math
import os
import selectors
import signal
import subprocess
import time

from dataclasses import dataclass
from enum import Enum
from typing import BinaryIO

from .transition_methods import (
    TransitionMethod,
    build_default_transition_registry,
)
from .transition_prerequisites import (
    _inspect_executable,
    _select_executable,
)


# Retain the original subprocess class before test-time patching.
#
# Mocking subprocess.Popen replaces the module attribute with a mock.
# Using the saved class prevents invalid isinstance() checks and keeps
# real subprocesses on the bounded streaming path.
_REAL_POPEN_CLASS = subprocess.Popen


class SudoVerificationState(str, Enum):
    """Classification of noninteractive sudo policy inspection."""

    AVAILABLE = "available"
    AUTHENTICATION_REQUIRED = "authentication_required"
    DENIED = "denied"
    INCONCLUSIVE = "inconclusive"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class SudoVerificationResult:
    """Bounded result of sudo policy inspection.

    AVAILABLE means that sudo's policy-listing command succeeded.

    It does not establish exact-command permission, passwordless
    execution, or an elevated process identity.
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
        """Policy inspection never verifies a root transition."""

        return False


@dataclass(frozen=True, slots=True)
class _CaptureResult:
    """Internal bounded subprocess-capture outcome."""

    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    output_exceeded: bool = False


def _terminate_process_group(
    process: subprocess.Popen[bytes],
) -> None:
    """Best-effort termination of the original subprocess group.

    Every real inspection subprocess starts a new session, so its
    original PID is also its initial process-group identifier.

    A group leader may exit while descendants remain alive. Therefore,
    process.poll() must not determine whether killpg() is attempted.

    A valid positive PID and a check against the caller's process group
    prevent accidental signaling of the current process group.

    This is not a complete containment mechanism. Descendants that
    leave the original group are outside its reach. PID reuse is also
    not eliminated by this best-effort cleanup mechanism.
    """

    try:
        pid = process.pid

        if (
            type(pid) is not int
            or pid <= 0
        ):
            return

        # Never signal the process group containing EnvSight itself.
        if pid == os.getpgrp():
            return

        try:
            # Attempt group termination even when the leader exited.
            # Descendants may still hold inherited output pipes.
            os.killpg(pid, signal.SIGKILL)

        except ProcessLookupError:
            # The original group no longer exists.
            pass

        except PermissionError:
            # A direct kill is only a fallback; it cannot guarantee
            # termination of other group members.
            try:
                if process.poll() is None:
                    process.kill()
            except (OSError, ValueError):
                pass

        except OSError:
            try:
                if process.poll() is None:
                    process.kill()
            except (OSError, ValueError):
                pass

        # Reap the original child where possible. Descendants are not
        # necessarily children of this process and cannot be reaped here.
        try:
            process.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass

    except (OSError, ValueError, TypeError):
        # Cleanup failure must never convert an inspection into success.
        pass


def _capture_bounded_output(
    stdout: bytes,
    stderr: bytes,
    *,
    maximum_bytes: int,
) -> tuple[str, bool]:
    """Decode output while enforcing a final byte ceiling.

    This helper preserves compatibility with existing tests and
    callers. Real subprocesses are independently bounded during
    streaming capture.
    """

    separator = b"\n" if stdout and stderr else b""
    combined = stdout + separator + stderr

    truncated = len(combined) > maximum_bytes
    bounded = combined[:maximum_bytes]

    return bounded.decode(
        "utf-8",
        errors="replace",
    ), truncated


def _capture_streaming(
    process: subprocess.Popen[bytes],
    *,
    timeout_seconds: float,
    maximum_bytes: int,
) -> _CaptureResult:
    """Capture real subprocess pipes with a shared output budget.

    A selector monitors stdout and stderr without buffering unlimited
    output. At most maximum_bytes are retained across both streams.

    Reading one additional byte detects overflow without retaining
    that byte.

    The same monotonic deadline applies to pipe capture and process
    completion.

    Pipe EOF alone does not prove that the child has exited.
    """

    if process.stdout is None or process.stderr is None:
        raise ValueError(
            "Subprocess stdout and stderr pipes are required."
        )

    deadline = time.monotonic() + timeout_seconds

    captured: dict[str, bytearray] = {
        "stdout": bytearray(),
        "stderr": bytearray(),
    }

    total_bytes = 0

    with selectors.DefaultSelector() as selector:
        streams: tuple[tuple[str, BinaryIO], ...] = (
            ("stdout", process.stdout),
            ("stderr", process.stderr),
        )

        for name, stream in streams:
            descriptor = stream.fileno()

            os.set_blocking(
                descriptor,
                False,
            )

            selector.register(
                stream,
                selectors.EVENT_READ,
                name,
            )

        while selector.get_map():
            remaining = deadline - time.monotonic()

            if remaining <= 0:
                return _CaptureResult(
                    stdout=bytes(captured["stdout"]),
                    stderr=bytes(captured["stderr"]),
                    timed_out=True,
                )

            events = selector.select(
                timeout=remaining
            )

            if not events:
                continue

            for key, _ in events:
                name = key.data
                stream = key.fileobj

                # One extra byte is sufficient to detect overflow.
                read_size = min(
                    4096,
                    maximum_bytes - total_bytes + 1,
                )

                try:
                    chunk = os.read(
                        stream.fileno(),
                        read_size,
                    )
                except BlockingIOError:
                    continue

                if not chunk:
                    selector.unregister(stream)
                    continue

                available = maximum_bytes - total_bytes

                if len(chunk) > available:
                    captured[name].extend(
                        chunk[:available]
                    )

                    return _CaptureResult(
                        stdout=bytes(captured["stdout"]),
                        stderr=bytes(captured["stderr"]),
                        output_exceeded=True,
                    )

                captured[name].extend(chunk)
                total_bytes += len(chunk)

    # Both pipes reached EOF, but the child might still be running.
    remaining = deadline - time.monotonic()

    if remaining <= 0:
        return _CaptureResult(
            stdout=bytes(captured["stdout"]),
            stderr=bytes(captured["stderr"]),
            timed_out=True,
        )

    try:
        process.wait(timeout=remaining)

    except subprocess.TimeoutExpired:
        return _CaptureResult(
            stdout=bytes(captured["stdout"]),
            stderr=bytes(captured["stderr"]),
            timed_out=True,
        )

    return _CaptureResult(
        stdout=bytes(captured["stdout"]),
        stderr=bytes(captured["stderr"]),
    )


def _capture_legacy_mock(
    process: subprocess.Popen[bytes],
    *,
    timeout_seconds: float,
    maximum_bytes: int,
) -> _CaptureResult:
    """Compatibility adapter for existing mocked subprocess tests.

    Real subprocesses must always use _capture_streaming.

    Test doubles expose communicate() without actual operating-system
    pipe descriptors. This adapter exists only for those test doubles.
    """

    try:
        stdout, stderr = process.communicate(
            timeout=timeout_seconds
        )

    except subprocess.TimeoutExpired:
        return _CaptureResult(
            stdout=b"",
            stderr=b"",
            timed_out=True,
        )

    if (
        not isinstance(stdout, bytes)
        or not isinstance(stderr, bytes)
    ):
        raise TypeError(
            "Mocked subprocess output must contain bytes."
        )

    separator_size = 1 if stdout and stderr else 0

    total_size = (
        len(stdout)
        + len(stderr)
        + separator_size
    )

    if total_size > maximum_bytes:
        return _CaptureResult(
            stdout=stdout[:maximum_bytes],
            stderr=stderr[:maximum_bytes],
            output_exceeded=True,
        )

    return _CaptureResult(
        stdout=stdout,
        stderr=stderr,
    )


def _has_real_pipes(
    process: subprocess.Popen[bytes],
) -> bool:
    """Check whether a real subprocess exposes both required pipes.

    Use the preserved Popen class so monkeypatching does not change
    the meaning of the type check.
    """

    if not isinstance(process, _REAL_POPEN_CLASS):
        return False

    return (
        process.stdout is not None
        and process.stderr is not None
        and callable(
            getattr(process.stdout, "fileno", None)
        )
        and callable(
            getattr(process.stderr, "fileno", None)
        )
    )


class SudoPermissionVerifier:
    """Inspect the built-in sudo method using fixed command arguments.

    The verifier accepts no arbitrary command, executable path, sudo
    option, or shell fragment from its caller.

    It does not grant privilege-transition authorization.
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
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 15
        ):
            raise ValueError(
                "Timeout must be finite, greater than zero, "
                "and at most 15 seconds."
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
        """Perform bounded, noninteractive sudo policy inspection.

        The caller must enforce the active assessment policy before
        invoking this method.

        No privilege transition is attempted.
        """

        if not isinstance(method, TransitionMethod):
            raise TypeError(
                "A TransitionMethod is required."
            )

        registered = self._registry.get(
            method.identifier
        )

        if registered is None or registered != method:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.DENIED,
                reason=(
                    "Method does not match a trusted registry definition."
                ),
            )

        if (
            method.identifier != "transition.sudo.root"
            or not method.enabled
        ):
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.DENIED,
                reason=(
                    "Only the enabled built-in sudo method is supported."
                ),
            )

        executable, reason = _select_executable(
            method
        )

        if executable is None:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.UNAVAILABLE,
                reason=reason,
            )

        # Repeat the trust check immediately before process launch.
        trusted, reason = _inspect_executable(
            executable
        )

        if not trusted:
            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.UNAVAILABLE,
                reason=reason,
                executable=executable,
            )

        process: subprocess.Popen[bytes] | None = None
        cleanup_required = False

        try:
            # -n: prohibit interactive authentication.
            # -l: list sudo policy without running a target command.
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

            if _has_real_pipes(process):
                capture = _capture_streaming(
                    process,
                    timeout_seconds=self.timeout_seconds,
                    maximum_bytes=self.max_output_bytes,
                )

            elif not isinstance(
                process,
                _REAL_POPEN_CLASS,
            ):
                # Compatibility with existing mocked-Popen tests.
                # Real subprocesses never use communicate() here.
                capture = _capture_legacy_mock(
                    process,
                    timeout_seconds=self.timeout_seconds,
                    maximum_bytes=self.max_output_bytes,
                )

            else:
                raise ValueError(
                    "Real subprocess did not provide required pipes."
                )

            if capture.timed_out:
                cleanup_required = True

                return SudoVerificationResult(
                    method_id=method.identifier,
                    state=SudoVerificationState.INCONCLUSIVE,
                    reason=(
                        "Sudo policy inspection exceeded its timeout."
                    ),
                    executable=executable,
                )

            if capture.output_exceeded:
                cleanup_required = True

                output, _ = _capture_bounded_output(
                    capture.stdout,
                    capture.stderr,
                    maximum_bytes=self.max_output_bytes,
                )

                return SudoVerificationResult(
                    method_id=method.identifier,
                    state=SudoVerificationState.INCONCLUSIVE,
                    reason=(
                        "Sudo policy output exceeded the configured limit."
                    ),
                    executable=executable,
                    return_code=process.returncode,
                    output=output,
                    output_truncated=True,
                )

            output, truncated = _capture_bounded_output(
                capture.stdout,
                capture.stderr,
                maximum_bytes=self.max_output_bytes,
            )

            if truncated:
                cleanup_required = True

                return SudoVerificationResult(
                    method_id=method.identifier,
                    state=SudoVerificationState.INCONCLUSIVE,
                    reason=(
                        "Sudo policy output exceeded the configured limit."
                    ),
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
                        "Exact-command permission and root access "
                        "remain unverified."
                    ),
                    executable=executable,
                    return_code=process.returncode,
                    output=output,
                )

            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.INCONCLUSIVE,
                reason=(
                    "Noninteractive sudo policy inspection did not "
                    "succeed. Authentication requirements or policy "
                    "denial could not be established reliably."
                ),
                executable=executable,
                return_code=process.returncode,
                output=output,
            )

        except (OSError, ValueError, TypeError):
            cleanup_required = True

            return SudoVerificationResult(
                method_id=method.identifier,
                state=SudoVerificationState.INCONCLUSIVE,
                reason=(
                    "Sudo policy inspection could not be completed safely."
                ),
                executable=executable,
            )

        finally:
            if process is not None:
                # On timeout, overflow, or capture error, terminate
                # the original group regardless of leader exit status.
                #
                # On other paths, also clean up a child that has not
                # completed. Keep all cleanup best-effort.
                try:
                    if cleanup_required or process.poll() is None:
                        _terminate_process_group(process)
                except (OSError, ValueError, TypeError):
                    pass

                for stream in (
                    process.stdout,
                    process.stderr,
                ):
                    if stream is not None:
                        try:
                            stream.close()
                        except (OSError, AttributeError, ValueError):
                            pass


def inspect_builtin_sudo(
    *,
    timeout_seconds: float = 5.0,
    max_output_bytes: int = 16384,
) -> SudoVerificationResult:
    """Inspect the trusted built-in sudo method.

    The caller remains responsible for enforcing assessment policy.
    """

    registry = build_default_transition_registry()

    method = registry.get(
        "transition.sudo.root"
    )

    if method is None:
        return SudoVerificationResult(
            method_id="transition.sudo.root",
            state=SudoVerificationState.UNAVAILABLE,
            reason=(
                "Built-in sudo transition method is unavailable."
            ),
        )

    verifier = SudoPermissionVerifier(
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
    )

    return verifier.inspect(method)
