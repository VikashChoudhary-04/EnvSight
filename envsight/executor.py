
"""
EnvSight — Secure Subprocess Execution Engine.

This module executes registered inspection actions under the
authorization rules defined in envsight.policy.

Responsibilities:

- Recheck policy immediately before executing an action.
- Never execute arbitrary commands supplied by collected evidence.
- Launch executables without a shell.
- Avoid inheriting an uncontrolled command search path.
- Enforce per-action time and output limits.
- Limit the number of attempted actions per engine instance.
- Capture stdout and stderr without unbounded memory growth.
- Terminate timed-out process groups.
- Classify common execution failures.
- Preserve structured execution records.
- Continue safely when individual actions fail.

Security considerations:

- The action registry and policy must originate from trusted code.
- An action's approved flag alone is not authorization.
- Execution results do not automatically become verified facts.
- Output is untrusted and must be parsed by dedicated collectors.
- Sensitive data must be excluded or redacted before persistence.
- Generic redaction cannot guarantee removal of every secret.
- Privilege transitions require additional handling and identity
  verification by the privilege-management subsystem.
- No command output is interpreted as a shell command.
- This module does not implement arbitrary exploit execution.

The engine is designed primarily for bounded, read-only Linux
inspection. Approved privilege transitions must additionally
satisfy the restrictions imposed by the policy subsystem.
"""

from __future__ import annotations

import errno
import os
import re
import selectors
import signal
import subprocess
import threading
import time

from datetime import datetime, timezone

from .models import (
    ActionStatus,
    ExecutionRecord,
    FailureCategory,
    InspectionAction,
    PrivilegeContext,
    stable_identifier,
)
from .policy import PolicyEngine


# Use a minimal, predictable environment for subprocesses.
#
# Locale settings reduce variability in command output.
# PATH is not used to resolve the executable because registered
# operations must already specify an absolute executable path.
_BASE_ENVIRONMENT = {
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
    "LANG": "C",
    "LC_ALL": "C",
}


# These patterns provide defense-in-depth redaction for common
# credential assignments and authorization headers.
#
# They are deliberately conservative and cannot identify every
# possible secret. Collectors must avoid requesting sensitive
# content in the first place.
_SECRET_PATTERNS = (
    re.compile(
        r"(?i)\b(password|passwd|secret|api[_-]?key|"
        r"access[_-]?token|auth[_-]?token)"
        r"(\s*[:=]\s*)([^\s,;]+)"
    ),
    re.compile(
        r"(?i)\b(authorization\s*:\s*bearer\s+)"
        r"([^\s]+)"
    ),
)


def _timestamp() -> str:
    """Return an ISO 8601 timestamp with a UTC offset."""
    return datetime.now(timezone.utc).isoformat()


def _sanitize_output(data: bytes) -> str:
    """
    Decode and conservatively sanitize captured command output.

    Invalid UTF-8 sequences are replaced instead of causing a
    failure or being silently discarded.

    Control characters other than ordinary line and tab separators
    are escaped to reduce terminal-control and report-injection
    risks.

    The reporting subsystem must perform its own context-aware
    escaping and redaction before generating final artifacts.
    """
    text = data.decode("utf-8", errors="replace")

    # Escape control characters that could manipulate terminal
    # displays or become unsafe when reused in another context.
    cleaned: list[str] = []

    for character in text:
        codepoint = ord(character)

        if character in ("\n", "\r", "\t"):
            cleaned.append(character)
        elif codepoint < 32 or codepoint == 127:
            cleaned.append(f"\\x{codepoint:02x}")
        else:
            cleaned.append(character)

    text = "".join(cleaned)

    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(
            lambda match: (
                match.group(1)
                + (match.group(2) if match.lastindex == 3 else "")
                + "[REDACTED]"
            ),
            text,
        )

    return text


def _classify_failure(
    return_code: int | None,
    stderr: str,
) -> FailureCategory:
    """
    Classify a failed action using available execution evidence.

    Error messages vary across Linux distributions, locales,
    and utilities. These classifications are best-effort and
    must not be treated as proof of the underlying root cause.
    """
    message = stderr.lower()

    if (
        "permission denied" in message
        or "operation not permitted" in message
    ):
        return FailureCategory.PERMISSION_DENIED

    if (
        "read-only file system" in message
        or "read-only filesystem" in message
    ):
        return FailureCategory.FILESYSTEM_RESTRICTED

    if (
        "apparmor" in message
        or "selinux" in message
        or "seccomp" in message
    ):
        return FailureCategory.SECURITY_CONTROL

    if (
        "not authorized" in message
        or "policy denied" in message
        or "policy restriction" in message
    ):
        return FailureCategory.POLICY_RESTRICTED

    if return_code is not None and return_code < 0:
        return FailureCategory.TERMINATED

    return FailureCategory.UNKNOWN


def _terminate_process_group(
    process: subprocess.Popen[bytes],
) -> None:
    """
    Terminate a subprocess and its process group.

    Every launched action starts in a new session. This permits
    termination of child processes that remain in the same group.

    A descendant that deliberately creates a separate session
    may escape this boundary. Therefore, registered actions must
    be reviewed, and this mechanism must not be treated as a
    complete sandbox or containment solution.
    """
    if process.poll() is not None:
        return

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Attempt direct termination if group termination fails.
        try:
            process.kill()
        except (OSError, ProcessLookupError):
            pass
    except OSError:
        try:
            process.kill()
        except (OSError, ProcessLookupError):
            pass


class SecureExecutor:
    """
    Execute approved inspection actions with bounded resources.

    A single executor instance tracks its own action budget.
    The application should reuse one instance for a complete run
    rather than constructing a new executor for every action.

    This class is safe for concurrent budget accounting, but
    authorization and resource constraints still require trusted
    coordination at the application level.
    """

    def __init__(
        self,
        policy_engine: PolicyEngine,
    ) -> None:
        """
        Initialize the executor.

        Parameters:
            policy_engine: The active, trusted policy engine.
        """
        self._policy_engine = policy_engine
        self._attempted_actions = 0
        self._budget_lock = threading.Lock()

    @property
    def attempted_actions(self) -> int:
        """Return the number of actions charged to the run budget."""
        with self._budget_lock:
            return self._attempted_actions

    def execute(
        self,
        action: InspectionAction,
        *,
        privilege_context: PrivilegeContext | None = None,
        verified_prerequisite_ids: frozenset[str] = frozenset(),
    ) -> ExecutionRecord:
        """
        Execute one action after checking authorization.

        Parameters:
            action: Registered action request.
            privilege_context: Independently verified or observed
                identity associated with the execution context.
            verified_prerequisite_ids: Verified prerequisite facts.

        Returns:
            A structured record describing the execution outcome.

        Policy-denied actions return BLOCKED records rather than
        launching processes.

        Failed actions return failure records so other independent
        collectors can continue.
        """
        started_at = _timestamp()

        # Each execution receives a distinct record identifier,
        # even when the same logical action is attempted again.
        execution_id = stable_identifier(
            "execution",
            action.identifier,
            started_at,
            time.monotonic_ns(),
        )

        context_id = (
            privilege_context.identifier
            if privilege_context is not None
            else None
        )

        # Authorization is checked immediately before the launch.
        # Neither the action's approved flag nor the existence of
        # a registered executable is sufficient by itself.
        decision = self._policy_engine.evaluate(
            action,
            privilege_context=privilege_context,
            verified_prerequisite_ids=verified_prerequisite_ids,
        )

        if not decision.allowed:
            return ExecutionRecord(
                identifier=execution_id,
                action_id=action.identifier,
                status=ActionStatus.BLOCKED,
                privilege_context_id=context_id,
                started_at=started_at,
                finished_at=_timestamp(),
                failure_category=FailureCategory.POLICY_RESTRICTED,
                reason=decision.reason,
            )

        # Reserve budget atomically before launching anything.
        with self._budget_lock:
            maximum = (
                self._policy_engine.policy.limits.max_actions_per_run
            )

            if self._attempted_actions >= maximum:
                return ExecutionRecord(
                    identifier=execution_id,
                    action_id=action.identifier,
                    status=ActionStatus.BLOCKED,
                    privilege_context_id=context_id,
                    started_at=started_at,
                    finished_at=_timestamp(),
                    failure_category=FailureCategory.RESOURCE_LIMIT,
                    reason="The per-run action budget is exhausted.",
                )

            self._attempted_actions += 1

        # Never inherit arbitrary caller-controlled environment
        # variables such as PYTHONPATH, LD_PRELOAD, or shell hooks.
        #
        # HOME is not required by the currently registered
        # read-only inspection commands.
        environment = dict(_BASE_ENVIRONMENT)

        try:
            process = subprocess.Popen(
                [action.executable, *action.arguments],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                close_fds=True,
                start_new_session=True,
                env=environment,
                cwd="/",
            )
        except FileNotFoundError:
            return self._launch_failure(
                execution_id,
                action,
                context_id,
                started_at,
                FailureCategory.EXECUTABLE_MISSING,
                "The registered executable was not found.",
            )
        except PermissionError:
            return self._launch_failure(
                execution_id,
                action,
                context_id,
                started_at,
                FailureCategory.PERMISSION_DENIED,
                "Execution permission was denied.",
            )
        except OSError as error:
            category = (
                FailureCategory.RESOURCE_LIMIT
                if error.errno in (errno.EAGAIN, errno.ENOMEM)
                else FailureCategory.UNKNOWN
            )

            return self._launch_failure(
                execution_id,
                action,
                context_id,
                started_at,
                category,
                "The operating system could not launch the action.",
            )

        return self._capture_process(
            process=process,
            action=action,
            execution_id=execution_id,
            context_id=context_id,
            started_at=started_at,
        )

    @staticmethod
    def _launch_failure(
        execution_id: str,
        action: InspectionAction,
        context_id: str | None,
        started_at: str,
        category: FailureCategory,
        reason: str,
    ) -> ExecutionRecord:
        """Create a failure record for an action that did not launch."""
        return ExecutionRecord(
            identifier=execution_id,
            action_id=action.identifier,
            status=ActionStatus.FAILED,
            privilege_context_id=context_id,
            started_at=started_at,
            finished_at=_timestamp(),
            failure_category=category,
            reason=reason,
        )

    def _capture_process(
        self,
        *,
        process: subprocess.Popen[bytes],
        action: InspectionAction,
        execution_id: str,
        context_id: str | None,
        started_at: str,
    ) -> ExecutionRecord:
        """
        Capture process output using bounded, nonblocking reads.

        Both output streams are drained concurrently to avoid
        pipe deadlocks.

        The total stored output cannot exceed the action budget.
        When the budget is exhausted, the process is terminated
        instead of continuing to consume unbounded resources.
        """
        selector = selectors.DefaultSelector()

        stdout_parts: list[bytes] = []
        stderr_parts: list[bytes] = []

        total_bytes = 0
        output_truncated = False
        timed_out = False
        capture_error = False

        deadline = time.monotonic() + action.timeout_seconds

        try:
            if process.stdout is None or process.stderr is None:
                raise OSError("Expected subprocess pipes are absent.")

            # Nonblocking pipes allow both streams to be inspected
            # without waiting indefinitely for either one.
            os.set_blocking(process.stdout.fileno(), False)
            os.set_blocking(process.stderr.fileno(), False)

            selector.register(
                process.stdout,
                selectors.EVENT_READ,
                data="stdout",
            )
            selector.register(
                process.stderr,
                selectors.EVENT_READ,
                data="stderr",
            )

            while selector.get_map():
                remaining_time = deadline - time.monotonic()

                if remaining_time <= 0:
                    timed_out = True
                    break

                events = selector.select(
                    timeout=min(remaining_time, 0.1)
                )

                for key, _ in events:
                    stream = key.fileobj

                    try:
                        chunk = os.read(stream.fileno(), 8192)
                    except BlockingIOError:
                        continue

                    if not chunk:
                        selector.unregister(stream)
                        continue

                    remaining_output = (
                        action.max_output_bytes - total_bytes
                    )

                    if len(chunk) > remaining_output:
                        chunk = chunk[:remaining_output]
                        output_truncated = True

                    if chunk:
                        if key.data == "stdout":
                            stdout_parts.append(chunk)
                        else:
                            stderr_parts.append(chunk)

                        total_bytes += len(chunk)

                    # Stop immediately when output reaches the
                    # configured limit. A full buffer is treated
                    # conservatively as potentially truncated.
                    if total_bytes >= action.max_output_bytes:
                        output_truncated = True
                        break

                if output_truncated:
                    break

                # The process may exit while a pipe remains open.
                # Continue draining until EOF or the deadline.
                # This also bounds waits caused by inherited pipes.

        except (OSError, ValueError):
            capture_error = True

        finally:
            # Kill before closing the pipes if capture stopped
            # early. This prevents a blocked child from continuing
            # to run after the action's resource budget expires.
            if (
                timed_out
                or output_truncated
                or capture_error
                or process.poll() is None
            ):
                _terminate_process_group(process)

            selector.close()

            if process.stdout is not None:
                process.stdout.close()

            if process.stderr is not None:
                process.stderr.close()

            try:
                process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                _terminate_process_group(process)

                try:
                    process.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass

        stdout = _sanitize_output(b"".join(stdout_parts))
        stderr = _sanitize_output(b"".join(stderr_parts))

        return_code = process.poll()

        if timed_out:
            status = ActionStatus.TIMEOUT
            failure_category = FailureCategory.TIMEOUT
            reason = "The action exceeded its execution timeout."

        elif output_truncated:
            status = ActionStatus.PARTIAL
            failure_category = FailureCategory.RESOURCE_LIMIT
            reason = "The action reached its output capture limit."

        elif capture_error:
            status = ActionStatus.FAILED
            failure_category = FailureCategory.UNKNOWN
            reason = "An error occurred while capturing output."

        elif return_code == 0:
            status = ActionStatus.SUCCESS
            failure_category = FailureCategory.NONE
            reason = "The action completed successfully."

        else:
            status = ActionStatus.FAILED
            failure_category = _classify_failure(
                return_code,
                stderr,
            )
            reason = "The action exited without successful completion."

        return ExecutionRecord(
            identifier=execution_id,
            action_id=action.identifier,
            status=status,
            privilege_context_id=context_id,
            started_at=started_at,
            finished_at=_timestamp(),
            exit_code=return_code,
            stdout=stdout,
            stderr=stderr,
            failure_category=failure_category,
            reason=reason,
            output_truncated=output_truncated,
        )
