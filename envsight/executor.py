"""EnvSight — bounded, policy-gated Linux inspection execution.

Registered inspection actions are executed without a shell. Their output is
untrusted, resource-bounded, and never interpreted as executable instructions.
Process groups are best-effort cleanup, not a security sandbox.
Executable pathname validation is conservative but not race-free.
"""
from __future__ import annotations

import errno
import os
import re
import selectors
import stat
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone

from .models import (
    ActionStatus, ExecutionRecord, FailureCategory, InspectionAction,
    PrivilegeContext, stable_identifier,
)
from .policy import PolicyEngine

_BASE_ENVIRONMENT = {
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "LANG": "C", "LC_ALL": "C",
}
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)(\s*[:=]\s*)([^\s,;]+)"),
    re.compile(r"(?i)\b(authorization\s*:\s*bearer\s+)([^\s]+)"),
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_output(data: bytes) -> str:
    """Decode, neutralize terminal controls, and redact common credentials."""
    decoded = data.decode("utf-8", errors="replace")
    cleaned = []
    for character in decoded:
        point = ord(character)
        if character in ("\n", "\r", "\t"):
            cleaned.append(character)
        elif point < 32 or point == 127:
            cleaned.append(f"\\x{point:02x}")
        else:
            cleaned.append(character)
    text = "".join(cleaned)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub(
            lambda match: match.group(1)
            + (match.group(2) if match.lastindex == 3 else "")
            + "[REDACTED]", text,
        )
    return text


def _classify_failure(return_code: int | None, stderr: str) -> FailureCategory:
    message = stderr.lower()
    if "permission denied" in message or "operation not permitted" in message:
        return FailureCategory.PERMISSION_DENIED
    if "read-only file system" in message or "read-only filesystem" in message:
        return FailureCategory.FILESYSTEM_RESTRICTED
    if any(word in message for word in ("apparmor", "selinux", "seccomp")):
        return FailureCategory.SECURITY_CONTROL
    if any(word in message for word in ("not authorized", "policy denied", "policy restriction")):
        return FailureCategory.POLICY_RESTRICTED
    if return_code is not None and return_code < 0:
        return FailureCategory.TERMINATED
    return FailureCategory.UNKNOWN


def _terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    """Best-effort kill of the launched session's original process group.

    Do NOT skip killpg merely because the group leader exited: descendants
    can remain alive with inherited stdout/stderr pipes. The process is
    launched with start_new_session=True, so its PID initially equals its
    process-group ID. This is not containment of descendants that call setsid.
    """
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            process.kill()
        except OSError:
            pass


def _matches_current_process(context: PrivilegeContext) -> bool:
    """Require kernel-derived identity that still matches this process.

    This is a pre-launch check, not an atomic guarantee about a subsequent
    exec or an independently verified child process.
    """
    if not context.verified or context.verification_method != "kernel_process_identity":
        return False
    try:
        return (
            context.uid == os.getuid()
            and context.euid == os.geteuid()
            and context.gid == os.getgid()
            and context.egid == os.getegid()
            and tuple(sorted(context.groups)) == tuple(sorted(set(os.getgroups())))
        )
    except (OSError, TypeError, ValueError):
        return False


def _trusted_executable_path(path: str) -> bool:
    """Conservatively validate a registered system executable's path.

    Every component must be root-owned and non-writable by group/others;
    symlinks are rejected. This is a pathname preflight, NOT atomic binding
    between validation and exec. A hostile actor with root write access or
    a concurrent privileged filesystem change can still replace the path.
    """
    if not isinstance(path, str) or not path.startswith("/"):
        return False
    components = path.split("/")[1:]
    if not components or any(not component or component in (".", "..") for component in components):
        return False
    current = "/"
    try:
        for index, component in enumerate(components):
            current = os.path.join(current, component)
            metadata = os.lstat(current)
            if metadata.st_uid != 0 or metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                return False
            if index < len(components) - 1:
                if not stat.S_ISDIR(metadata.st_mode):
                    return False
            elif not (stat.S_ISREG(metadata.st_mode) and metadata.st_mode & 0o111):
                return False
        return True
    except (OSError, ValueError, TypeError):
        return False


class SecureExecutor:
    """Execute trusted, policy-approved inspection actions with run budgets."""

    def __init__(self, policy_engine: PolicyEngine) -> None:
        self._policy_engine = policy_engine
        self._attempted_actions = 0
        self._budget_lock = threading.Lock()

    @property
    def attempted_actions(self) -> int:
        with self._budget_lock:
            return self._attempted_actions

    def execute(
        self,
        action: InspectionAction,
        *,
        privilege_context: PrivilegeContext | None = None,
        verified_prerequisite_ids: frozenset[str] = frozenset(),
    ) -> ExecutionRecord:
        started_at = _timestamp()
        execution_id = stable_identifier(
            "execution", action.identifier, started_at, time.monotonic_ns()
        )
        context_id = privilege_context.identifier if privilege_context is not None else None
        decision = self._policy_engine.evaluate(
            action,
            privilege_context=privilege_context,
            verified_prerequisite_ids=verified_prerequisite_ids,
        )
        if not decision.allowed:
            return ExecutionRecord(
                identifier=execution_id, action_id=action.identifier,
                status=ActionStatus.BLOCKED, privilege_context_id=context_id,
                started_at=started_at, finished_at=_timestamp(),
                failure_category=FailureCategory.POLICY_RESTRICTED,
                reason=decision.reason,
            )
        if privilege_context is not None and not _matches_current_process(privilege_context):
            return ExecutionRecord(
                identifier=execution_id, action_id=action.identifier,
                status=ActionStatus.BLOCKED, privilege_context_id=context_id,
                started_at=started_at, finished_at=_timestamp(),
                failure_category=FailureCategory.POLICY_RESTRICTED,
                reason=(
                    "The supplied privilege context is not a verified match "
                    "for the current executing process."
                ),
            )
        with self._budget_lock:
            maximum = self._policy_engine.policy.limits.max_actions_per_run
            if self._attempted_actions >= maximum:
                return ExecutionRecord(
                    identifier=execution_id, action_id=action.identifier,
                    status=ActionStatus.BLOCKED, privilege_context_id=context_id,
                    started_at=started_at, finished_at=_timestamp(),
                    failure_category=FailureCategory.RESOURCE_LIMIT,
                    reason="The per-run action budget is exhausted.",
                )
            self._attempted_actions += 1
        if privilege_context is not None and not _matches_current_process(privilege_context):
            return ExecutionRecord(
                identifier=execution_id, action_id=action.identifier,
                status=ActionStatus.BLOCKED, privilege_context_id=context_id,
                started_at=started_at, finished_at=_timestamp(),
                failure_category=FailureCategory.POLICY_RESTRICTED,
                reason="The executing process identity changed before launch.",
            )
        if not _trusted_executable_path(action.executable):
            return ExecutionRecord(
                identifier=execution_id, action_id=action.identifier,
                status=ActionStatus.BLOCKED, privilege_context_id=context_id,
                started_at=started_at, finished_at=_timestamp(),
                failure_category=FailureCategory.POLICY_RESTRICTED,
                reason=(
                    "The registered executable path is missing, redirected, "
                    "or does not meet trusted system-file requirements."
                ),
            )
        try:
            process = subprocess.Popen(
                [action.executable, *action.arguments],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                close_fds=True,
                start_new_session=True,
                env=dict(_BASE_ENVIRONMENT),
                cwd="/",
            )
        except FileNotFoundError:
            return self._launch_failure(
                execution_id, action, context_id, started_at,
                FailureCategory.EXECUTABLE_MISSING,
                "The registered executable was not found.",
            )
        except PermissionError:
            return self._launch_failure(
                execution_id, action, context_id, started_at,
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
                execution_id, action, context_id, started_at, category,
                "The operating system could not launch the action.",
            )
        return self._capture_process(
            process=process, action=action, execution_id=execution_id,
            context_id=context_id, started_at=started_at,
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
        return ExecutionRecord(
            identifier=execution_id, action_id=action.identifier,
            status=ActionStatus.FAILED, privilege_context_id=context_id,
            started_at=started_at, finished_at=_timestamp(),
            failure_category=category, reason=reason,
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
            os.set_blocking(process.stdout.fileno(), False)
            os.set_blocking(process.stderr.fileno(), False)
            selector.register(process.stdout, selectors.EVENT_READ, data="stdout")
            selector.register(process.stderr, selectors.EVENT_READ, data="stderr")
            while selector.get_map():
                remaining_time = deadline - time.monotonic()
                if remaining_time <= 0:
                    timed_out = True
                    break
                events = selector.select(timeout=min(remaining_time, 0.1))
                for key, _ in events:
                    stream = key.fileobj
                    try:
                        chunk = os.read(stream.fileno(), 8192)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(stream)
                        continue
                    remaining_output = action.max_output_bytes - total_bytes
                    if len(chunk) > remaining_output:
                        chunk = chunk[:remaining_output]
                        output_truncated = True
                    if chunk:
                        if key.data == "stdout":
                            stdout_parts.append(chunk)
                        else:
                            stderr_parts.append(chunk)
                        total_bytes += len(chunk)
                    if total_bytes >= action.max_output_bytes:
                        output_truncated = True
                        break
                if output_truncated:
                    break
        except (OSError, ValueError):
            capture_error = True
        finally:
            if timed_out or output_truncated or capture_error or process.poll() is None:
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
            status, category, reason = (
                ActionStatus.TIMEOUT, FailureCategory.TIMEOUT,
                "The action exceeded its execution timeout.",
            )
        elif output_truncated:
            status, category, reason = (
                ActionStatus.PARTIAL, FailureCategory.RESOURCE_LIMIT,
                "The action reached its output capture limit.",
            )
        elif capture_error:
            status, category, reason = (
                ActionStatus.FAILED, FailureCategory.UNKNOWN,
                "An error occurred while capturing output.",
            )
        elif return_code == 0:
            status, category, reason = (
                ActionStatus.SUCCESS, FailureCategory.NONE,
                "The action completed successfully.",
            )
        else:
            status, category, reason = (
                ActionStatus.FAILED, _classify_failure(return_code, stderr),
                "The action exited without successful completion.",
            )
        return ExecutionRecord(
            identifier=execution_id, action_id=action.identifier,
            status=status, privilege_context_id=context_id,
            started_at=started_at, finished_at=_timestamp(),
            exit_code=return_code, stdout=stdout, stderr=stderr,
            failure_category=category, reason=reason,
            output_truncated=output_truncated,
        )
