"""EnvSight — exact-command and target-user sudo permission verification.

Check whether sudo policy permits a specific, pre-reviewed command
under the explicitly registered target identity.

Security boundaries:

- Operator authorization must cover the trusted built-in sudo method.
- The method must be an exact, enabled registry definition.
- The method must explicitly target UID zero.
- The sudo query explicitly selects the root target user.
- The target executable must satisfy trusted filesystem checks.
- The complete command is an immutable executable-and-arguments tuple.
- Dynamic arguments, including session socket paths, must be finalized
  before the policy query.
- No target command is executed by this module.
- No shell, password input, or interactive authentication is used.
- Subprocess output is bounded by the existing streaming capture.
- Timeouts, overflow, and ambiguous outcomes fail closed.
- Process groups are cleaned up when necessary.
- A successful sudo query does not prove root execution.
- A permission result is not a transferable execution token.

The intended future execution command must use the same target user,
target executable, and exact target arguments.

This module performs inspection only. It does not elevate privileges,
launch a child session, or establish effective UID.
"""

from __future__ import annotations

import math
import os
import stat
import subprocess

from dataclasses import dataclass
from enum import Enum

from .policy import InspectionPolicy
from .sudo_verification import (
    _capture_streaming,
    _terminate_process_group,
)
from .transition_authorization import (
    TransitionAuthorizationVerifier,
)
from .transition_methods import (
    TransitionMethod,
    build_default_transition_registry,
)
from .transition_prerequisites import (
    _inspect_executable,
    _select_executable,
)


TRUSTED_SUDO_METHOD_ID = "transition.sudo.root"
ROOT_TARGET_UID = 0
ROOT_TARGET_USER = "root"

# The target user is fixed by trusted application code.
# It is never selected from discovery evidence or arbitrary CLI input.
SUDO_QUERY_ARGUMENTS = (
    "-n",
    "-l",
    "-u",
    ROOT_TARGET_USER,
    "--",
)


class SudoCommandPermissionState(str, Enum):
    """Outcome of a noninteractive exact-command sudo policy query."""

    PERMITTED = "permitted"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class ExactSudoCommand:
    """An immutable, final command intended for sudo execution.

    The executable and arguments must match the eventual target command
    exactly, including any dynamically generated session endpoint.

    This object is not an authorization grant.

    Construct it only from a pre-reviewed command definition.
    Never populate it from arbitrary user input or discovery findings.
    """

    executable: str
    arguments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.executable, str)
            or not self.executable.startswith("/")
            or "\x00" in self.executable
            or os.path.normpath(self.executable) != self.executable
        ):
            raise ValueError(
                "An absolute, canonical executable path is required."
            )

        if (
            type(self.arguments) is not tuple
            or any(
                not isinstance(argument, str)
                or "\x00" in argument
                for argument in self.arguments
            )
        ):
            raise ValueError(
                "Arguments must be an immutable tuple of strings."
            )

    @property
    def argv(self) -> tuple[str, ...]:
        """Return the exact target executable and arguments."""

        return (self.executable, *self.arguments)


@dataclass(frozen=True, slots=True)
class SudoCommandPermissionResult:
    """An observation about one exact sudo command and target identity.

    PERMITTED means the policy query succeeded at inspection time.

    It does not prove that a later invocation will succeed, that the
    filesystem or policy will remain unchanged, or that any process
    acquired effective UID zero.
    """

    method_id: str
    command: ExactSudoCommand
    state: SudoCommandPermissionState
    reason: str
    sudo_executable: str | None = None
    return_code: int | None = None
    target_uid: int = ROOT_TARGET_UID
    target_user: str = ROOT_TARGET_USER

    @property
    def permitted(self) -> bool:
        """Whether sudo accepted the inspected command and target."""

        return self.state == SudoCommandPermissionState.PERMITTED

    @property
    def root_transition_verified(self) -> bool:
        """A sudo policy query never establishes effective root."""

        return False

    @property
    def target_identity_verified(self) -> bool:
        """A requested target identity is not an executed identity."""

        return False


def _trusted_target_executable(path: str) -> bool:
    """Inspect every component of the target executable path.

    The root directory, intermediate directories, and final executable
    must be root-owned and not writable by group or others.

    Symbolic links are rejected. The final component must be an
    executable regular file.

    This is a filesystem snapshot, not an atomic execution guarantee.
    The future launcher must repeat relevant checks immediately before
    execution.
    """

    if (
        not isinstance(path, str)
        or not path.startswith("/")
        or os.path.normpath(path) != path
        or "\x00" in path
    ):
        return False

    components = path.split("/")[1:]

    if (
        not components
        or any(
            not component or component in (".", "..")
            for component in components
        )
    ):
        return False

    current = "/"

    try:
        root_metadata = os.lstat(current)

        if (
            not stat.S_ISDIR(root_metadata.st_mode)
            or root_metadata.st_uid != 0
            or root_metadata.st_mode
            & (stat.S_IWGRP | stat.S_IWOTH)
        ):
            return False

        for index, component in enumerate(components):
            current = os.path.join(current, component)
            metadata = os.lstat(current)

            if (
                metadata.st_uid != 0
                or metadata.st_mode
                & (stat.S_IWGRP | stat.S_IWOTH)
            ):
                return False

            if index < len(components) - 1:
                if not stat.S_ISDIR(metadata.st_mode):
                    return False

            elif not (
                stat.S_ISREG(metadata.st_mode)
                and metadata.st_mode & 0o111
            ):
                return False

    except (OSError, TypeError, ValueError):
        return False

    return True


class SudoCommandPermissionVerifier:
    """Inspect sudo policy for one final command targeting root.

    Operator authorization and operating-system permission are separate
    checks. Both must succeed before PERMITTED is returned.

    The verifier never executes the target command.
    """

    def __init__(
        self,
        policy: InspectionPolicy,
        *,
        timeout_seconds: float = 5.0,
        max_output_bytes: int = 16384,
    ) -> None:
        if not isinstance(policy, InspectionPolicy):
            raise TypeError(
                "An InspectionPolicy is required."
            )

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 15
        ):
            raise ValueError(
                "Timeout must be finite, positive, and at most "
                "15 seconds."
            )

        if (
            type(max_output_bytes) is not int
            or not 0 < max_output_bytes <= 65536
        ):
            raise ValueError(
                "Output limit must be between 1 and 65536 bytes."
            )

        self.timeout_seconds = float(timeout_seconds)
        self.max_output_bytes = max_output_bytes

        self._authorization = TransitionAuthorizationVerifier(
            policy
        )

        self._registry = build_default_transition_registry()

    def inspect(
        self,
        method: TransitionMethod,
        command: ExactSudoCommand,
    ) -> SudoCommandPermissionResult:
        """Inspect the final command for the explicitly selected root user.

        The fixed sudo query is:

            sudo -n -l -u root -- EXECUTABLE [ARGUMENTS...]

        The method must be the trusted, enabled root transition and
        must be covered by the operator's declared authorization.

        No target command is executed during this check.
        """

        if not isinstance(method, TransitionMethod):
            raise TypeError(
                "A TransitionMethod is required."
            )

        if not isinstance(command, ExactSudoCommand):
            raise TypeError(
                "An ExactSudoCommand is required."
            )

        def result(
            state: SudoCommandPermissionState,
            reason: str,
            *,
            sudo_executable: str | None = None,
            return_code: int | None = None,
        ) -> SudoCommandPermissionResult:
            """Create a result bound to the inspected command and root."""

            return SudoCommandPermissionResult(
                method_id=method.identifier,
                command=command,
                state=state,
                reason=reason,
                sudo_executable=sudo_executable,
                return_code=return_code,
                target_uid=ROOT_TARGET_UID,
                target_user=ROOT_TARGET_USER,
            )

        registered = self._registry.get(method.identifier)

        if (
            registered is None
            or registered != method
            or not method.enabled
            or method.identifier != TRUSTED_SUDO_METHOD_ID
        ):
            return result(
                SudoCommandPermissionState.BLOCKED,
                "Method is not the enabled trusted sudo definition.",
            )

        # A method's requested identity must be checked independently
        # of the operator's authorization and the sudo policy result.
        #
        # Reject modified or future methods that do not explicitly
        # identify UID zero as the intended transition target.
        if (
            type(method.target_uid) is not int
            or method.target_uid != ROOT_TARGET_UID
        ):
            return result(
                SudoCommandPermissionState.BLOCKED,
                "The trusted sudo transition must target UID zero.",
            )

        scope = self._authorization.verify_scope(method)

        if not scope.permitted:
            return result(
                SudoCommandPermissionState.BLOCKED,
                "Operator authorization does not permit this method.",
            )

        if not _trusted_target_executable(command.executable):
            return result(
                SudoCommandPermissionState.BLOCKED,
                "Target executable does not meet trusted-file requirements.",
            )

        sudo_executable, reason = _select_executable(method)

        if sudo_executable is None:
            return result(
                SudoCommandPermissionState.UNAVAILABLE,
                reason,
            )

        trusted, reason = _inspect_executable(sudo_executable)

        if not trusted:
            return result(
                SudoCommandPermissionState.UNAVAILABLE,
                reason,
                sudo_executable=sudo_executable,
            )

        process: subprocess.Popen[bytes] | None = None
        cleanup_required = False

        try:
            # -n prevents interactive authentication.
            # -l requests a sudo policy check, not execution.
            # -u root explicitly selects the intended target user.
            # -- terminates sudo option parsing.
            #
            # Preserve the exact executable and argument boundaries.
            # Do not interpolate a shell command string.
            process = subprocess.Popen(
                (
                    sudo_executable,
                    *SUDO_QUERY_ARGUMENTS,
                    *command.argv,
                ),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
                close_fds=True,
                start_new_session=True,
                cwd="/",
                env={
                    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
                    "LANG": "C",
                    "LC_ALL": "C",
                },
            )

            if (
                process.stdout is None
                or process.stderr is None
            ):
                raise ValueError(
                    "Sudo inspection pipes are unavailable."
                )

            capture = _capture_streaming(
                process,
                timeout_seconds=self.timeout_seconds,
                maximum_bytes=self.max_output_bytes,
            )

            if capture.timed_out:
                cleanup_required = True

                return result(
                    SudoCommandPermissionState.INCONCLUSIVE,
                    "Exact-command sudo inspection timed out.",
                    sudo_executable=sudo_executable,
                )

            if capture.output_exceeded:
                cleanup_required = True

                return result(
                    SudoCommandPermissionState.INCONCLUSIVE,
                    "Exact-command sudo inspection exceeded its output limit.",
                    sudo_executable=sudo_executable,
                )

            # A policy-query success is not evidence that the eventual
            # command executed, or that its effective UID became zero.
            if process.returncode == 0:
                return result(
                    SudoCommandPermissionState.PERMITTED,
                    (
                        "Sudo accepted the exact-command policy query "
                        "for the root target. Execution and effective "
                        "identity remain unverified."
                    ),
                    sudo_executable=sudo_executable,
                    return_code=0,
                )

            return result(
                SudoCommandPermissionState.INCONCLUSIVE,
                (
                    "Sudo did not approve the exact-command root-target "
                    "query. The reason cannot be established reliably."
                ),
                sudo_executable=sudo_executable,
                return_code=process.returncode,
            )

        except (OSError, ValueError, TypeError):
            cleanup_required = True

            return result(
                SudoCommandPermissionState.INCONCLUSIVE,
                "Exact-command sudo inspection could not complete safely.",
                sudo_executable=sudo_executable,
            )

        finally:
            if process is not None:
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
                        except (
                            OSError,
                            ValueError,
                            AttributeError,
                        ):
                            pass
