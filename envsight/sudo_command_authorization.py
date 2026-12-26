
"""EnvSight — exact-command sudo permission verification.

Check whether sudo permits a specific, pre-reviewed command.

Security boundaries:

- Operator authorization must already cover the built-in sudo method.
- Only the trusted registered sudo transition method is accepted.
- Sudo executable trust is checked immediately before inspection.
- The target executable must pass trusted filesystem checks.
- The target command is an immutable executable-and-arguments tuple.
- The sudo policy query uses "-n -l --" and never runs the target.
- No shell, interactive authentication, or password input is used.
- Real subprocess output is bounded during streaming capture.
- Timeouts, overflow, and ambiguous results fail closed.
- A successful exact-command check is not proof of root access.
- The result is not a transferable privilege-execution token.

The caller must supply the final command that would actually execute.
For dynamically constructed child-launcher commands, this includes
the final session-socket path.

This module does not execute privileged commands or launch sessions.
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


class SudoCommandPermissionState(str, Enum):
    """Outcome of a noninteractive exact-command sudo query."""

    PERMITTED = "permitted"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class ExactSudoCommand:
    """An immutable final command intended for sudo execution.

    The executable and arguments must match the eventual execution
    exactly. This value is not an authorization grant.

    Construct this object only from a pre-reviewed command definition.
    Never populate it from discovery output or arbitrary CLI input.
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
        """Return the exact command vector without sudo arguments."""

        return (self.executable, *self.arguments)


@dataclass(frozen=True, slots=True)
class SudoCommandPermissionResult:
    """Result of checking a single exact command against sudo policy.

    A PERMITTED result means only that the sudo policy query succeeded
    for the supplied command at the time of inspection.

    It does not prove that a subsequent sudo invocation will succeed,
    that its environment will be identical, or that its child is root.
    """

    method_id: str
    command: ExactSudoCommand
    state: SudoCommandPermissionState
    reason: str
    sudo_executable: str | None = None
    return_code: int | None = None

    @property
    def permitted(self) -> bool:
        """Whether the exact-command policy query succeeded."""

        return self.state == SudoCommandPermissionState.PERMITTED

    @property
    def root_transition_verified(self) -> bool:
        """A sudo permission query never verifies root identity."""

        return False


def _trusted_target_executable(path: str) -> bool:
    """Validate every component of the target executable path.

    Every directory and the executable itself must be root-owned,
    non-writable by group or others, and free of symbolic links.

    The final component must be an executable regular file.

    This is a conservative preflight, not an atomic defense against
    privileged filesystem replacement between checking and execution.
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
        for index, component in enumerate(components):
            current = os.path.join(current, component)
            metadata = os.lstat(current)

            if (
                metadata.st_uid != 0
                or metadata.st_mode & (
                    stat.S_IWGRP | stat.S_IWOTH
                )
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
    """Check sudo policy for a single final, pre-reviewed command.

    Operator scope and operating-system permission are evaluated
    independently. Both must succeed before PERMITTED is returned.

    The result does not authorize execution on its own.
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
        """Check the exact command without executing it.

        The method must match the trusted registry and be explicitly
        authorized for Extended assess-privesc.

        The target executable must satisfy trusted filesystem checks.

        Sudo receives the fixed query arguments:

            sudo -n -l -- TARGET_EXECUTABLE [TARGET_ARGUMENTS...]

        No privileged target command is executed by this inspection.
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
            """Build a result bound to this method and exact command."""

            return SudoCommandPermissionResult(
                method_id=method.identifier,
                command=command,
                state=state,
                reason=reason,
                sudo_executable=sudo_executable,
                return_code=return_code,
            )

        registered = self._registry.get(method.identifier)

        if (
            registered is None
            or registered != method
            or not method.enabled
            or method.identifier != "transition.sudo.root"
        ):
            return result(
                SudoCommandPermissionState.BLOCKED,
                "Method is not the enabled trusted sudo definition.",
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

        trusted, reason = _inspect_executable(
            sudo_executable
        )

        if not trusted:
            return result(
                SudoCommandPermissionState.UNAVAILABLE,
                reason,
                sudo_executable=sudo_executable,
            )

        process: subprocess.Popen[bytes] | None = None
        cleanup_required = False

        try:
            # -n: noninteractive.
            # -l: list/check sudo policy for this command.
            # --: end sudo option parsing.
            #
            # The target executable and arguments are passed directly
            # as separate argv elements. No shell is involved.
            process = subprocess.Popen(
                (
                    sudo_executable,
                    "-n",
                    "-l",
                    "--",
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

            # This module intentionally has no mock communicate()
            # fallback. A real subprocess must provide real pipes.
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

            # Even if the sudo policy query succeeds, the result is
            # only an OS-policy observation. No elevated identity
            # has been established.
            if process.returncode == 0:
                return result(
                    SudoCommandPermissionState.PERMITTED,
                    (
                        "Sudo accepted the exact-command policy query. "
                        "Execution and elevated identity remain unverified."
                    ),
                    sudo_executable=sudo_executable,
                    return_code=0,
                )

            return result(
                SudoCommandPermissionState.INCONCLUSIVE,
                (
                    "Sudo did not approve the exact-command query. "
                    "The reason cannot be established reliably."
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
