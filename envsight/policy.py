
"""
EnvSight — Security Policy and Execution Authorization.

This module defines the security boundaries for EnvSight's
automatic Linux environment inspection.

It belongs to the secure execution and authorization subsystem.

Responsibilities:

- Define explicit limits for collection and command execution.
- Restrict inspection to registered, reviewed operations.
- Validate executable paths and command arguments.
- Separate ordinary read-only inspection from privileged actions.
- Require explicit authorization for privilege transitions.
- Enforce filesystem inspection boundaries.
- Reject unsupported or unsafe action configurations.
- Produce structured authorization decisions.
- Keep policy evaluation free of execution side effects.

Security principles:

1. Evidence is data, never executable instructions.
2. Automatic discovery cannot invent executable commands.
3. An approved action is not automatically authorized in every
   environment or privilege context.
4. A privilege transition requires explicit authorization and
   independently verified prerequisites.
5. Authorization must be checked again immediately before execution.
6. A blocked action must not prevent unrelated safe inspection.
7. Policy validation does not itself execute commands or elevate
   privileges.
8. Resource limits must be enforced by the execution subsystem,
   not merely declared in this module.

This module does not contain exploit payloads, vulnerability
exploitation procedures, or arbitrary shell execution facilities.
"""

from __future__ import annotations

import os
import re

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Mapping

from .models import (
    InspectionAction,
    OperationalProfile,
    PrivilegeContext,
)


class ActionClass(str, Enum):
    """
    Classify an operation by its security implications.

    READ_ONLY:
        Collect information without intentionally changing
        system state.

    PRIVILEGED_READ:
        Collect information using an already verified privileged
        execution context.

    PRIVILEGE_TRANSITION:
        Invoke a separately reviewed and explicitly authorized
        mechanism that may change the execution identity.
    """

    READ_ONLY = "read_only"
    PRIVILEGED_READ = "privileged_read"
    PRIVILEGE_TRANSITION = "privilege_transition"


class PolicyDecisionCode(str, Enum):
    """Provide machine-readable authorization outcomes."""

    ALLOWED = "allowed"
    INVALID_ACTION = "invalid_action"
    UNREGISTERED_ACTION = "unregistered_action"
    ACTION_NOT_APPROVED = "action_not_approved"
    EXECUTABLE_NOT_ALLOWED = "executable_not_allowed"
    ARGUMENTS_NOT_ALLOWED = "arguments_not_allowed"
    PROFILE_RESTRICTED = "profile_restricted"
    OPERATION_RESTRICTED = "operation_restricted"
    AUTHORIZATION_REQUIRED = "authorization_required"
    PREREQUISITES_UNVERIFIED = "prerequisites_unverified"
    PRIVILEGE_CONTEXT_UNVERIFIED = "privilege_context_unverified"
    PRIVILEGE_CONTEXT_MISMATCH = "privilege_context_mismatch"
    RESOURCE_LIMIT_EXCEEDED = "resource_limit_exceeded"


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    """
    Define maximum resource consumption for inspection.

    These values are upper bounds, not execution guarantees.

    The executor must enforce time and output limits. Collectors
    and discovery components must enforce their respective
    inspection, recursion, and filesystem limits.
    """

    max_action_seconds: float = 15.0
    max_action_output_bytes: int = 65536
    max_actions_per_run: int = 512
    max_files_per_run: int = 2048
    max_file_bytes: int = 1048576
    max_total_file_bytes: int = 16777216
    max_directory_depth: int = 8
    max_discovery_depth: int = 6
    max_discovery_iterations: int = 32
    max_reasoning_iterations: int = 64
    max_facts: int = 50000

    def __post_init__(self) -> None:
        """Reject invalid or unbounded resource configurations."""
        numeric_values = (
            self.max_action_seconds,
            self.max_action_output_bytes,
            self.max_actions_per_run,
            self.max_files_per_run,
            self.max_file_bytes,
            self.max_total_file_bytes,
            self.max_directory_depth,
            self.max_discovery_depth,
            self.max_discovery_iterations,
            self.max_reasoning_iterations,
            self.max_facts,
        )

        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and 0 < value < float("inf")
            for value in numeric_values
        ):
            raise ValueError(
                "Resource limits must be positive, finite numbers."
            )


# Arguments must be passed as separate subprocess arguments.
#
# This pattern deliberately excludes control characters, shell
# metacharacters, and whitespace. It is an additional safeguard,
# not a replacement for an action-specific argument validator.
_SAFE_ARGUMENT = re.compile(r"^[A-Za-z0-9_./:@%+=,-]+$")

# Absolute executable paths are required so an attacker cannot
# substitute a different program through the caller's PATH.
_SAFE_EXECUTABLE = re.compile(r"^/[A-Za-z0-9_./+-]+$")


@dataclass(frozen=True, slots=True)
class RegisteredAction:
    """
    Describe one reviewed operation that EnvSight may request.

    The registration is the authoritative definition of the
    executable, permitted arguments, and action class.

    A collector may request a registered operation but cannot
    replace its executable or widen its argument restrictions.
    """

    name: str
    executable: str
    action_class: ActionClass
    allowed_argument_sets: tuple[tuple[str, ...], ...] = ((),)
    allowed_profiles: tuple[OperationalProfile, ...] = (
        OperationalProfile.STANDALONE,
        OperationalProfile.EXTENDED,
    )
    description: str = ""

    def __post_init__(self) -> None:
        """Reject malformed action registrations."""
        if not self.name or not self.name.strip():
            raise ValueError("Registered action name is required.")

        if (
            not _SAFE_EXECUTABLE.fullmatch(self.executable)
            or ".." in Path(self.executable).parts
        ):
            raise ValueError(
                "Registered executables require safe absolute paths."
            )

        if not self.allowed_argument_sets:
            raise ValueError(
                "At least one permitted argument set is required."
            )

        for arguments in self.allowed_argument_sets:
            if not isinstance(arguments, tuple):
                raise TypeError(
                    "Allowed argument sets must be tuples."
                )

            for argument in arguments:
                if (
                    not isinstance(argument, str)
                    or not _SAFE_ARGUMENT.fullmatch(argument)
                ):
                    raise ValueError(
                        "Registered action contains an unsafe argument."
                    )

        if not self.allowed_profiles:
            raise ValueError(
                "At least one permitted profile is required."
            )


@dataclass(frozen=True, slots=True)
class Authorization:
    """
    Represent explicit authorization for sensitive operations.

    This object must be constructed from a trusted authorization
    source by the CLI or the approved policy configuration layer.

    A command-line profile selection alone is not authorization
    to attempt a privilege transition.

    authorized_transition_names contains exact registered action
    names. Wildcards and arbitrary executable paths are not
    supported.

    The authorization object is not a cryptographic credential.
    A future authorization provider may add authenticated policy
    documents or other independently verifiable mechanisms.
    """

    privilege_transitions_allowed: bool = False
    authorized_transition_names: frozenset[str] = frozenset()
    authorization_source: str = ""
    authorization_reference: str = ""

    def permits_transition(self, name: str) -> bool:
        """Check whether a named transition was explicitly allowed."""
        return (
            self.privilege_transitions_allowed
            and bool(self.authorization_source.strip())
            and bool(self.authorization_reference.strip())
            and name in self.authorized_transition_names
        )


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Return a structured decision without executing the action."""

    allowed: bool
    code: PolicyDecisionCode
    reason: str


@dataclass(frozen=True, slots=True)
class InspectionPolicy:
    """
    Hold the active inspection policy for one EnvSight run.

    Policy defaults are intentionally conservative.

    Extended assessment can identify privilege-related findings
    without automatically receiving authorization to execute
    privilege transitions.
    """

    profile: OperationalProfile = OperationalProfile.STANDALONE
    operation: str = "standalone"
    limits: ResourceLimits = field(
        default_factory=ResourceLimits
    )
    authorization: Authorization = field(
        default_factory=Authorization
    )
    allowed_read_roots: tuple[str, ...] = (
        "/etc",
        "/proc",
        "/sys",
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/opt",
        "/var",
        "/run",
        "/home",
        "/root",
    )

    def __post_init__(self) -> None:
        """Validate profile, operation, and filesystem boundaries."""
        if self.profile == OperationalProfile.STANDALONE:
            if self.operation != "standalone":
                raise ValueError(
                    "Standalone profile requires standalone operation."
                )
        elif self.profile == OperationalProfile.EXTENDED:
            if self.operation not in (
                "assess-privesc",
                "collect",
            ):
                raise ValueError(
                    "Extended profile requires an explicit operation."
                )
        else:
            raise ValueError("Unsupported operational profile.")

        for root in self.allowed_read_roots:
            if (
                not isinstance(root, str)
                or not root.startswith("/")
                or not os.path.isabs(root)
                or ".." in Path(root).parts
            ):
                raise ValueError(
                    "Read roots must be absolute paths without traversal."
                )


# These registrations are deliberately small and explicit.
#
# The registry can be expanded as collectors are implemented.
# Each addition must be reviewed for output sensitivity, side
# effects, argument safety, and platform compatibility.
#
# The absence of a registration means the action is denied.
DEFAULT_ACTIONS: tuple[RegisteredAction, ...] = (
    RegisteredAction(
        name="identity",
        executable="/usr/bin/id",
        action_class=ActionClass.READ_ONLY,
        allowed_argument_sets=((), ("-a",)),
        description="Inspect the current process identity.",
    ),
    RegisteredAction(
        name="kernel",
        executable="/usr/bin/uname",
        action_class=ActionClass.READ_ONLY,
        allowed_argument_sets=(("-a",), ("-r",), ("-m",)),
        description="Inspect kernel and architecture metadata.",
    ),
    RegisteredAction(
        name="mounts",
        executable="/usr/bin/findmnt",
        action_class=ActionClass.READ_ONLY,
        allowed_argument_sets=(
            ("--list",),
            ("--json",),
        ),
        description="Inspect mounted filesystem metadata.",
    ),
    RegisteredAction(
        name="services",
        executable="/usr/bin/systemctl",
        action_class=ActionClass.READ_ONLY,
        allowed_argument_sets=(
            (
                "list-units",
                "--type=service",
                "--all",
                "--no-pager",
            ),
        ),
        description="Inspect systemd service metadata.",
    ),
)


class PolicyEngine:
    """
    Validate requested actions against the active policy.

    The engine does not run subprocesses.

    Callers must pass only trusted registration definitions.
    Untrusted evidence must never be allowed to modify the
    registry or the authorization object.
    """

    def __init__(
        self,
        policy: InspectionPolicy,
        actions: tuple[RegisteredAction, ...] = DEFAULT_ACTIONS,
    ) -> None:
        """Initialize a policy engine with unique action names."""
        self.policy = policy
        self._actions: dict[str, RegisteredAction] = {}

        for action in actions:
            if action.name in self._actions:
                raise ValueError(
                    f"Duplicate registered action: {action.name}"
                )
            self._actions[action.name] = action

    def registered_actions(self) -> tuple[str, ...]:
        """Return registered action names in deterministic order."""
        return tuple(sorted(self._actions))

    def evaluate(
        self,
        action: InspectionAction,
        *,
        privilege_context: PrivilegeContext | None = None,
        verified_prerequisite_ids: frozenset[str] = frozenset(),
    ) -> PolicyDecision:
        """
        Decide whether an inspection action may be executed.

        Parameters:
            action: The proposed action.
            privilege_context: Independently inspected identity.
            verified_prerequisite_ids: Prerequisites verified by
                the evidence and assessment subsystems.

        Returns:
            An allow or deny decision with an explicit reason.

        This function is side-effect-free.

        The executor must evaluate the action again immediately
        before execution and enforce the declared resource limits.
        """
        if not action.approved:
            return self._deny(
                PolicyDecisionCode.ACTION_NOT_APPROVED,
                "The requested action is not approved.",
            )

        registered = self._actions.get(action.name)

        if registered is None:
            return self._deny(
                PolicyDecisionCode.UNREGISTERED_ACTION,
                "The requested action is not registered.",
            )

        if (
            not action.identifier
            or not action.name
            or not isinstance(action.arguments, tuple)
            or not all(
                isinstance(argument, str)
                for argument in action.arguments
            )
        ):
            return self._deny(
                PolicyDecisionCode.INVALID_ACTION,
                "The requested action is malformed.",
            )

        if action.executable != registered.executable:
            return self._deny(
                PolicyDecisionCode.EXECUTABLE_NOT_ALLOWED,
                "Executable differs from the registered operation.",
            )

        if action.arguments not in registered.allowed_argument_sets:
            return self._deny(
                PolicyDecisionCode.ARGUMENTS_NOT_ALLOWED,
                "Arguments are not permitted for this operation.",
            )

        if self.policy.profile not in registered.allowed_profiles:
            return self._deny(
                PolicyDecisionCode.PROFILE_RESTRICTED,
                "The action is unavailable in this profile.",
            )

        if (
            not isinstance(action.timeout_seconds, (int, float))
            or isinstance(action.timeout_seconds, bool)
            or not 0 < action.timeout_seconds <= (
                self.policy.limits.max_action_seconds
            )
            or not isinstance(action.max_output_bytes, int)
            or isinstance(action.max_output_bytes, bool)
            or not 0 < action.max_output_bytes <= (
                self.policy.limits.max_action_output_bytes
            )
        ):
            return self._deny(
                PolicyDecisionCode.RESOURCE_LIMIT_EXCEEDED,
                "The action exceeds permitted resource limits.",
            )

        if not set(action.prerequisite_fact_ids).issubset(
            verified_prerequisite_ids
        ):
            return self._deny(
                PolicyDecisionCode.PREREQUISITES_UNVERIFIED,
                "Required prerequisites have not been verified.",
            )

        if action.required_privilege_context_id is not None:
            if (
                privilege_context is None
                or not privilege_context.verified
            ):
                return self._deny(
                    PolicyDecisionCode.PRIVILEGE_CONTEXT_UNVERIFIED,
                    "The required privilege context is unverified.",
                )

            if (
                privilege_context.identifier
                != action.required_privilege_context_id
            ):
                return self._deny(
                    PolicyDecisionCode.PRIVILEGE_CONTEXT_MISMATCH,
                    "The active privilege context does not match.",
                )

        if registered.action_class == ActionClass.READ_ONLY:
            return self._allow(
                "Registered read-only inspection is permitted."
            )

        if registered.action_class == ActionClass.PRIVILEGED_READ:
            if (
                self.policy.profile != OperationalProfile.EXTENDED
                or self.policy.operation != "collect"
            ):
                return self._deny(
                    PolicyDecisionCode.OPERATION_RESTRICTED,
                    "Privileged collection requires Extended collect.",
                )

            if (
                privilege_context is None
                or not privilege_context.verified
                or privilege_context.euid != 0
            ):
                return self._deny(
                    PolicyDecisionCode.PRIVILEGE_CONTEXT_UNVERIFIED,
                    "Privileged collection requires verified root identity.",
                )

            return self._allow(
                "Privileged read is permitted in the verified context."
            )

        if registered.action_class == ActionClass.PRIVILEGE_TRANSITION:
            if (
                self.policy.profile != OperationalProfile.EXTENDED
                or self.policy.operation != "assess-privesc"
            ):
                return self._deny(
                    PolicyDecisionCode.OPERATION_RESTRICTED,
                    "Privilege transitions require Extended assessment.",
                )

            if not self.policy.authorization.permits_transition(
                action.name
            ):
                return self._deny(
                    PolicyDecisionCode.AUTHORIZATION_REQUIRED,
                    "Explicit authorization for this transition is absent.",
                )

            if (
                privilege_context is None
                or not privilege_context.verified
            ):
                return self._deny(
                    PolicyDecisionCode.PRIVILEGE_CONTEXT_UNVERIFIED,
                    "The starting privilege context is unverified.",
                )

            if not action.prerequisite_fact_ids:
                return self._deny(
                    PolicyDecisionCode.PREREQUISITES_UNVERIFIED,
                    "Privilege transitions require verified prerequisites.",
                )

            return self._allow(
                "The registered transition is explicitly authorized."
            )

        return self._deny(
            PolicyDecisionCode.INVALID_ACTION,
            "Unsupported action classification.",
        )

    @staticmethod
    def _allow(reason: str) -> PolicyDecision:
        """Construct a successful authorization decision."""
        return PolicyDecision(
            allowed=True,
            code=PolicyDecisionCode.ALLOWED,
            reason=reason,
        )

    @staticmethod
    def _deny(
        code: PolicyDecisionCode,
        reason: str,
    ) -> PolicyDecision:
        """Construct a denied authorization decision."""
        return PolicyDecision(
            allowed=False,
            code=code,
            reason=reason,
        )


def is_path_within_roots(
    path: str | os.PathLike[str],
    roots: tuple[str, ...],
    *,
    resolve_symlinks: bool = True,
) -> bool:
    """
    Check whether a path belongs to an approved filesystem root.

    Parameters:
        path: Absolute filesystem path, as a string or Path object.
        roots: Approved absolute root directories.
        resolve_symlinks: Resolve symlinks before comparison.

    Returns:
        True only if the path is contained within an allowed root.

    This check does not open the file.

    IMPORTANT:
        A separate path check followed by a file open is vulnerable
        to time-of-check/time-of-use races when attackers can change
        symlinks or directories.

        The collector must also enforce secure file-opening rules,
        file type restrictions, and read budgets at the point of use.
    """
    if not isinstance(path, (str, os.PathLike)):
        return False

    try:
        filesystem_path = os.fspath(path)

        if (
            not isinstance(filesystem_path, str)
            or not os.path.isabs(filesystem_path)
        ):
            return False

        # Reject explicit parent traversal before normalization.
        # Resolving a path must not silently authorize traversal.
        candidate = Path(filesystem_path)

        if ".." in candidate.parts:
            return False

        if resolve_symlinks:
            candidate = candidate.resolve(strict=False)

        for root in roots:
            if not isinstance(root, str) or not os.path.isabs(root):
                continue

            approved_root = Path(root)

            if ".." in approved_root.parts:
                continue

            if resolve_symlinks:
                approved_root = approved_root.resolve(strict=False)

            if (
                candidate == approved_root
                or candidate.is_relative_to(approved_root)
            ):
                return True

    except (OSError, RuntimeError, TypeError, ValueError):
        return False

    return False


def build_default_policy(
    profile: OperationalProfile = OperationalProfile.STANDALONE,
    operation: str = "standalone",
    *,
    authorization: Authorization | None = None,
    limits: ResourceLimits | None = None,
) -> InspectionPolicy:
    """
    Construct an EnvSight policy with conservative defaults.

    Authorization is never inferred from the selected profile,
    the current username, or the presence of sudo.

    The caller must supply an explicit authorization object
    before registered privilege-transition actions can be allowed.
    """
    return InspectionPolicy(
        profile=profile,
        operation=operation,
        authorization=(
            authorization
            if authorization is not None
            else Authorization()
        ),
        limits=limits if limits is not None else ResourceLimits(),
    )
