"""EnvSight — Security Policy and Execution Authorization.

Policy evaluation is side-effect-free. Evidence is never executable authority.

Only registered operations with exact executable and argument matches can be
approved. Privilege transitions additionally require explicit authorization,
verified prerequisites, and a verified starting privilege context.

The transition-method registry is separate from executable action registration.
Registering a transition method does not make it executable through the
ordinary SecureExecutor.

This module does not execute commands or establish privileged sessions.
"""

from __future__ import annotations

import math
import os
import re

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from .models import InspectionAction, OperationalProfile, PrivilegeContext

if TYPE_CHECKING:
    from .transition_methods import TransitionMethod
    from .transition_prerequisites import TransitionPrerequisiteAssessment


class ActionClass(str, Enum):
    """Security classification of a registered operation."""

    READ_ONLY = "read_only"
    PRIVILEGED_READ = "privileged_read"
    PRIVILEGE_TRANSITION = "privilege_transition"


class PolicyDecisionCode(str, Enum):
    """Machine-readable authorization outcomes."""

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

    # Method-level decisions are distinct from ordinary action decisions.
    TRANSITION_METHOD_UNREGISTERED = "transition_method_unregistered"
    TRANSITION_METHOD_DISABLED = "transition_method_disabled"
    TRANSITION_METHOD_MISMATCH = "transition_method_mismatch"


@dataclass(frozen=True, slots=True)
class ResourceLimits:
    """Finite, positive resource ceilings; enforcement belongs to callers."""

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
        seconds = self.max_action_seconds

        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError(
                "Action timeout must be a positive, finite number."
            )

        integer_limits = (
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

        if any(
            type(value) is not int or value <= 0
            for value in integer_limits
        ):
            raise ValueError(
                "Count, depth, and byte limits must be positive integers."
            )


_SAFE_ARGUMENT = re.compile(r"^[A-Za-z0-9_./:@%+=,-]+$")
_SAFE_EXECUTABLE = re.compile(r"^/[A-Za-z0-9_./+-]+$")


@dataclass(frozen=True, slots=True)
class RegisteredAction:
    """Trusted definition of an operation and its exact permitted arguments."""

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
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Registered action name is required.")

        if (
            not isinstance(self.executable, str)
            or not _SAFE_EXECUTABLE.fullmatch(self.executable)
            or ".." in Path(self.executable).parts
        ):
            raise ValueError(
                "Registered executables require safe absolute paths."
            )

        if not isinstance(self.action_class, ActionClass):
            raise ValueError(
                "Registered action class must be an ActionClass."
            )

        if (
            not isinstance(self.allowed_argument_sets, tuple)
            or not self.allowed_argument_sets
        ):
            raise ValueError(
                "At least one permitted argument tuple is required."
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

        if (
            not isinstance(self.allowed_profiles, tuple)
            or not self.allowed_profiles
            or any(
                not isinstance(profile, OperationalProfile)
                for profile in self.allowed_profiles
            )
        ):
            raise ValueError(
                "Allowed profiles must be a nonempty tuple "
                "of operational profiles."
            )

        if not isinstance(self.description, str):
            raise ValueError(
                "Registered action description must be text."
            )


@dataclass(frozen=True, slots=True)
class Authorization:
    """Explicit trusted authorization, not inferred from profile or UID.

    The authorization scope applies to one policy instance.

    A method name must be explicitly included in the authorized set.
    A nonempty source and reference are required for provenance.

    This object records a declared authorization decision. It does not
    independently authenticate the operator or prove that the operating
    system permits a requested transition.
    """

    privilege_transitions_allowed: bool = False
    authorized_transition_names: frozenset[str] = frozenset()
    authorization_source: str = ""
    authorization_reference: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.privilege_transitions_allowed, bool):
            raise TypeError(
                "Privilege-transition authorization flag must be boolean."
            )

        if not isinstance(self.authorized_transition_names, frozenset):
            raise TypeError(
                "Authorized transition names must be a frozenset."
            )

        if any(
            not isinstance(name, str) or not name.strip()
            for name in self.authorized_transition_names
        ):
            raise ValueError(
                "Authorized transition names must be nonempty strings."
            )

        if (
            not isinstance(self.authorization_source, str)
            or not isinstance(self.authorization_reference, str)
        ):
            raise TypeError(
                "Authorization provenance must be text."
            )

    def permits_transition(self, name: str) -> bool:
        """Check whether an action or method is in the declared scope."""

        return (
            self.privilege_transitions_allowed
            and bool(self.authorization_source.strip())
            and bool(self.authorization_reference.strip())
            and name in self.authorized_transition_names
        )


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """One side-effect-free policy decision."""

    allowed: bool
    code: PolicyDecisionCode
    reason: str


@dataclass(frozen=True, slots=True)
class InspectionPolicy:
    """Immutable policy settings for a single run."""

    profile: OperationalProfile = OperationalProfile.STANDALONE
    operation: str = "standalone"
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    authorization: Authorization = field(default_factory=Authorization)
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
        if self.profile == OperationalProfile.STANDALONE:
            if self.operation != "standalone":
                raise ValueError(
                    "Standalone profile requires standalone operation."
                )

        elif self.profile == OperationalProfile.EXTENDED:
            if self.operation not in ("assess-privesc", "collect"):
                raise ValueError(
                    "Extended profile requires an explicit operation."
                )

        else:
            raise ValueError(
                "Unsupported operational profile."
            )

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
        allowed_argument_sets=(("--list",), ("--json",)),
        description="Inspect mounted filesystem metadata.",
    ),
    RegisteredAction(
        name="services",
        executable="/usr/bin/systemctl",
        action_class=ActionClass.READ_ONLY,
        allowed_argument_sets=(
            ("list-units", "--type=service", "--all", "--no-pager"),
        ),
        description="Inspect systemd service metadata.",
    ),
)


class PolicyEngine:
    """Side-effect-free authorization against trusted registrations."""

    def __init__(
        self,
        policy: InspectionPolicy,
        actions: tuple[RegisteredAction, ...] = DEFAULT_ACTIONS,
    ) -> None:
        if not isinstance(policy, InspectionPolicy):
            raise TypeError("An InspectionPolicy is required.")

        self.policy = policy
        self._actions: dict[str, RegisteredAction] = {}

        for action in actions:
            if not isinstance(action, RegisteredAction):
                raise TypeError(
                    "Only RegisteredAction instances may be registered."
                )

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
        """Evaluate one exact registered inspection action."""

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
            or not math.isfinite(action.timeout_seconds)
            or not 0 < action.timeout_seconds
            <= self.policy.limits.max_action_seconds
            or not isinstance(action.max_output_bytes, int)
            or isinstance(action.max_output_bytes, bool)
            or not 0 < action.max_output_bytes
            <= self.policy.limits.max_action_output_bytes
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

    def evaluate_transition_method(
        self,
        method: TransitionMethod,
        *,
        prerequisite_assessment: TransitionPrerequisiteAssessment,
        privilege_context: PrivilegeContext | None = None,
    ) -> PolicyDecision:
        """Evaluate a trusted transition method without executing it.

        The method must exactly match a built-in registry entry.

        This intentionally uses the built-in method registry rather than
        accepting a caller-provided registry containing arbitrary methods.

        A successful decision means only that the method may proceed to
        separately implemented execution-time checks. It does not prove
        that the operating system will grant the requested identity.
        """
        from .transition_methods import (
            TransitionMethod,
            build_default_transition_registry,
        )
        from .transition_prerequisites import (
            TransitionPrerequisiteAssessment,
            PrerequisiteState,
        )

        if not isinstance(method, TransitionMethod):
            return self._deny(
                PolicyDecisionCode.INVALID_ACTION,
                "A trusted transition method is required.",
            )

        registry = build_default_transition_registry()
        registered = registry.get(method.identifier)

        if registered is None:
            return self._deny(
                PolicyDecisionCode.TRANSITION_METHOD_UNREGISTERED,
                "The transition method is not registered.",
            )

        if method != registered:
            return self._deny(
                PolicyDecisionCode.TRANSITION_METHOD_MISMATCH,
                "The transition method differs from its trusted definition.",
            )

        if not registered.enabled:
            return self._deny(
                PolicyDecisionCode.TRANSITION_METHOD_DISABLED,
                "The transition method is disabled.",
            )

        if (
            self.policy.profile != OperationalProfile.EXTENDED
            or self.policy.operation != "assess-privesc"
        ):
            return self._deny(
                PolicyDecisionCode.OPERATION_RESTRICTED,
                "Transition methods require Extended assessment.",
            )

        if not self.policy.authorization.permits_transition(
            method.identifier
        ):
            return self._deny(
                PolicyDecisionCode.AUTHORIZATION_REQUIRED,
                "The transition method is outside the authorized scope.",
            )

        if (
            privilege_context is None
            or not isinstance(privilege_context, PrivilegeContext)
            or not privilege_context.verified
        ):
            return self._deny(
                PolicyDecisionCode.PRIVILEGE_CONTEXT_UNVERIFIED,
                "A verified starting privilege context is required.",
            )

        if not isinstance(
            prerequisite_assessment,
            TransitionPrerequisiteAssessment,
        ):
            return self._deny(
                PolicyDecisionCode.PREREQUISITES_UNVERIFIED,
                "A trusted prerequisite assessment is required.",
            )

        if prerequisite_assessment.method_id != method.identifier:
            return self._deny(
                PolicyDecisionCode.PREREQUISITES_UNVERIFIED,
                "Prerequisite assessment belongs to another method.",
            )

        expected = {
            prerequisite.identifier: prerequisite
            for prerequisite in method.prerequisites
        }

        actual = {
            result.identifier: result
            for result in prerequisite_assessment.results
        }

        if (
            len(actual) != len(prerequisite_assessment.results)
            or set(actual) != set(expected)
        ):
            return self._deny(
                PolicyDecisionCode.PREREQUISITES_UNVERIFIED,
                "Prerequisite results are incomplete or duplicated.",
            )

        for identifier, prerequisite in expected.items():
            result = actual[identifier]

            if (
                result.kind != prerequisite.kind
                or result.required != prerequisite.required
            ):
                return self._deny(
                    PolicyDecisionCode.PREREQUISITES_UNVERIFIED,
                    "Prerequisite result does not match its definition.",
                )

            if (
                prerequisite.required
                and result.state != PrerequisiteState.VERIFIED
            ):
                return self._deny(
                    PolicyDecisionCode.PREREQUISITES_UNVERIFIED,
                    "One or more required prerequisites remain unverified.",
                )

        return self._allow(
            "Registered transition method is within the declared "
            "authorization scope and its prerequisites are verified."
        )

    @staticmethod
    def _allow(reason: str) -> PolicyDecision:
        return PolicyDecision(
            True,
            PolicyDecisionCode.ALLOWED,
            reason,
        )

    @staticmethod
    def _deny(
        code: PolicyDecisionCode,
        reason: str,
    ) -> PolicyDecision:
        return PolicyDecision(
            False,
            code,
            reason,
        )


def is_path_within_roots(
    path: str | os.PathLike[str],
    roots: tuple[str, ...],
    *,
    resolve_symlinks: bool = True,
) -> bool:
    """Check approved roots; callers must defend against open-time races."""

    if not isinstance(path, (str, os.PathLike)):
        return False

    try:
        filesystem_path = os.fspath(path)

        if (
            not isinstance(filesystem_path, str)
            or not os.path.isabs(filesystem_path)
        ):
            return False

        candidate = Path(filesystem_path)

        if ".." in candidate.parts:
            return False

        if resolve_symlinks:
            candidate = candidate.resolve(strict=False)

        for root in roots:
            if (
                not isinstance(root, str)
                or not os.path.isabs(root)
            ):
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
    """Build conservative defaults without inferring authorization."""

    return InspectionPolicy(
        profile=profile,
        operation=operation,
        authorization=(
            authorization
            if authorization is not None
            else Authorization()
        ),
        limits=(
            limits
            if limits is not None
            else ResourceLimits()
        ),
    )
