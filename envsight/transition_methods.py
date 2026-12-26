"""EnvSight — trusted Linux privilege-transition method catalog.

Define a deterministic, extensible registry of reviewed privilege-transition
methods for explicitly authorized Linux security assessments.

This module contains method definitions and registration logic only. It does
not execute commands, authenticate users, grant privileges, or launch shells.

Security principles:

- Only trusted application code registers transition methods.
- Collected evidence cannot register or modify executable methods.
- Method definitions are immutable.
- Each method declares its prerequisites and execution strategy.
- Registration does not imply authorization.
- Discovery findings are not automatically executable transitions.
- Actual privilege acquisition requires independent runtime verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class TransitionMethodError(ValueError):
    """A transition method or registry operation is invalid."""


class TransitionStrategy(str, Enum):
    """Identify the reviewed mechanism used for a transition."""

    SUDO = "sudo"


class PrerequisiteKind(str, Enum):
    """Identify the type of prerequisite a method requires."""

    EXECUTABLE_AVAILABLE = "executable_available"
    EXECUTABLE_TRUSTED = "executable_trusted"
    AUTHORIZATION_VERIFIED = "authorization_verified"
    TARGET_IDENTITY_DEFINED = "target_identity_defined"
    INTERACTIVE_TERMINAL_AVAILABLE = "interactive_terminal_available"


@dataclass(frozen=True, slots=True)
class TransitionPrerequisite:
    """Describe a requirement that must be verified before execution.

    Attributes:
        identifier: Stable, method-specific prerequisite identifier.
        kind: Category of the required verification.
        description: Human-readable explanation of the requirement.
        required: Whether the prerequisite must pass.

    Prerequisite declarations are not verification results.
    """

    identifier: str
    kind: PrerequisiteKind
    description: str
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not self.identifier:
            raise TransitionMethodError(
                "Prerequisite identifier must be nonempty."
            )

        if not isinstance(self.kind, PrerequisiteKind):
            raise TransitionMethodError(
                "Prerequisite kind must be registered."
            )

        if not isinstance(self.description, str) or not self.description.strip():
            raise TransitionMethodError(
                "Prerequisite description must be nonempty."
            )

        if not isinstance(self.required, bool):
            raise TransitionMethodError(
                "Prerequisite required flag must be boolean."
            )


@dataclass(frozen=True, slots=True)
class TransitionMethod:
    """Describe one trusted, predefined privilege-transition method.

    Attributes:
        identifier: Unique stable method identifier.
        name: Human-readable method name.
        strategy: Reviewed transition mechanism.
        description: Intended behavior and assessment purpose.
        target_uid: Expected effective UID after successful transition.
        prerequisites: Method-specific verification requirements.
        executable_candidates: Trusted executable locations to inspect.
        supports_interactive_session: Whether the method can establish
            an interactive session when separately implemented.
        enabled: Whether the method is available for consideration.

    A method marked enabled is not automatically authorized.

    No executable candidate is launched by this data model.
    """

    identifier: str
    name: str
    strategy: TransitionStrategy
    description: str
    target_uid: int
    prerequisites: tuple[TransitionPrerequisite, ...]
    executable_candidates: tuple[str, ...]
    supports_interactive_session: bool = False
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not self.identifier.strip():
            raise TransitionMethodError(
                "Transition method identifier must be nonempty."
            )

        if not isinstance(self.name, str) or not self.name.strip():
            raise TransitionMethodError(
                "Transition method name must be nonempty."
            )

        if not isinstance(self.strategy, TransitionStrategy):
            raise TransitionMethodError(
                "Transition strategy must be registered."
            )

        if not isinstance(self.description, str) or not self.description.strip():
            raise TransitionMethodError(
                "Transition method description must be nonempty."
            )

        if (
            not isinstance(self.target_uid, int)
            or isinstance(self.target_uid, bool)
            or self.target_uid < 0
        ):
            raise TransitionMethodError(
                "Target UID must be a nonnegative integer."
            )

        if (
            not isinstance(self.prerequisites, tuple)
            or not self.prerequisites
            or any(
                not isinstance(item, TransitionPrerequisite)
                for item in self.prerequisites
            )
        ):
            raise TransitionMethodError(
                "A method requires trusted prerequisite definitions."
            )

        prerequisite_ids = [
            item.identifier for item in self.prerequisites
        ]

        if len(prerequisite_ids) != len(set(prerequisite_ids)):
            raise TransitionMethodError(
                "Duplicate prerequisite identifiers are not allowed."
            )

        if (
            not isinstance(self.executable_candidates, tuple)
            or not self.executable_candidates
        ):
            raise TransitionMethodError(
                "At least one executable candidate is required."
            )

        for candidate in self.executable_candidates:
            if (
                not isinstance(candidate, str)
                or not candidate.startswith("/")
                or "\x00" in candidate
            ):
                raise TransitionMethodError(
                    "Executable candidates must be absolute paths."
                )

        if not isinstance(self.supports_interactive_session, bool):
            raise TransitionMethodError(
                "Interactive-session flag must be boolean."
            )

        if not isinstance(self.enabled, bool):
            raise TransitionMethodError(
                "Enabled flag must be boolean."
            )


class TransitionMethodRegistry:
    """Maintain trusted privilege-transition definitions.

    Registry entries are installed by application code, not dynamically
    loaded from inspected files, command output, or security findings.

    The registry does not authorize or execute methods.
    """

    def __init__(self) -> None:
        self._methods: dict[str, TransitionMethod] = {}

    def register(self, method: TransitionMethod) -> None:
        """Register a unique trusted transition method."""
        if not isinstance(method, TransitionMethod):
            raise TypeError(
                "Only TransitionMethod instances may be registered."
            )

        if method.identifier in self._methods:
            raise TransitionMethodError(
                f"Duplicate transition method: {method.identifier}"
            )

        self._methods[method.identifier] = method

    def get(self, identifier: str) -> TransitionMethod | None:
        """Return a method by identifier, if registered."""
        return self._methods.get(identifier)

    def methods(
        self,
        *,
        enabled_only: bool = False,
    ) -> tuple[TransitionMethod, ...]:
        """Return methods in deterministic identifier order."""
        return tuple(
            method
            for identifier, method in sorted(self._methods.items())
            if not enabled_only or method.enabled
        )

    def register_many(
        self,
        methods: Iterable[TransitionMethod],
    ) -> None:
        """Register multiple methods without partial registry mutation.

        Validate the complete incoming batch before changing the registry.
        """
        incoming = tuple(methods)
        identifiers: set[str] = set()

        for method in incoming:
            if not isinstance(method, TransitionMethod):
                raise TypeError(
                    "Only TransitionMethod instances may be registered."
                )

            if (
                method.identifier in identifiers
                or method.identifier in self._methods
            ):
                raise TransitionMethodError(
                    f"Duplicate transition method: {method.identifier}"
                )

            identifiers.add(method.identifier)

        for method in incoming:
            self._methods[method.identifier] = method


def register_builtin_transition_methods(
    registry: TransitionMethodRegistry,
) -> None:
    """Register EnvSight's initial reviewed transition definitions.

    The sudo method describes an authorized interactive transition
    targeting effective UID zero.

    It does not assume that sudo is installed, that the current account
    is permitted to use it, or that authentication will succeed.
    """
    registry.register(
        TransitionMethod(
            identifier="transition.sudo.root",
            name="Authorized sudo root session",
            strategy=TransitionStrategy.SUDO,
            description=(
                "Establish a root execution context through an "
                "explicitly authorized sudo configuration."
            ),
            target_uid=0,
            prerequisites=(
                TransitionPrerequisite(
                    identifier="sudo.executable_available",
                    kind=PrerequisiteKind.EXECUTABLE_AVAILABLE,
                    description=(
                        "A supported sudo executable is available."
                    ),
                ),
                TransitionPrerequisite(
                    identifier="sudo.executable_trusted",
                    kind=PrerequisiteKind.EXECUTABLE_TRUSTED,
                    description=(
                        "The sudo executable passes trusted-path "
                        "and filesystem integrity checks."
                    ),
                ),
                TransitionPrerequisite(
                    identifier="sudo.authorization_verified",
                    kind=PrerequisiteKind.AUTHORIZATION_VERIFIED,
                    description=(
                        "The current account has verified permission "
                        "to perform the requested root transition."
                    ),
                ),
                TransitionPrerequisite(
                    identifier="sudo.target_identity",
                    kind=PrerequisiteKind.TARGET_IDENTITY_DEFINED,
                    description=(
                        "The requested target identity is root."
                    ),
                ),
                TransitionPrerequisite(
                    identifier="sudo.interactive_terminal",
                    kind=PrerequisiteKind.INTERACTIVE_TERMINAL_AVAILABLE,
                    description=(
                        "An interactive terminal is available for "
                        "the authorized elevated session."
                    ),
                ),
            ),
            executable_candidates=(
                "/usr/bin/sudo",
                "/bin/sudo",
            ),
            supports_interactive_session=True,
        )
    )


def build_default_transition_registry() -> TransitionMethodRegistry:
    """Build a new registry containing EnvSight's built-in methods."""
    registry = TransitionMethodRegistry()
    register_builtin_transition_methods(registry)
    return registry
