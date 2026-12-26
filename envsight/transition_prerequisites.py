"""EnvSight — privilege-transition prerequisite verification.

Evaluate the environmental prerequisites of trusted transition methods.

This module is deliberately non-executing. It does not invoke sudo,
launch a shell, attempt privilege escalation, or alter the environment.

Responsibilities:

- Check supported executable locations.
- Validate executable filesystem ownership and permissions.
- Verify that a requested target identity is well-defined.
- Determine whether an interactive terminal is available.
- Preserve inconclusive authorization results.
- Return deterministic, structured prerequisite assessments.

Security guarantees:

- Discovery evidence cannot introduce executable paths.
- Symbolic-link executable paths are rejected.
- Executables and their parent directories must pass trust checks.
- Filesystem checks are snapshots, not execution-time guarantees.
- Authorization is never inferred from executable availability.
- Unknown prerequisites never become verified automatically.
- The execution subsystem must repeat relevant checks immediately
  before an authorized transition.
"""

from __future__ import annotations

import os
import stat

from dataclasses import dataclass
from enum import Enum
from typing import Callable

from .transition_methods import (
    PrerequisiteKind,
    TransitionMethod,
    TransitionPrerequisite,
)


class PrerequisiteState(str, Enum):
    """Represent the outcome of one prerequisite check."""

    VERIFIED = "verified"
    BLOCKED = "blocked"
    INCONCLUSIVE = "inconclusive"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True, slots=True)
class PrerequisiteResult:
    """Describe one prerequisite and its verification outcome."""

    identifier: str
    kind: PrerequisiteKind
    state: PrerequisiteState
    reason: str
    required: bool = True
    evidence_reference: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.identifier, str) or not self.identifier:
            raise ValueError("A prerequisite identifier is required.")

        if not isinstance(self.kind, PrerequisiteKind):
            raise TypeError("Invalid prerequisite kind.")

        if not isinstance(self.state, PrerequisiteState):
            raise TypeError("Invalid prerequisite state.")

        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("A prerequisite reason is required.")

        if not isinstance(self.required, bool):
            raise TypeError("Required must be boolean.")

        if self.evidence_reference is not None and (
            not isinstance(self.evidence_reference, str)
            or not self.evidence_reference.strip()
        ):
            raise ValueError("Invalid evidence reference.")


@dataclass(frozen=True, slots=True)
class TransitionPrerequisiteAssessment:
    """Hold the prerequisite results for one transition method.

    Eligibility is intentionally strict: every required prerequisite
    must have a VERIFIED result.

    This assessment is not an authorization grant and must not be used
    alone to launch a privileged process.
    """

    method_id: str
    results: tuple[PrerequisiteResult, ...]

    @property
    def eligible(self) -> bool:
        """Whether all required prerequisites were verified."""
        return bool(self.results) and all(
            not result.required
            or result.state == PrerequisiteState.VERIFIED
            for result in self.results
        )

    @property
    def blocked(self) -> bool:
        """Whether any required prerequisite was blocked."""
        return any(
            result.required
            and result.state == PrerequisiteState.BLOCKED
            for result in self.results
        )

    @property
    def inconclusive(self) -> bool:
        """Whether any required prerequisite remains inconclusive."""
        return any(
            result.required
            and result.state == PrerequisiteState.INCONCLUSIVE
            for result in self.results
        )


@dataclass(frozen=True, slots=True)
class AuthorizationEvidence:
    """A result supplied by a separate trusted authorization verifier.

    This record is not an authorization mechanism. Its producer must
    authenticate the authorization source, bind the result to the
    current user and exact transition method, and ensure freshness.

    Callers must not construct VERIFIED records from user-controlled
    text, untrusted files, or discovery findings.
    """

    method_id: str
    state: PrerequisiteState
    source: str
    reference: str

    def __post_init__(self) -> None:
        if not self.method_id or not self.method_id.strip():
            raise ValueError("Authorization method ID is required.")

        if not isinstance(self.state, PrerequisiteState):
            raise TypeError("Invalid authorization state.")

        if not self.source or not self.source.strip():
            raise ValueError("Authorization source is required.")

        if not self.reference or not self.reference.strip():
            raise ValueError("Authorization reference is required.")


AuthorizationVerifier = Callable[
    [TransitionMethod],
    AuthorizationEvidence | None,
]


def _trusted_directory_chain(path: str) -> tuple[bool, str]:
    """Inspect each directory from root to the executable parent.

    Every directory must be owned by root, must be a directory,
    and must not be group-writable or world-writable.

    This conservative rule may reject legitimate configurations.
    It deliberately does not follow symbolic links.
    """
    parent = os.path.dirname(path)
    current = "/"

    try:
        root_info = os.lstat(current)

        if (
            not stat.S_ISDIR(root_info.st_mode)
            or root_info.st_uid != 0
            or root_info.st_mode & 0o022
        ):
            return False, "Root directory failed trust checks."

        for component in parent.strip("/").split("/"):
            if not component:
                continue

            current = os.path.join(current, component)
            info = os.lstat(current)

            if not stat.S_ISDIR(info.st_mode):
                return False, "Executable parent is not a trusted directory."

            if info.st_uid != 0 or info.st_mode & 0o022:
                return False, "Executable parent directory is not trusted."

    except OSError:
        return False, "Executable parent directory could not be inspected."

    return True, "Executable parent directory chain passed trust checks."


def _inspect_executable(path: str) -> tuple[bool, str]:
    """Check a candidate executable without launching it.

    These checks reduce exposure to unsafe paths, but do not eliminate
    time-of-check/time-of-use races. Execution must revalidate.
    """
    if (
        not isinstance(path, str)
        or not path.startswith("/")
        or os.path.normpath(path) != path
        or "\x00" in path
    ):
        return False, "Executable path is invalid."

    trusted, reason = _trusted_directory_chain(path)

    if not trusted:
        return False, reason

    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False, "Executable does not exist."
    except OSError:
        return False, "Executable metadata could not be inspected."

    if not stat.S_ISREG(info.st_mode):
        return False, "Executable is not a regular file."

    if info.st_uid != 0:
        return False, "Executable is not owned by root."

    if info.st_mode & 0o022:
        return False, "Executable is group-writable or world-writable."

    if not info.st_mode & 0o111:
        return False, "Executable has no executable permission bits."

    if not os.access(path, os.X_OK):
        return False, "Executable is not accessible for execution."

    return True, "Executable passed the current filesystem trust checks."


def _select_executable(
    method: TransitionMethod,
) -> tuple[str | None, str]:
    """Find the first trusted executable from the method's allowlist."""
    reasons: list[str] = []

    for candidate in method.executable_candidates:
        trusted, reason = _inspect_executable(candidate)

        if trusted:
            return candidate, reason

        reasons.append(f"{candidate}: {reason}")

    return None, "; ".join(reasons) or "No executable candidates."


def _terminal_available() -> bool:
    """Check for a terminal on standard input, output, and error."""
    try:
        return all(
            os.isatty(descriptor)
            for descriptor in (0, 1, 2)
        )
    except OSError:
        return False


class TransitionPrerequisiteVerifier:
    """Evaluate registered transition-method prerequisites.

    An optional authorization verifier may provide independently
    established authorization evidence. Without such a verifier,
    authorization remains INCONCLUSIVE.

    This class never invokes a transition method.
    """

    def __init__(
        self,
        *,
        authorization_verifier: AuthorizationVerifier | None = None,
    ) -> None:
        if (
            authorization_verifier is not None
            and not callable(authorization_verifier)
        ):
            raise TypeError("Authorization verifier must be callable.")

        self._authorization_verifier = authorization_verifier

    def assess(
        self,
        method: TransitionMethod,
    ) -> TransitionPrerequisiteAssessment:
        """Assess every declared prerequisite of one trusted method."""
        if not isinstance(method, TransitionMethod):
            raise TypeError("A registered TransitionMethod is required.")

        selected_path, executable_reason = _select_executable(method)
        results: list[PrerequisiteResult] = []

        authorization: AuthorizationEvidence | None = None

        if self._authorization_verifier is not None:
            try:
                authorization = self._authorization_verifier(method)
            except Exception:
                # Authorization-verifier failures cannot become grants.
                authorization = None

        if authorization is not None and (
            not isinstance(authorization, AuthorizationEvidence)
            or authorization.method_id != method.identifier
        ):
            authorization = None

        for prerequisite in method.prerequisites:
            results.append(
                self._evaluate(
                    method=method,
                    prerequisite=prerequisite,
                    selected_path=selected_path,
                    executable_reason=executable_reason,
                    authorization=authorization,
                )
            )

        return TransitionPrerequisiteAssessment(
            method_id=method.identifier,
            results=tuple(results),
        )

    @staticmethod
    def _evaluate(
        *,
        method: TransitionMethod,
        prerequisite: TransitionPrerequisite,
        selected_path: str | None,
        executable_reason: str,
        authorization: AuthorizationEvidence | None,
    ) -> PrerequisiteResult:
        """Evaluate one declared prerequisite without side effects."""
        kind = prerequisite.kind
        evidence_reference: str | None = None

        if kind == PrerequisiteKind.EXECUTABLE_AVAILABLE:
            state = (
                PrerequisiteState.VERIFIED
                if selected_path is not None
                else PrerequisiteState.BLOCKED
            )
            reason = (
                f"Trusted executable available: {selected_path}"
                if selected_path is not None
                else executable_reason
            )
            evidence_reference = selected_path

        elif kind == PrerequisiteKind.EXECUTABLE_TRUSTED:
            state = (
                PrerequisiteState.VERIFIED
                if selected_path is not None
                else PrerequisiteState.BLOCKED
            )
            reason = executable_reason
            evidence_reference = selected_path

        elif kind == PrerequisiteKind.TARGET_IDENTITY_DEFINED:
            if method.target_uid == 0:
                state = PrerequisiteState.VERIFIED
                reason = "The method explicitly targets effective UID zero."
            else:
                state = PrerequisiteState.INCONCLUSIVE
                reason = (
                    "This verifier does not establish the requested "
                    "non-root target identity."
                )

        elif kind == PrerequisiteKind.INTERACTIVE_TERMINAL_AVAILABLE:
            if _terminal_available():
                state = PrerequisiteState.VERIFIED
                reason = "An interactive terminal is available."
            else:
                state = PrerequisiteState.BLOCKED
                reason = "No suitable interactive terminal is available."

        elif kind == PrerequisiteKind.AUTHORIZATION_VERIFIED:
            if authorization is None:
                state = PrerequisiteState.INCONCLUSIVE
                reason = (
                    "No independently verified authorization evidence "
                    "is available for this method."
                )
            else:
                state = authorization.state
                reason = (
                    "Authorization verification result supplied by "
                    f"{authorization.source}."
                )
                evidence_reference = authorization.reference

        else:
            state = PrerequisiteState.INCONCLUSIVE
            reason = "Unsupported prerequisite verification kind."

        return PrerequisiteResult(
            identifier=prerequisite.identifier,
            kind=kind,
            state=state,
            reason=reason,
            required=prerequisite.required,
            evidence_reference=evidence_reference,
        )
