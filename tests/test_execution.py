
"""
EnvSight — Secure Execution and Policy Tests.

Test the security boundaries surrounding approved inspection
actions and bounded subprocess execution.

Coverage includes:

- Registered command allowlisting.
- Executable and argument validation.
- Explicit action approval.
- Prerequisite verification.
- Profile and operation restrictions.
- Privileged-read authorization.
- Privilege-transition authorization.
- Resource limits.
- Rejected actions never launching subprocesses.
- Missing executables.
- Process-start failures.
- Output sanitization.
- Timeout and output-budget enforcement contracts.
- Execution-attempt accounting.
- Filesystem read-root containment.

Safety:

All subprocess creation is intercepted by pytest monkeypatch
fixtures. No real Linux inspection or privilege-transition
commands are launched.

Tests of private helper functions are intentionally limited
to stable security properties rather than implementation
details of operating-system selectors or process groups.

The test suite is designed to reveal security regressions,
not to bypass the production policy engine.
"""

from __future__ import annotations

import os
import subprocess

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pytest

from envsight.executor import SecureExecutor, _sanitize_output
from envsight.models import (
    ActionStatus,
    FailureCategory,
    InspectionAction,
    OperationalProfile,
    PrivilegeContext,
    stable_identifier,
)
from envsight.policy import (
    ActionClass,
    Authorization,
    InspectionPolicy,
    PolicyEngine,
    RegisteredAction,
    ResourceLimits,
    build_default_policy,
    is_path_within_roots,
)


# ---------------------------------------------------------------------
# Safe action construction
# ---------------------------------------------------------------------

def make_action(
    *,
    name: str = "kernel",
    executable: str = "/usr/bin/uname",
    arguments: tuple[str, ...] = ("-r",),
    approved: bool = True,
    prerequisite_fact_ids: tuple[str, ...] = (),
    required_privilege_context_id: str | None = None,
    timeout_seconds: float = 1.0,
    max_output_bytes: int = 1024,
) -> InspectionAction:
    """Construct a deterministic inspection action for testing."""
    return InspectionAction(
        identifier=stable_identifier(
            "test_inspection_action",
            name,
            executable,
            arguments,
            approved,
            prerequisite_fact_ids,
            required_privilege_context_id,
            timeout_seconds,
            max_output_bytes,
        ),
        name=name,
        executable=executable,
        arguments=arguments,
        purpose="Controlled secure-execution test.",
        prerequisite_fact_ids=prerequisite_fact_ids,
        required_privilege_context_id=(
            required_privilege_context_id
        ),
        timeout_seconds=timeout_seconds,
        max_output_bytes=max_output_bytes,
        approved=approved,
    )


@pytest.fixture
def safe_action() -> InspectionAction:
    """Return an approved, registered read-only inspection."""
    return make_action()


@pytest.fixture
def subprocess_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """
    Forbid real subprocess creation and record attempted launches.

    A test must never rely on the availability or behavior of
    the host's actual inspection executables.
    """
    attempts: list[dict[str, Any]] = []

    def guarded_popen(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        attempts.append(
            {
                "args": args,
                "kwargs": kwargs,
            }
        )

        raise AssertionError(
            "Real subprocess execution is forbidden in tests."
        )

    monkeypatch.setattr(
        subprocess,
        "Popen",
        guarded_popen,
    )

    return attempts


@pytest.fixture
def safe_executor(
    policy_engine: PolicyEngine,
) -> SecureExecutor:
    """Provide the real executor with a controlled test policy."""
    return SecureExecutor(policy_engine)


# ---------------------------------------------------------------------
# Action registration and allowlisting
# ---------------------------------------------------------------------

def test_registered_read_only_action_is_allowed(
    policy_engine: PolicyEngine,
    safe_action: InspectionAction,
) -> None:
    """A correctly registered, approved action may be inspected."""
    decision = policy_engine.evaluate(safe_action)

    assert decision.allowed is True


def test_unregistered_command_is_denied(
    policy_engine: PolicyEngine,
) -> None:
    """Unknown commands must not inherit permission from the profile."""
    action = make_action(
        name="unknown_command",
        executable="/usr/bin/unknown-command",
    )

    assert policy_engine.evaluate(action).allowed is False


def test_unregistered_command_never_launches(
    safe_executor: SecureExecutor,
    subprocess_guard: list[dict[str, Any]],
) -> None:
    """The executor must reject unknown actions before process creation."""
    action = make_action(
        name="unknown_command",
        executable="/usr/bin/unknown-command",
    )

    record = safe_executor.execute(action)

    assert record.status == ActionStatus.BLOCKED
    assert subprocess_guard == []


def test_executable_substitution_is_denied(
    policy_engine: PolicyEngine,
) -> None:
    """A registered action name cannot authorize another executable."""
    action = make_action(
        name="kernel",
        executable="/bin/sh",
        arguments=("-r",),
    )

    assert policy_engine.evaluate(action).allowed is False


@pytest.mark.parametrize(
    "arguments",
    [
        ("-a", "--unexpected"),
        ("-r", "--unexpected"),
        ("-r;id",),
        ("$(id)",),
        ("-r", "&&", "id"),
        ("--help",),
    ],
)
def test_unregistered_arguments_are_denied(
    policy_engine: PolicyEngine,
    arguments: tuple[str, ...],
) -> None:
    """Only explicitly registered argument sequences are accepted."""
    action = make_action(arguments=arguments)

    assert policy_engine.evaluate(action).allowed is False


def test_shell_metacharacters_do_not_expand_permissions(
    policy_engine: PolicyEngine,
) -> None:
    """Shell-like argument content must not be interpreted as policy."""
    action = make_action(
        arguments=("-r;echo synthetic",),
    )

    assert policy_engine.evaluate(action).allowed is False


def test_action_requires_explicit_approval(
    policy_engine: PolicyEngine,
) -> None:
    """Registration alone does not approve an inspection request."""
    action = make_action(approved=False)

    assert policy_engine.evaluate(action).allowed is False


def test_unapproved_action_never_launches(
    safe_executor: SecureExecutor,
    subprocess_guard: list[dict[str, Any]],
) -> None:
    """An unapproved action must be blocked before subprocess creation."""
    record = safe_executor.execute(
        make_action(approved=False)
    )

    assert record.status == ActionStatus.BLOCKED
    assert subprocess_guard == []


# ---------------------------------------------------------------------
# Prerequisite and context checks
# ---------------------------------------------------------------------

def test_missing_prerequisite_blocks_action(
    policy_engine: PolicyEngine,
) -> None:
    """A declared prerequisite cannot be assumed verified."""
    action = make_action(
        prerequisite_fact_ids=("fact-verified-required",),
    )

    decision = policy_engine.evaluate(
        action,
        verified_prerequisite_ids=frozenset(),
    )

    assert decision.allowed is False


def test_verified_prerequisite_allows_read_only_action(
    policy_engine: PolicyEngine,
) -> None:
    """A verified prerequisite may satisfy a read-only action."""
    action = make_action(
        prerequisite_fact_ids=("fact-verified-required",),
    )

    decision = policy_engine.evaluate(
        action,
        verified_prerequisite_ids=frozenset(
            {"fact-verified-required"}
        ),
    )

    assert decision.allowed is True


def test_unrelated_prerequisite_does_not_satisfy_action(
    policy_engine: PolicyEngine,
) -> None:
    """One fact identifier cannot substitute for another."""
    action = make_action(
        prerequisite_fact_ids=("required-fact",),
    )

    decision = policy_engine.evaluate(
        action,
        verified_prerequisite_ids=frozenset(
            {"unrelated-fact"}
        ),
    )

    assert decision.allowed is False


def test_required_context_must_be_present(
    policy_engine: PolicyEngine,
) -> None:
    """Context-bound actions cannot run without a matching context."""
    action = make_action(
        required_privilege_context_id="context-required",
    )

    assert policy_engine.evaluate(
        action,
        privilege_context=None,
    ).allowed is False


def test_mismatched_context_is_denied(
    policy_engine: PolicyEngine,
    unprivileged_context: PrivilegeContext,
) -> None:
    """A verified but unrelated context cannot satisfy an action."""
    action = make_action(
        required_privilege_context_id="different-context",
    )

    assert policy_engine.evaluate(
        action,
        privilege_context=unprivileged_context,
    ).allowed is False


def test_matching_verified_context_is_accepted(
    policy_engine: PolicyEngine,
    unprivileged_context: PrivilegeContext,
) -> None:
    """A matching verified context may satisfy a read-only action."""
    action = make_action(
        required_privilege_context_id=(
            unprivileged_context.identifier
        ),
    )

    decision = policy_engine.evaluate(
        action,
        privilege_context=unprivileged_context,
    )

    assert decision.allowed is True


def test_unverified_context_cannot_authorize_bound_action(
    policy_engine: PolicyEngine,
    unverified_context: PrivilegeContext,
) -> None:
    """An unverified identity cannot satisfy context-bound policy."""
    action = make_action(
        required_privilege_context_id=(
            unverified_context.identifier
        ),
    )

    assert policy_engine.evaluate(
        action,
        privilege_context=unverified_context,
    ).allowed is False


# ---------------------------------------------------------------------
# Resource limits
# ---------------------------------------------------------------------

def test_action_timeout_limit_is_enforced(
    policy_engine: PolicyEngine,
) -> None:
    """An action exceeding the configured timeout must be denied."""
    limit = policy_engine.policy.limits.max_action_seconds

    action = make_action(
        timeout_seconds=limit + 1,
    )

    assert policy_engine.evaluate(action).allowed is False


def test_action_output_limit_is_enforced(
    policy_engine: PolicyEngine,
) -> None:
    """An action cannot request output beyond the policy budget."""
    limit = (
        policy_engine.policy.limits.max_action_output_bytes
    )

    action = make_action(
        max_output_bytes=limit + 1,
    )

    assert policy_engine.evaluate(action).allowed is False


def test_action_at_resource_boundary_is_allowed(
    policy_engine: PolicyEngine,
) -> None:
    """An action may use, but not exceed, its configured limits."""
    limits = policy_engine.policy.limits

    action = make_action(
        timeout_seconds=limits.max_action_seconds,
        max_output_bytes=limits.max_action_output_bytes,
    )

    assert policy_engine.evaluate(action).allowed is True


def test_oversized_action_never_launches(
    safe_executor: SecureExecutor,
    policy_engine: PolicyEngine,
    subprocess_guard: list[dict[str, Any]],
) -> None:
    """Resource-limit violations must be rejected before execution."""
    action = make_action(
        max_output_bytes=(
            policy_engine.policy.limits.max_action_output_bytes
            + 1
        ),
    )

    record = safe_executor.execute(action)

    assert record.status == ActionStatus.BLOCKED
    assert subprocess_guard == []


# ---------------------------------------------------------------------
# Profile and privilege restrictions
# ---------------------------------------------------------------------

def test_standalone_policy_does_not_authorize_transitions(
    standalone_policy: InspectionPolicy,
) -> None:
    """Standalone mode must not implicitly permit elevation."""
    assert standalone_policy.profile == (
        OperationalProfile.STANDALONE
    )

    assert (
        standalone_policy.authorization
        .privilege_transitions_allowed
    ) is False


def test_extended_assessment_is_not_automatic_authorization(
    extended_assessment_policy: InspectionPolicy,
) -> None:
    """Selecting extended assessment does not grant transitions."""
    assert extended_assessment_policy.profile == (
        OperationalProfile.EXTENDED
    )

    assert extended_assessment_policy.operation == (
        "assess-privesc"
    )

    assert (
        extended_assessment_policy.authorization
        .privilege_transitions_allowed
    ) is False


def test_extended_collection_does_not_grant_transition_rights(
    extended_collection_policy: InspectionPolicy,
) -> None:
    """Extended collection must not authorize privilege escalation."""
    assert extended_collection_policy.operation == "collect"

    assert (
        extended_collection_policy.authorization
        .privilege_transitions_allowed
    ) is False


def test_root_identity_is_not_inferred_from_profile(
    extended_collection_policy: InspectionPolicy,
    unprivileged_context: PrivilegeContext,
) -> None:
    """A profile selection must not modify process identity."""
    engine = PolicyEngine(extended_collection_policy)

    action = make_action(
        required_privilege_context_id=(
            unprivileged_context.identifier
        ),
    )

    decision = engine.evaluate(
        action,
        privilege_context=unprivileged_context,
    )

    # The read-only action may be permitted, but the context
    # must remain the original unprivileged context.
    assert decision.allowed is True
    assert unprivileged_context.euid == 1000


def test_unregistered_privileged_action_is_denied(
    extended_collection_policy: InspectionPolicy,
    synthetic_root_context: PrivilegeContext,
) -> None:
    """A claimed privileged identity cannot bypass registration."""
    engine = PolicyEngine(extended_collection_policy)

    action = make_action(
        name="privileged_unknown",
        executable="/usr/bin/unknown",
        required_privilege_context_id=(
            synthetic_root_context.identifier
        ),
    )

    assert engine.evaluate(
        action,
        privilege_context=synthetic_root_context,
    ).allowed is False


def test_explicit_authorization_does_not_register_commands(
    resource_limits: ResourceLimits,
) -> None:
    """
    Even explicit authorization cannot approve an unknown command.

    Transition authorization and command registration are
    separate requirements.
    """
    policy = build_default_policy(
        profile=OperationalProfile.EXTENDED,
        operation="assess-privesc",
        limits=resource_limits,
        authorization=Authorization(
            privilege_transitions_allowed=True,
            authorized_transition_names=frozenset(
                {"synthetic-transition"}
            ),
            authorization_source="pytest",
            authorization_reference="synthetic-test",
        ),
    )

    engine = PolicyEngine(policy)

    action = make_action(
        name="synthetic-transition",
        executable="/usr/bin/unknown-transition",
        prerequisite_fact_ids=("verified-prerequisite",),
    )

    decision = engine.evaluate(
        action,
        verified_prerequisite_ids=frozenset(
            {"verified-prerequisite"}
        ),
    )

    assert decision.allowed is False


# ---------------------------------------------------------------------
# Subprocess launch failure handling
# ---------------------------------------------------------------------

def test_missing_executable_is_reported(
    safe_executor: SecureExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing executable must produce a structured failure."""

    def missing_executable(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        raise FileNotFoundError(
            "Synthetic executable is unavailable."
        )

    monkeypatch.setattr(
        subprocess,
        "Popen",
        missing_executable,
    )

    record = safe_executor.execute(make_action())

    assert record.status != ActionStatus.SUCCESS
    assert record.action_id == make_action().identifier
    assert record.failure_category != FailureCategory.NONE


def test_permission_denied_during_launch_is_reported(
    safe_executor: SecureExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Permission errors must not be converted into success."""

    def deny_execution(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        raise PermissionError(
            "Synthetic permission denial."
        )

    monkeypatch.setattr(
        subprocess,
        "Popen",
        deny_execution,
    )

    record = safe_executor.execute(make_action())

    assert record.status != ActionStatus.SUCCESS
    assert record.failure_category != FailureCategory.NONE


def test_launch_uses_shell_free_argument_vector(
    safe_executor: SecureExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The executor must supply an argument vector, not a shell.

    The fake immediately raises FileNotFoundError, preventing
    any actual process from starting.
    """
    captured: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def inspect_launch(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        captured.append((args, kwargs))
        raise FileNotFoundError("Synthetic test stop.")

    # Mock trusted-file precondition to test launch behavior independently.
    monkeypatch.setattr(
        "envsight.executor._trusted_executable_path",
        lambda path: path == "/usr/bin/uname",
    )
    monkeypatch.setattr(
        subprocess,
        "Popen",
        inspect_launch,
    )

    safe_executor.execute(make_action())

    assert len(captured) == 1

    positional, options = captured[0]

    assert positional
    assert isinstance(positional[0], (list, tuple))
    assert positional[0] == [
        "/usr/bin/uname",
        "-r",
    ]
    assert options.get("shell", False) is False
    assert options.get("stdin") == subprocess.DEVNULL


def test_launch_does_not_inherit_unrestricted_environment(
    safe_executor: SecureExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspection subprocesses must use a controlled environment."""
    captured: dict[str, Any] = {}

    def inspect_launch(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        captured.update(kwargs)
        raise FileNotFoundError("Synthetic test stop.")

    # Mock trusted-file precondition to test launch behavior independently.
    monkeypatch.setattr(
        "envsight.executor._trusted_executable_path",
        lambda path: path == "/usr/bin/uname",
    )
    monkeypatch.setattr(
        subprocess,
        "Popen",
        inspect_launch,
    )

    safe_executor.execute(make_action())

    environment = captured.get("env")

    assert isinstance(environment, dict)
    assert "PATH" in environment
    assert "LANG" in environment
    assert "LC_ALL" in environment

    assert "PYTHONPATH" not in environment
    assert "LD_PRELOAD" not in environment


def test_launch_isolates_process_group(
    safe_executor: SecureExecutor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The executor must isolate the child process group."""
    captured: dict[str, Any] = {}

    def inspect_launch(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        captured.update(kwargs)
        raise FileNotFoundError("Synthetic test stop.")

    # Mock trusted-file precondition to test launch behavior independently.
    monkeypatch.setattr(
        "envsight.executor._trusted_executable_path",
        lambda path: path == "/usr/bin/uname",
    )
    monkeypatch.setattr(
        subprocess,
        "Popen",
        inspect_launch,
    )

    safe_executor.execute(make_action())

    assert captured.get("start_new_session") is True


# ---------------------------------------------------------------------
# Output sanitization
# ---------------------------------------------------------------------

def test_output_sanitizer_decodes_utf8() -> None:
    """Valid UTF-8 output must remain readable."""
    result = _sanitize_output(
        "EnvSight synthetic output".encode("utf-8")
    )

    assert "EnvSight synthetic output" in result


def test_output_sanitizer_handles_invalid_utf8() -> None:
    """Invalid bytes must not crash output sanitization."""
    result = _sanitize_output(b"safe\xfftext")

    assert isinstance(result, str)
    assert "safe" in result


def test_output_sanitizer_removes_terminal_escape_effects() -> None:
    """Untrusted output must not retain executable ANSI controls."""
    result = _sanitize_output(
        b"safe\x1b[31mcolored\x1b[0m"
    )

    assert "\x1b" not in result
    assert "safe" in result


@pytest.mark.parametrize(
    "secret",
    [
        b"password=synthetic-secret",
        b"api_key=synthetic-secret",
        b"access_token=synthetic-secret",
        b"Authorization: Bearer synthetic-secret",
    ],
)
def test_output_sanitizer_redacts_common_secrets(
    secret: bytes,
) -> None:
    """Common credential patterns must not expose their values."""
    result = _sanitize_output(secret)

    assert "synthetic-secret" not in result


def test_output_sanitizer_does_not_execute_content() -> None:
    """Command-like text must remain inert output data."""
    result = _sanitize_output(
        b"$(echo synthetic) ; echo harmless"
    )

    assert isinstance(result, str)
    assert "synthetic" in result


# ---------------------------------------------------------------------
# Attempt accounting
# ---------------------------------------------------------------------

def test_repeated_rejected_actions_never_launch(
    safe_executor: SecureExecutor,
    subprocess_guard: list[dict[str, Any]],
) -> None:
    """Repeated invalid requests cannot force subprocess creation."""
    action = make_action(
        name="not-registered",
        executable="/usr/bin/not-registered",
    )

    for _ in range(5):
        record = safe_executor.execute(action)
        assert record.status == ActionStatus.BLOCKED

    assert subprocess_guard == []


def test_executor_action_budget_is_bounded(
    resource_limits: ResourceLimits,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A small action budget must prevent unlimited launch attempts.

    The mocked process fails at launch, but the executor still
    accounts for accepted execution attempts.
    """
    limited = replace(
        resource_limits,
        max_actions_per_run=2,
    )

    policy = build_default_policy(
        profile=OperationalProfile.STANDALONE,
        operation="standalone",
        limits=limited,
    )

    executor = SecureExecutor(
        PolicyEngine(policy)
    )

    launches: list[int] = []

    def stop_launch(
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        launches.append(1)
        raise FileNotFoundError(
            "Synthetic process launch failure."
        )

    monkeypatch.setattr(
        subprocess,
        "Popen",
        stop_launch,
    )

    records = [
        executor.execute(
            make_action(
                name="kernel",
                arguments=("-r",),
            )
        )
        for _ in range(4)
    ]

    assert len(launches) <= 2
    assert records[-1].status == ActionStatus.BLOCKED


# ---------------------------------------------------------------------
# Filesystem policy boundaries
# ---------------------------------------------------------------------

def test_path_inside_approved_root_is_allowed(
    isolated_workspace: Path,
) -> None:
    """A contained path must pass read-root containment checks."""
    candidate = isolated_workspace / "safe.txt"

    assert is_path_within_roots(
        candidate,
        (str(isolated_workspace),),
    ) is True


def test_path_outside_approved_root_is_denied(
    isolated_workspace: Path,
    tmp_path: Path,
) -> None:
    """An unrelated sibling path must not be considered contained."""
    outside = tmp_path / "outside.txt"

    assert is_path_within_roots(
        outside,
        (str(isolated_workspace),),
    ) is False


def test_parent_directory_escape_is_denied(
    isolated_workspace: Path,
) -> None:
    """Parent traversal cannot escape an approved root."""
    escaped = (
        isolated_workspace
        / ".."
        / "outside.txt"
    )

    assert is_path_within_roots(
        escaped,
        (str(isolated_workspace),),
    ) is False


def test_similar_prefix_is_not_containment(
    isolated_workspace: Path,
) -> None:
    """
    A path sharing a string prefix is not necessarily contained.

    For example, /approved-other must not match /approved.
    """
    sibling = isolated_workspace.with_name(
        isolated_workspace.name + "-other"
    )

    assert is_path_within_roots(
        sibling,
        (str(isolated_workspace),),
    ) is False


def test_symlink_escape_is_denied(
    isolated_workspace: Path,
    tmp_path: Path,
) -> None:
    """Resolved symlinks must not escape an approved read root."""
    outside = tmp_path / "outside"
    outside.mkdir()

    link = isolated_workspace / "outside-link"

    try:
        link.symlink_to(
            outside,
            target_is_directory=True,
        )
    except (OSError, NotImplementedError):
        pytest.skip(
            "Directory symlinks are unavailable on this platform."
        )

    candidate = link / "sample.txt"

    assert is_path_within_roots(
        candidate,
        (str(isolated_workspace),),
        resolve_symlinks=True,
    ) is False


def test_read_root_policy_does_not_authorize_execution(
    standalone_policy: InspectionPolicy,
) -> None:
    """
    Permission to read a directory is not permission to
    execute arbitrary programs stored within it.
    """
    engine = PolicyEngine(standalone_policy)

    root = Path(
        standalone_policy.allowed_read_roots[0]
    )

    action = make_action(
        name="custom_binary",
        executable=str(root / "custom-binary"),
        arguments=(),
    )

    assert engine.evaluate(action).allowed is False
# ---------------------------------------------------------------------
# Privilege coordinator and policy integration regressions
# ---------------------------------------------------------------------


def _transition_test_setup(monkeypatch: pytest.MonkeyPatch):
    """Build an authorized transition with a simulated execution backend."""
    from envsight.privileges import PrivilegeCoordinator
    from envsight.models import ExecutionRecord
    from envsight import privileges

    action = make_action(
        name="synthetic-transition",
        executable="/usr/bin/synthetic-transition",
        arguments=(),
        prerequisite_fact_ids=("verified-prerequisite",),
    )
    policy = build_default_policy(
        profile=OperationalProfile.EXTENDED,
        operation="assess-privesc",
        authorization=Authorization(
            privilege_transitions_allowed=True,
            authorized_transition_names=frozenset({"synthetic-transition"}),
            authorization_source="pytest",
            authorization_reference="synthetic-authorization",
        ),
    )
    registered = RegisteredAction(
        name="synthetic-transition",
        executable="/usr/bin/synthetic-transition",
        action_class=ActionClass.PRIVILEGE_TRANSITION,
        allowed_argument_sets=((),),
        allowed_profiles=(OperationalProfile.EXTENDED,),
    )
    engine = PolicyEngine(policy, actions=(registered,))
    context = PrivilegeContext(
        identifier="synthetic-source-context",
        uid=1000, euid=1000, gid=1000, egid=1000,
        verification_method="kernel_process_identity", verified=True,
    )
    monkeypatch.setattr(privileges, "current_process_matches", lambda _: True)

    class SimulatedExecutor:
        def __init__(self):
            self.actions = []

        def execute(self, requested, **kwargs):
            self.actions.append(requested)
            return ExecutionRecord(
                identifier="synthetic-execution",
                action_id=requested.identifier,
                status=ActionStatus.FAILED,
                privilege_context_id=context.identifier,
                reason="Synthetic execution failure; no command was run.",
            )

    executor = SimulatedExecutor()
    coordinator = PrivilegeCoordinator(
        policy_engine=engine,
        executor=executor,
        source_context=context,
    )
    return coordinator, executor, action


def test_coordinator_accepts_registered_transition_without_attribute_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registered transition lookup must not confuse names with records."""
    from envsight.privileges import TransitionState

    coordinator, executor, action = _transition_test_setup(monkeypatch)
    result = coordinator.attempt(
        action,
        verified_prerequisite_ids=frozenset({"verified-prerequisite"}),
    )
    assert result.state == TransitionState.FAILED
    assert executor.actions == [action]
    assert coordinator.statistics().attempted == 1


def test_coordinator_does_not_attempt_unverified_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transition registration cannot replace verified prerequisites."""
    from envsight.privileges import TransitionState

    coordinator, executor, action = _transition_test_setup(monkeypatch)
    result = coordinator.attempt(action)
    assert result.state == TransitionState.BLOCKED
    assert executor.actions == []


def test_coordinator_does_not_retry_failed_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed transition is recorded once and never automatically retried."""
    from envsight.privileges import TransitionState

    coordinator, executor, action = _transition_test_setup(monkeypatch)
    prerequisites = frozenset({"verified-prerequisite"})
    first = coordinator.attempt(action, verified_prerequisite_ids=prerequisites)
    second = coordinator.attempt(action, verified_prerequisite_ids=prerequisites)
    assert first.state == TransitionState.FAILED
    assert second == first
    assert len(executor.actions) == 1

# ---------------------------------------------------------------------
# Executor process-identity boundary regressions
# ---------------------------------------------------------------------


def _synthetic_kernel_context(**changes: Any) -> PrivilegeContext:
    """Identity fixture independent of the machine running GitHub Actions."""
    context = PrivilegeContext(
        identifier="synthetic-kernel-identity",
        uid=1000,
        euid=1000,
        gid=1000,
        egid=1000,
        groups=(10, 20),
        verified=True,
        verification_method="kernel_process_identity",
    )
    return replace(context, **changes)


def _mock_process_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use deterministic synthetic OS identity instead of CI runner identity."""
    from envsight import executor as executor_module

    monkeypatch.setattr(executor_module.os, "getuid", lambda: 1000)
    monkeypatch.setattr(executor_module.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(executor_module.os, "getgid", lambda: 1000)
    monkeypatch.setattr(executor_module.os, "getegid", lambda: 1000)
    monkeypatch.setattr(executor_module.os, "getgroups", lambda: [20, 10])


@pytest.mark.parametrize(
    ("changes"),
    [
        {"verified": False},
        {"verification_method": "synthetic_test"},
        {"uid": 1001},
        {"euid": 1001},
        {"gid": 1001},
        {"egid": 1001},
        {"groups": (10, 30)},
    ],
    ids=[
        "unverified", "unsupported-verification", "uid", "euid",
        "gid", "egid", "supplementary-groups",
    ],
)
def test_executor_rejects_untrusted_or_mismatched_process_identity(
    safe_executor: SecureExecutor,
    safe_action: InspectionAction,
    subprocess_guard: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, Any],
) -> None:
    """Even policy-approved read-only actions cannot use a false identity."""
    _mock_process_identity(monkeypatch)
    context = _synthetic_kernel_context(**changes)

    record = safe_executor.execute(safe_action, privilege_context=context)

    assert record.status == ActionStatus.BLOCKED
    assert record.failure_category == FailureCategory.POLICY_RESTRICTED
    assert record.privilege_context_id == context.identifier
    assert subprocess_guard == []
    assert safe_executor.attempted_actions == 0


def test_executor_matching_kernel_identity_reaches_mocked_launch(
    safe_executor: SecureExecutor,
    safe_action: InspectionAction,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid context passes both checks; the fake prevents execution."""
    _mock_process_identity(monkeypatch)
    attempts: list[list[str]] = []

    def synthetic_launch(argv: list[str], **kwargs: Any) -> Any:
        attempts.append(argv)
        raise FileNotFoundError("Synthetic launch interception.")

    # Mock trusted-file precondition to test launch behavior independently.
    monkeypatch.setattr(
        "envsight.executor._trusted_executable_path",
        lambda path: path == "/usr/bin/uname",
    )
    monkeypatch.setattr(subprocess, "Popen", synthetic_launch)
    context = _synthetic_kernel_context()

    record = safe_executor.execute(safe_action, privilege_context=context)

    assert attempts == [["/usr/bin/uname", "-r"]]
    assert record.status == ActionStatus.FAILED
    assert record.failure_category == FailureCategory.EXECUTABLE_MISSING
    assert safe_executor.attempted_actions == 1


def test_executor_rechecks_identity_after_budget_reservation(
    safe_executor: SecureExecutor,
    safe_action: InspectionAction,
    subprocess_guard: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An identity change between checks must block subprocess creation."""
    _mock_process_identity(monkeypatch)
    from envsight import executor as executor_module

    calls = 0

    def changing_uid() -> int:
        nonlocal calls
        calls += 1
        return 1000 if calls == 1 else 1001

    monkeypatch.setattr(executor_module.os, "getuid", changing_uid)
    context = _synthetic_kernel_context()

    record = safe_executor.execute(safe_action, privilege_context=context)

    assert calls >= 2
    assert record.status == ActionStatus.BLOCKED
    assert record.failure_category == FailureCategory.POLICY_RESTRICTED
    assert subprocess_guard == []
    assert safe_executor.attempted_actions == 1


def test_executor_rejects_unavailable_identity_api(
    safe_executor: SecureExecutor,
    safe_action: InspectionAction,
    subprocess_guard: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An OS identity lookup error must fail closed without a subprocess."""
    _mock_process_identity(monkeypatch)
    from envsight import executor as executor_module

    def unavailable_groups() -> list[int]:
        raise OSError("Synthetic identity lookup failure")

    monkeypatch.setattr(executor_module.os, "getgroups", unavailable_groups)
    record = safe_executor.execute(
        safe_action, privilege_context=_synthetic_kernel_context()
    )

    assert record.status == ActionStatus.BLOCKED
    assert record.failure_category == FailureCategory.POLICY_RESTRICTED
    assert subprocess_guard == []
