"""Security regression tests for the EnvSight sudo process factory.

Validate the exact, non-executing sudo launch specification.

Security properties:

- Only a concrete SudoExecutionCommand is accepted.
- The trusted sudo root transition method is required.
- The target UID and username must identify root.
- The prepared helper command must match sudo approval exactly.
- The final sudo argv must not be modified or extended.
- Executable paths must be canonical and absolute.
- Argument collections must be immutable tuples.
- Embedded NUL characters are rejected.
- Subprocess settings are fixed and noninteractive.
- The launch specification is immutable.
- Invalid execution commands are rejected at the appropriate boundary.
- No subprocess is created during specification construction.
- Calling launch() always fails closed.
- No successful root transition is claimed.

These tests do not invoke sudo, launch a helper, change credentials,
or require elevated permissions.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import pytest

from envsight.sudo_command_authorization import (
    ExactSudoCommand,
    TRUSTED_SUDO_METHOD_ID,
)
from envsight.sudo_execution_command import (
    SUDO_EXECUTION_ARGUMENTS,
    SudoExecutionCommand,
    SudoExecutionCommandError,
)
from envsight.sudo_process_factory import (
    SudoProcessFactory,
    SudoProcessFactoryError,
    SudoProcessFactoryState,
    build_sudo_process_launch_spec,
)


_SUDO = "/usr/bin/sudo"
_HELPER = "/usr/bin/python3"
_SOCKET = "/tmp/envsight-test-session/peer.sock"

_PREPARED_COMMAND = (
    _HELPER,
    "-m",
    "envsight.child_helper",
    "--envsight-parent-pid",
    "12345",
    "--envsight-session-socket",
    _SOCKET,
)


def _command(
    prepared_command: tuple[str, ...] = _PREPARED_COMMAND,
) -> SudoExecutionCommand:
    """Construct synthetic exact-command evidence.

    This fixture does not establish sudo policy authorization.
    No executable is inspected or invoked.
    """

    return SudoExecutionCommand(
        sudo_executable=_SUDO,
        target_command=ExactSudoCommand(
            executable=prepared_command[0],
            arguments=prepared_command[1:],
        ),
    )


def _spec():
    """Return a valid non-executing launch specification."""

    return build_sudo_process_launch_spec(
        _command(),
        _PREPARED_COMMAND,
    )


def test_builds_exact_sudo_launch_specification() -> None:
    """The final argv must preserve the approved command exactly."""

    spec = _spec()

    assert spec.state == SudoProcessFactoryState.PREPARED
    assert spec.prepared

    assert spec.argv == (
        _SUDO,
        *SUDO_EXECUTION_ARGUMENTS,
        *_PREPARED_COMMAND,
    )

    assert spec.method_id == TRUSTED_SUDO_METHOD_ID
    assert not spec.root_transition_verified


def test_launch_configuration_is_fixed_and_noninteractive() -> None:
    """The specification must not inherit unsafe launch defaults."""

    spec = _spec()

    assert spec.cwd == "/"

    assert spec.environment == (
        ("LANG", "C"),
        ("LC_ALL", "C"),
        ("PATH", "/usr/sbin:/usr/bin:/sbin:/bin"),
    )

    assert spec.shell is False
    assert spec.close_fds is True
    assert spec.start_new_session is True

    assert spec.stdin_devnull is True
    assert spec.stdout_devnull is True
    assert spec.stderr_devnull is True


def test_specification_is_immutable() -> None:
    """Callers cannot modify an existing approved specification."""

    spec = _spec()

    with pytest.raises(FrozenInstanceError):
        spec.argv = ("/bin/sh",)

    with pytest.raises(FrozenInstanceError):
        spec.shell = True

    with pytest.raises(FrozenInstanceError):
        spec.environment = (("PATH", "/tmp"),)


def test_factory_preserves_exact_specification() -> None:
    """The factory must expose the validated specification."""

    command = _command()

    factory = SudoProcessFactory(
        command,
        _PREPARED_COMMAND,
    )

    spec = factory.specification

    assert spec.prepared
    assert spec.argv == command.argv

    assert not factory.root_transition_verified
    assert not spec.root_transition_verified


def test_specification_construction_never_launches_process() -> None:
    """Structural validation must not invoke subprocess.Popen."""

    with patch(
        "subprocess.Popen",
        side_effect=AssertionError(
            "Specification construction launched a process."
        ),
    ):
        spec = _spec()

        factory = SudoProcessFactory(
            _command(),
            _PREPARED_COMMAND,
        )

    assert spec.prepared
    assert factory.specification.prepared


@pytest.mark.parametrize(
    "invalid_command",
    [
        None,
        object(),
        "/usr/bin/sudo",
        (),
        {},
        True,
    ],
)
def test_rejects_non_execution_command_objects(
    invalid_command: object,
) -> None:
    """Arbitrary objects cannot replace typed execution evidence."""

    with pytest.raises(TypeError):
        build_sudo_process_launch_spec(
            invalid_command,
            _PREPARED_COMMAND,
        )


@pytest.mark.parametrize(
    "prepared_command",
    [
        None,
        [],
        {},
        "",
        "/usr/bin/python3",
        True,
        123,
        ("/usr/bin/python3", None),
        ("/usr/bin/python3", 123),
        ("/usr/bin/python3", True),
        ("/usr/bin/python3", "bad\x00argument"),
        (),
    ],
)
def test_rejects_invalid_prepared_command_structure(
    prepared_command: object,
) -> None:
    """Prepared argv must be a nonempty tuple of safe strings."""

    with pytest.raises(SudoProcessFactoryError):
        build_sudo_process_launch_spec(
            _command(),
            prepared_command,
        )


@pytest.mark.parametrize(
    "prepared_command",
    [
        (
            "/usr/bin/python3",
            "-m",
            "envsight.child_helper",
        ),
        (
            "/usr/bin/python3",
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            "99999",
            "--envsight-session-socket",
            _SOCKET,
        ),
        (
            "/usr/bin/python3",
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            "12345",
            "--envsight-session-socket",
            "/tmp/other.sock",
        ),
        (
            "/usr/bin/python3",
            "-m",
            "envsight.child_helper",
            "--envsight-parent-pid",
            "12345",
            "--envsight-session-socket",
            _SOCKET,
            "--unexpected",
        ),
        (
            "/usr/bin/python3",
            "-m",
            "envsight.child_helper",
            "--envsight-session-socket",
            _SOCKET,
            "--envsight-parent-pid",
            "12345",
        ),
    ],
)
def test_rejects_prepared_command_mismatch(
    prepared_command: tuple[str, ...],
) -> None:
    """Even small argv differences invalidate the approved command."""

    with pytest.raises(
        SudoProcessFactoryError,
        match="differs from sudo approval",
    ):
        build_sudo_process_launch_spec(
            _command(),
            prepared_command,
        )


@pytest.mark.parametrize(
    "sudo_executable",
    [
        "sudo",
        "./sudo",
        "../sudo",
        "",
    ],
)
def test_rejects_nonabsolute_sudo_executable_at_construction(
    sudo_executable: str,
) -> None:
    """Nonabsolute sudo paths fail at execution-command construction."""

    with pytest.raises(SudoExecutionCommandError):
        replace(
            _command(),
            sudo_executable=sudo_executable,
        )


@pytest.mark.parametrize(
    "sudo_executable",
    [
        "/usr/bin/../bin/sudo",
        "/usr//bin/sudo",
        "/usr/bin/sudo\x00unexpected",
    ],
)
def test_rejects_unsafe_absolute_sudo_executable_at_factory(
    sudo_executable: str,
) -> None:
    """Absolute but unsafe sudo paths must fail before launch.

    The execution-command constructor currently checks that the
    path is absolute. The process factory applies stricter canonical
    path and embedded-NUL validation.

    The factory must never return a prepared specification for
    these invalid executable paths.
    """

    command = replace(
        _command(),
        sudo_executable=sudo_executable,
    )

    with pytest.raises(
        SudoProcessFactoryError,
        match="sudo executable path",
    ):
        build_sudo_process_launch_spec(
            command,
            _PREPARED_COMMAND,
        )


@pytest.mark.parametrize(
    "target_uid,target_user,method_id",
    [
        (1000, "root", TRUSTED_SUDO_METHOD_ID),
        (-1, "root", TRUSTED_SUDO_METHOD_ID),
        (True, "root", TRUSTED_SUDO_METHOD_ID),
        (0, "nobody", TRUSTED_SUDO_METHOD_ID),
        (0, "", TRUSTED_SUDO_METHOD_ID),
        (0, "root", "transition.other"),
    ],
)
def test_rejects_untrusted_transition_identity(
    target_uid: object,
    target_user: str,
    method_id: str,
) -> None:
    """Reject untrusted root-transition identities at construction.

    SudoExecutionCommand validates the registered transition
    method, target UID, and target username.

    Invalid execution commands must never reach the process factory.
    """

    with pytest.raises(SudoExecutionCommandError):
        replace(
            _command(),
            target_uid=target_uid,
            target_user=target_user,
            method_id=method_id,
        )


@pytest.mark.parametrize(
    "invalid_executable",
    [
        "python3",
        "./python3",
        "../python3",
        "/usr/bin/../bin/python3",
        "/usr//bin/python3",
        "",
        "/usr/bin/python3\x00unexpected",
    ],
)
def test_rejects_invalid_prepared_executable(
    invalid_executable: str,
) -> None:
    """The independently supplied prepared executable must be safe."""

    prepared = (
        invalid_executable,
        *_PREPARED_COMMAND[1:],
    )

    with pytest.raises(SudoProcessFactoryError):
        build_sudo_process_launch_spec(
            _command(),
            prepared,
        )


def test_factory_launch_always_fails_closed() -> None:
    """A prepared specification must not enable privileged execution."""

    factory = SudoProcessFactory(
        _command(),
        _PREPARED_COMMAND,
    )

    with patch(
        "subprocess.Popen",
        side_effect=AssertionError(
            "Disabled sudo factory attempted execution."
        ),
    ) as popen:
        with pytest.raises(
            SudoProcessFactoryError,
            match="disabled",
        ):
            factory.launch()

    popen.assert_not_called()

    assert factory.specification.prepared
    assert not factory.root_transition_verified


def test_disabled_launch_remains_disabled_on_repeated_calls() -> None:
    """Repeated launch attempts cannot bypass the disabled boundary."""

    factory = SudoProcessFactory(
        _command(),
        _PREPARED_COMMAND,
    )

    for _ in range(2):
        with pytest.raises(
            SudoProcessFactoryError,
            match="disabled",
        ):
            factory.launch()

    assert not factory.root_transition_verified


def test_launch_specification_never_claims_root_identity() -> None:
    """A valid argv is not proof of a successful sudo transition."""

    command = _command()
    spec = build_sudo_process_launch_spec(
        command,
        _PREPARED_COMMAND,
    )

    factory = SudoProcessFactory(
        command,
        _PREPARED_COMMAND,
    )

    assert spec.prepared
    assert not spec.root_transition_verified
    assert not factory.root_transition_verified
    assert not command.root_transition_verified
