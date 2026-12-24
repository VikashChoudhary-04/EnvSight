
"""
EnvSight — Command-Line Interface Tests.

Tests for:

- Default standalone execution.
- Extended privilege assessment.
- Extended evidence collection.
- Quiet-mode propagation.
- Custom report destinations.
- Unsupported argument combinations.
- Mutually exclusive extended operations.
- Help and version output.
- Analysis return codes.
- Unexpected analysis failures.
- Keyboard interruption.
- Module entry-point behavior.

Security boundaries:

- Never perform real Linux evidence collection.
- Never execute privileged commands.
- Never attempt privilege escalation.
- Never create production report files.
- Never depend on the host's identity or configuration.
- Never require network access.

The analysis runner is replaced with a controlled test
double. Tests verify CLI behavior and orchestration
arguments, not the underlying security collectors.

Full pipeline behavior belongs in integration tests.
"""

from __future__ import annotations

import runpy

from dataclasses import dataclass, field
from typing import Any

import pytest

from envsight import __version__
from envsight import cli
from envsight.models import OperationalProfile


@dataclass
class FakeAnalysisRunner:
    """
    Record analysis requests without running the real engine.

    The return code can be configured to simulate successful
    and unsuccessful analysis outcomes.
    """

    return_code: int = 0
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __call__(
        self,
        *,
        profile: OperationalProfile,
        operation: str,
        output_directory: str,
        quiet: bool,
    ) -> int:
        """Capture the requested execution configuration."""
        self.calls.append(
            {
                "profile": profile,
                "operation": operation,
                "output_directory": output_directory,
                "quiet": quiet,
            }
        )

        return self.return_code


@pytest.fixture
def fake_analysis_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> FakeAnalysisRunner:
    """
    Replace the actual analysis pipeline with a safe fake.

    No collector, executor, or report writer is invoked.
    """
    runner = FakeAnalysisRunner()

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        runner,
    )

    return runner


@pytest.mark.parametrize(
    ("arguments", "expected_profile", "expected_operation"),
    [
        (
            [],
            OperationalProfile.STANDALONE,
            "standalone",
        ),
        (
            ["--profile", "standalone"],
            OperationalProfile.STANDALONE,
            "standalone",
        ),
        (
            ["--profile", "extended", "--assess-privesc"],
            OperationalProfile.EXTENDED,
            "assess-privesc",
        ),
        (
            ["--profile", "extended", "--collect"],
            OperationalProfile.EXTENDED,
            "collect",
        ),
    ],
)
def test_supported_execution_modes(
    fake_analysis_runner: FakeAnalysisRunner,
    arguments: list[str],
    expected_profile: OperationalProfile,
    expected_operation: str,
) -> None:
    """Every supported command must select the correct mode."""
    result = cli.main(arguments)

    assert result == 0
    assert len(fake_analysis_runner.calls) == 1

    call = fake_analysis_runner.calls[0]

    assert call["profile"] == expected_profile
    assert call["operation"] == expected_operation
    assert call["output_directory"] == "reports"
    assert call["quiet"] is False


@pytest.mark.parametrize(
    "arguments",
    [
        ["--quiet"],
        ["--profile", "standalone", "--quiet"],
        [
            "--profile",
            "extended",
            "--assess-privesc",
            "--quiet",
        ],
        [
            "--profile",
            "extended",
            "--collect",
            "--quiet",
        ],
    ],
)
def test_quiet_mode_is_forwarded(
    fake_analysis_runner: FakeAnalysisRunner,
    arguments: list[str],
) -> None:
    """
    Quiet mode must be forwarded without changing the operation.

    These tests verify CLI configuration. Terminal output
    suppression is tested separately in terminal tests.
    """
    assert cli.main(arguments) == 0

    assert len(fake_analysis_runner.calls) == 1
    assert fake_analysis_runner.calls[0]["quiet"] is True


def test_custom_output_directory_is_forwarded(
    fake_analysis_runner: FakeAnalysisRunner,
    tmp_path,
) -> None:
    """A custom report root must reach the analysis runner."""
    output_directory = tmp_path / "custom-reports"

    result = cli.main(
        [
            "--output",
            str(output_directory),
        ]
    )

    assert result == 0
    assert fake_analysis_runner.calls[0][
        "output_directory"
    ] == str(output_directory)

    # The fake runner does not create reports or directories.
    assert not output_directory.exists()


def test_extended_assessment_with_custom_output_and_quiet(
    fake_analysis_runner: FakeAnalysisRunner,
    tmp_path,
) -> None:
    """Multiple valid options must be preserved together."""
    destination = tmp_path / "assessment-reports"

    result = cli.main(
        [
            "--profile",
            "extended",
            "--assess-privesc",
            "--quiet",
            "--output",
            str(destination),
        ]
    )

    assert result == 0

    assert fake_analysis_runner.calls == [
        {
            "profile": OperationalProfile.EXTENDED,
            "operation": "assess-privesc",
            "output_directory": str(destination),
            "quiet": True,
        }
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--profile", "extended"],
        ["--assess-privesc"],
        ["--collect"],
        [
            "--profile",
            "standalone",
            "--assess-privesc",
        ],
        [
            "--profile",
            "standalone",
            "--collect",
        ],
        [
            "--profile",
            "extended",
            "--assess-privesc",
            "--collect",
        ],
        ["--profile", "unknown"],
        ["--profile"],
        ["--output"],
        ["--nonexistent-option"],
    ],
)
def test_invalid_arguments_are_rejected(
    fake_analysis_runner: FakeAnalysisRunner,
    arguments: list[str],
) -> None:
    """
    Invalid commands must fail before analysis begins.

    argparse uses exit code 2 for argument validation errors.
    """
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)

    assert error.value.code == 2
    assert fake_analysis_runner.calls == []


def test_extended_profile_requires_explicit_operation(
    fake_analysis_runner: FakeAnalysisRunner,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Bare extended mode must not silently select an operation."""
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "--profile",
                "extended",
            ]
        )

    captured = capsys.readouterr()

    assert error.value.code == 2
    assert "--assess-privesc" in captured.err
    assert "--collect" in captured.err
    assert fake_analysis_runner.calls == []


def test_standalone_rejects_privilege_assessment(
    fake_analysis_runner: FakeAnalysisRunner,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Privilege assessment must require the extended profile."""
    with pytest.raises(SystemExit) as error:
        cli.main(["--assess-privesc"])

    captured = capsys.readouterr()

    assert error.value.code == 2
    assert "--profile extended" in captured.err
    assert fake_analysis_runner.calls == []


def test_mutually_exclusive_operations(
    fake_analysis_runner: FakeAnalysisRunner,
) -> None:
    """Extended assessment and collection cannot be selected together."""
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "--profile",
                "extended",
                "--assess-privesc",
                "--collect",
            ]
        )

    assert error.value.code == 2
    assert fake_analysis_runner.calls == []


def test_help_describes_supported_options(
    fake_analysis_runner: FakeAnalysisRunner,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Help output must expose the public CLI interface."""
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])

    captured = capsys.readouterr()

    assert error.value.code == 0

    for option in (
        "--profile",
        "--assess-privesc",
        "--collect",
        "--quiet",
        "--output",
        "--version",
    ):
        assert option in captured.out

    assert fake_analysis_runner.calls == []


def test_version_reports_package_version(
    fake_analysis_runner: FakeAnalysisRunner,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI version must match the package version."""
    with pytest.raises(SystemExit) as error:
        cli.main(["--version"])

    captured = capsys.readouterr()

    assert error.value.code == 0
    assert f"EnvSight {__version__}" in captured.out
    assert fake_analysis_runner.calls == []


def test_successful_analysis_returns_zero(
    fake_analysis_runner: FakeAnalysisRunner,
) -> None:
    """A successful runner result must be returned unchanged."""
    fake_analysis_runner.return_code = 0

    assert cli.main([]) == 0
    assert len(fake_analysis_runner.calls) == 1


def test_failed_analysis_returns_nonzero(
    fake_analysis_runner: FakeAnalysisRunner,
) -> None:
    """A failed runner result must propagate to the CLI caller."""
    fake_analysis_runner.return_code = 1

    assert cli.main([]) == 1
    assert len(fake_analysis_runner.calls) == 1


def test_unexpected_analysis_exception_is_handled(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    Unexpected failures must not disclose raw exception details.

    The test injects a synthetic sensitive-looking error and
    verifies that the CLI displays only its generic message.
    """

    def fail_analysis(**kwargs: Any) -> int:
        raise RuntimeError(
            "password=synthetic-secret-should-not-appear"
        )

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        fail_analysis,
    )

    result = cli.main([])
    captured = capsys.readouterr()

    assert result == 1
    assert "unexpected error" in captured.err.lower()
    assert "synthetic-secret-should-not-appear" not in (
        captured.out + captured.err
    )


def test_quiet_mode_suppresses_unexpected_error_ui(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    Quiet mode must suppress EnvSight's own error presentation.

    A nonzero return code still communicates failure to
    automation and other calling processes.
    """

    def fail_analysis(**kwargs: Any) -> int:
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        fail_analysis,
    )

    result = cli.main(["--quiet"])
    captured = capsys.readouterr()

    assert result == 1
    assert captured.out == ""
    assert captured.err == ""


def test_keyboard_interrupt_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """User interruption must propagate instead of being hidden."""

    def interrupt_analysis(**kwargs: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        interrupt_analysis,
    )

    with pytest.raises(KeyboardInterrupt):
        cli.main([])


def test_system_exit_is_not_swallowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit process termination must not be converted to success."""

    def exit_analysis(**kwargs: Any) -> int:
        raise SystemExit(7)

    monkeypatch.setattr(
        cli,
        "_run_analysis",
        exit_analysis,
    )

    with pytest.raises(SystemExit) as error:
        cli.main([])

    assert error.value.code == 7


def test_parser_has_expected_program_name() -> None:
    """The parser must identify the public EnvSight command."""
    parser = cli.build_parser()

    assert parser.prog == "envsight"


def test_parser_defaults_are_safe() -> None:
    """Default arguments must select ordinary standalone analysis."""
    parser = cli.build_parser()
    arguments = parser.parse_args([])

    assert arguments.profile == "standalone"
    assert arguments.assess_privesc is False
    assert arguments.collect is False
    assert arguments.quiet is False
    assert arguments.output == "reports"


def test_parser_does_not_offer_implicit_elevation() -> None:
    """
    The public CLI must not expose an unrestricted elevation flag.

    Authorized privilege transitions require a separate,
    explicitly reviewed policy and verification mechanism.
    """
    help_text = cli.build_parser().format_help()

    assert "--force-root" not in help_text
    assert "--bypass-policy" not in help_text
    assert "--disable-verification" not in help_text


def test_main_accepts_explicit_argument_sequence(
    fake_analysis_runner: FakeAnalysisRunner,
) -> None:
    """The CLI must accept a caller-provided argument sequence."""
    arguments = (
        "--profile",
        "extended",
        "--collect",
        "--quiet",
    )

    result = cli.main(arguments)

    assert result == 0
    assert fake_analysis_runner.calls[0][
        "operation"
    ] == "collect"


def test_main_does_not_mutate_argument_list(
    fake_analysis_runner: FakeAnalysisRunner,
) -> None:
    """Argument parsing must not modify caller-owned input."""
    arguments = [
        "--profile",
        "extended",
        "--collect",
    ]

    original = list(arguments)

    assert cli.main(arguments) == 0
    assert arguments == original


def test_repeated_calls_do_not_reuse_argument_state(
    fake_analysis_runner: FakeAnalysisRunner,
) -> None:
    """
    Each invocation must independently resolve its options.

    A previous extended invocation must not change the
    default profile of the next invocation.
    """
    assert cli.main(
        [
            "--profile",
            "extended",
            "--collect",
        ]
    ) == 0

    assert cli.main([]) == 0

    assert fake_analysis_runner.calls[0][
        "profile"
    ] == OperationalProfile.EXTENDED

    assert fake_analysis_runner.calls[1][
        "profile"
    ] == OperationalProfile.STANDALONE


def test_module_entry_point_delegates_to_main(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The package entry point must call cli.main and propagate
    its return code.

    This tests envsight.__main__.run directly rather than
    executing a subprocess or running actual collection.
    """
    from envsight import __main__ as entry_point

    calls: list[str] = []

    def fake_main() -> int:
        calls.append("main")
        return 0

    monkeypatch.setattr(
        entry_point,
        "main",
        fake_main,
    )

    with pytest.raises(SystemExit) as error:
        entry_point.run()

    assert error.value.code == 0
    assert calls == ["main"]


def test_module_entry_point_propagates_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The package entry point must preserve a nonzero exit code."""
    from envsight import __main__ as entry_point

    monkeypatch.setattr(
        entry_point,
        "main",
        lambda: 1,
    )

    with pytest.raises(SystemExit) as error:
        entry_point.run()

    assert error.value.code == 1
