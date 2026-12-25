"""EnvSight CLI regression tests: parsing, safety, and child-workflow reporting.

No test runs collectors, launches child processes, elevates privileges, or writes
production reports. Pipeline entry points are replaced with test doubles.
"""
from __future__ import annotations

import runpy
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from envsight import __version__, cli
from envsight.models import OperationalProfile


@dataclass
class FakeAnalysisRunner:
    return_code: int = 0
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, *, profile: OperationalProfile, operation: str,
                 output_directory: str, quiet: bool) -> int:
        self.calls.append(dict(profile=profile, operation=operation,
                               output_directory=output_directory, quiet=quiet))
        return self.return_code


@pytest.fixture
def fake_analysis_runner(monkeypatch: pytest.MonkeyPatch) -> FakeAnalysisRunner:
    runner = FakeAnalysisRunner()
    monkeypatch.setattr(cli, "_run_analysis", runner)
    return runner


@pytest.mark.parametrize("arguments,expected_profile,expected_operation", [
    ([], OperationalProfile.STANDALONE, "standalone"),
    (["--profile", "standalone"], OperationalProfile.STANDALONE, "standalone"),
    (["--profile", "extended", "--assess-privesc"], OperationalProfile.EXTENDED, "assess-privesc"),
    (["--profile", "extended", "--collect"], OperationalProfile.EXTENDED, "collect"),
])
def test_supported_execution_modes(fake_analysis_runner, arguments, expected_profile, expected_operation):
    assert cli.main(arguments) == 0
    assert fake_analysis_runner.calls == [dict(profile=expected_profile,
        operation=expected_operation, output_directory="reports", quiet=False)]


@pytest.mark.parametrize("arguments", [
    ["--quiet"], ["--profile", "standalone", "--quiet"],
    ["--profile", "extended", "--assess-privesc", "--quiet"],
    ["--profile", "extended", "--collect", "--quiet"],
])
def test_quiet_mode_is_forwarded(fake_analysis_runner, arguments):
    assert cli.main(arguments) == 0
    assert fake_analysis_runner.calls[0]["quiet"] is True


def test_custom_output_directory_is_forwarded(fake_analysis_runner, tmp_path):
    destination = tmp_path / "custom-reports"
    assert cli.main(["--output", str(destination)]) == 0
    assert fake_analysis_runner.calls[0]["output_directory"] == str(destination)
    assert not destination.exists()


def test_extended_assessment_with_custom_output_and_quiet(fake_analysis_runner, tmp_path):
    destination = tmp_path / "assessment-reports"
    assert cli.main(["--profile", "extended", "--assess-privesc", "--quiet",
                     "--output", str(destination)]) == 0
    assert fake_analysis_runner.calls == [dict(profile=OperationalProfile.EXTENDED,
        operation="assess-privesc", output_directory=str(destination), quiet=True)]


@pytest.mark.parametrize("arguments", [
    ["--profile", "extended"], ["--assess-privesc"], ["--collect"],
    ["--profile", "standalone", "--assess-privesc"],
    ["--profile", "standalone", "--collect"],
    ["--profile", "extended", "--assess-privesc", "--collect"],
    ["--profile", "unknown"], ["--profile"], ["--output"],
    ["--nonexistent-option"],
])
def test_invalid_arguments_are_rejected(fake_analysis_runner, arguments):
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2
    assert fake_analysis_runner.calls == []


def test_extended_profile_requires_explicit_operation(fake_analysis_runner, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--profile", "extended"])
    assert error.value.code == 2
    assert "--assess-privesc" in capsys.readouterr().err
    assert fake_analysis_runner.calls == []


def test_standalone_rejects_privilege_assessment(fake_analysis_runner, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--assess-privesc"])
    assert error.value.code == 2
    assert "--profile extended" in capsys.readouterr().err
    assert fake_analysis_runner.calls == []


def test_mutually_exclusive_operations(fake_analysis_runner):
    with pytest.raises(SystemExit) as error:
        cli.main(["--profile", "extended", "--assess-privesc", "--collect"])
    assert error.value.code == 2
    assert fake_analysis_runner.calls == []


def test_help_describes_supported_options(fake_analysis_runner, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--help"])
    output = capsys.readouterr().out
    assert error.value.code == 0
    for option in ("--profile", "--assess-privesc", "--collect", "--quiet", "--output", "--version"):
        assert option in output
    assert fake_analysis_runner.calls == []


def test_version_reports_package_version(fake_analysis_runner, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["--version"])
    assert error.value.code == 0
    assert f"EnvSight {__version__}" in capsys.readouterr().out
    assert fake_analysis_runner.calls == []


def test_successful_analysis_returns_zero(fake_analysis_runner):
    assert cli.main([]) == 0
    assert len(fake_analysis_runner.calls) == 1


def test_failed_analysis_returns_nonzero(fake_analysis_runner):
    fake_analysis_runner.return_code = 1
    assert cli.main([]) == 1


def test_unexpected_analysis_exception_is_handled(monkeypatch, capsys):
    def fail_analysis(**kwargs):
        raise RuntimeError("password=synthetic-secret-should-not-appear")
    monkeypatch.setattr(cli, "_run_analysis", fail_analysis)
    assert cli.main([]) == 1
    captured = capsys.readouterr()
    assert "unexpected error" in captured.err.lower()
    assert "synthetic-secret-should-not-appear" not in captured.out + captured.err


def test_quiet_mode_reports_unexpected_error_without_sensitive_details(monkeypatch, capsys):
    def fail_analysis(**kwargs):
        raise RuntimeError("password=synthetic-secret-should-not-appear")
    monkeypatch.setattr(cli, "_run_analysis", fail_analysis)
    assert cli.main(["--quiet"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "[ERROR]" in captured.err
    assert "unexpected error" in captured.err.lower()
    assert "synthetic-secret-should-not-appear" not in captured.out + captured.err
    assert "EnvSight — Recursive Environment Intelligence Engine" not in captured.err


def test_keyboard_interrupt_is_not_swallowed(monkeypatch):
    def interrupt_analysis(**kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(cli, "_run_analysis", interrupt_analysis)
    with pytest.raises(KeyboardInterrupt):
        cli.main([])


def test_system_exit_is_not_swallowed(monkeypatch):
    def exit_analysis(**kwargs):
        raise SystemExit(7)
    monkeypatch.setattr(cli, "_run_analysis", exit_analysis)
    with pytest.raises(SystemExit) as error:
        cli.main([])
    assert error.value.code == 7


def test_parser_has_expected_program_name():
    assert cli.build_parser().prog == "envsight"


def test_parser_defaults_are_safe():
    args = cli.build_parser().parse_args([])
    assert args.profile == "standalone"
    assert args.assess_privesc is False and args.collect is False
    assert args.quiet is False and args.output == "reports"


def test_parser_does_not_offer_implicit_elevation():
    help_text = cli.build_parser().format_help()
    for flag in ("--force-root", "--bypass-policy", "--disable-verification"):
        assert flag not in help_text


def test_main_accepts_explicit_argument_sequence(fake_analysis_runner):
    assert cli.main(("--profile", "extended", "--collect", "--quiet")) == 0
    assert fake_analysis_runner.calls[0]["operation"] == "collect"


def test_main_does_not_mutate_argument_list(fake_analysis_runner):
    arguments = ["--profile", "extended", "--collect"]
    original = list(arguments)
    assert cli.main(arguments) == 0
    assert arguments == original


def test_repeated_calls_do_not_reuse_argument_state(fake_analysis_runner):
    assert cli.main(["--profile", "extended", "--collect"]) == 0
    assert cli.main([]) == 0
    assert fake_analysis_runner.calls[0]["profile"] == OperationalProfile.EXTENDED
    assert fake_analysis_runner.calls[1]["profile"] == OperationalProfile.STANDALONE


def test_module_entry_point_delegates_to_main(monkeypatch):
    from envsight import __main__ as entry_point
    calls = []
    def fake_main():
        calls.append("main")
        return 0
    monkeypatch.setattr(entry_point, "main", fake_main)
    with pytest.raises(SystemExit) as error:
        entry_point.run()
    assert error.value.code == 0 and calls == ["main"]


def test_module_entry_point_propagates_failure(monkeypatch):
    from envsight import __main__ as entry_point
    monkeypatch.setattr(entry_point, "main", lambda: 1)
    with pytest.raises(SystemExit) as error:
        entry_point.run()
    assert error.value.code == 1


# Child workflow status is derived from the actual default CLI configuration.
# These tests deliberately do not invoke any child-launching function.
@pytest.mark.parametrize("profile,operation,expected_status", [
    (OperationalProfile.STANDALONE, "standalone", "not_applicable"),
    (OperationalProfile.EXTENDED, "collect", "not_applicable"),
    (OperationalProfile.EXTENDED, "assess-privesc", "not_configured"),
])
def test_child_workflow_default_status(profile, operation, expected_status):
    status = cli._child_workflow_metadata(profile=profile, operation=operation)
    assert status == {
        "status": expected_status,
        "attempted": False,
        "privileged_child_verified": False,
        "privilege_transition_demonstrated": False,
    }


@pytest.mark.parametrize("profile,operation,expected_status", [
    (OperationalProfile.STANDALONE, "standalone", "not_applicable"),
    (OperationalProfile.EXTENDED, "collect", "not_applicable"),
    (OperationalProfile.EXTENDED, "assess-privesc", "not_configured"),
])
def test_dataset_includes_truthful_child_workflow_metadata(
    monkeypatch, profile, operation, expected_status
):
    """Build a report dataset with inert collaborators and no system access."""
    from envsight.models import PrivilegeContext

    class FakeEvidenceStore:
        def snapshot(self):
            return {key: [] for key in (
                "observations", "evidence", "facts", "justifications", "contradictions"
            )}

    privilege_context = PrivilegeContext(
        identifier="synthetic-context", uid=1000, euid=1000,
        gid=1000, egid=1000, verified=True,
        verification_method="synthetic-test-only",
    )
    dataset = cli._build_dataset(
        run_id="synthetic-run", profile=profile, operation=operation,
        started_at="2026-01-01T00:00:00+00:00",
        evidence_store=FakeEvidenceStore(),
        collection_context=SimpleNamespace(
            coverage_snapshot=lambda: [], limitations_snapshot=lambda: []
        ),
        privilege_context=privilege_context,
        discovery_engine=SimpleNamespace(actions=lambda: [], executions=lambda: []),
        assessment_engine=SimpleNamespace(findings=lambda: []),
        limitations=[],
    )
    assert dataset.metadata["child_workflow"] == {
        "status": expected_status,
        "attempted": False,
        "privileged_child_verified": False,
        "privilege_transition_demonstrated": False,
    }
    assert dataset.metadata["privileged_transition_demonstrated"] is False
    assert dataset.metadata["privileged_child_session_available"] is False
    assert dataset.privilege_contexts == [privilege_context]
    assert dataset.observations == []
    assert dataset.evidence == []
    assert dataset.facts == []
