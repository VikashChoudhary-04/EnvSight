"""Regression tests for EnvSight's terminal report-opening guidance."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from envsight.terminal import TerminalSummary, TerminalUI


@pytest.mark.parametrize("fixture_name", ["terminal_ui", "quiet_terminal_ui"])
def test_browser_instruction_in_both_modes(
    request: pytest.FixtureRequest,
    fixture_name: str,
    terminal_streams,
) -> None:
    ui: TerminalUI = request.getfixturevalue(fixture_name)
    stdout, stderr = terminal_streams
    report = Path("/tmp/EnvSight reports/report's index.html")

    ui.summary(TerminalSummary(
        profile="standalone",
        operation="standalone",
        findings=9,
        html_report=report,
        json_report="/tmp/report.json",
    ))

    output = stdout.getvalue()
    assert "Findings: 9" in output or "Assessment findings: 9" in output
    assert "HTML report:" in output
    assert "JSON report:" in output
    assert "[INFO] To view the human-readable report" in output
    assert "       xdg-open " + shlex.quote(str(report)) in output
    assert stderr.getvalue() == ""


def test_no_instruction_without_html_report(quiet_terminal_ui, terminal_streams) -> None:
    stdout, _ = terminal_streams
    quiet_terminal_ui.summary(TerminalSummary(
        profile="standalone", operation="standalone", json_report="report.json"
    ))
    assert "xdg-open" not in stdout.getvalue()
    assert "To view the human-readable report" not in stdout.getvalue()


@pytest.mark.parametrize("bad_path", [
    "/tmp/report\nmalicious.html",
    "/tmp/report\x1b[31m.html",
    "/tmp/report\u202e.html",
    "/tmp/" + "a" * 300 + "/index.html",
])
def test_unsafe_or_overlong_path_does_not_emit_command(
    quiet_terminal_ui, terminal_streams, bad_path: str,
) -> None:
    stdout, _ = terminal_streams
    quiet_terminal_ui.summary(TerminalSummary(
        profile="standalone", operation="standalone", html_report=bad_path
    ))
    assert "xdg-open" not in stdout.getvalue()


def test_browser_command_is_only_printed(monkeypatch, terminal_ui, terminal_streams) -> None:
    import os
    import subprocess

    def forbidden(*args, **kwargs):
        raise AssertionError("Browser must not be launched")

    monkeypatch.setattr(os, "system", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    terminal_ui.summary(TerminalSummary(
        profile="standalone", operation="standalone", html_report="/tmp/index.html"
    ))
    assert "xdg-open /tmp/index.html" in terminal_streams[0].getvalue()


def test_incomplete_run_still_displays_report_instruction(
    quiet_terminal_ui, terminal_streams,
) -> None:
    quiet_terminal_ui.summary(TerminalSummary(
        profile="standalone", operation="standalone", completed=False,
        html_report="/tmp/index.html",
    ))
    output = terminal_streams[0].getvalue()
    assert "analysis incomplete" in output
    assert "xdg-open /tmp/index.html" in output
