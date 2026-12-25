"""EnvSight — Lightweight Terminal Interface.

Provides a clean, optional presentation layer for EnvSight.

Default mode:
    - Compact project banner.
    - Current profile and operation.
    - Single-line progress updates on interactive terminals.
    - Stage and status messages.
    - Collection and reasoning statistics.
    - Final report locations and browser-opening instructions.
    - Clear warnings and failures.

Quiet mode:
    - No banner, stage updates, or progress bar.
    - One concise completion summary with finding and limitation counts.
    - Report paths, browser instructions, and important warnings/errors remain visible.

Quiet mode does not disable evidence collection, reasoning,
security assessment, or report generation. The CLI remains
responsible for process exit codes.

Security and reliability:

1. Never interpret evidence as terminal control sequences.
2. Strip ANSI escape sequences and nonprinting characters.
3. Keep terminal output bounded.
4. Avoid unnecessary output when stdout is redirected.
5. Do not assume that the terminal supports colors.
6. Avoid external terminal UI dependencies.
7. Serialize concurrent UI updates.
8. Never print credentials or raw execution output.
9. Keep the presentation layer separate from analysis logic.
10. Allow operation without a connected terminal.
11. Never automatically open report files or execute shell commands.

This module uses only Python's standard library.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import sys
import threading

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TextIO


MAX_MESSAGE_LENGTH = 240
MIN_TERMINAL_WIDTH = 40
MAX_TERMINAL_WIDTH = 160
PROGRESS_BAR_WIDTH = 22

_ANSI_ESCAPE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|"
    r"\][^\x07\x1b]*(?:\x07|\x1b\\)|"
    r"[@-_])"
)


class TerminalLevel(str, Enum):
    """Supported presentation message levels."""

    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"
    STAGE = "stage"


@dataclass(frozen=True, slots=True)
class TerminalConfig:
    """Configure terminal presentation behavior."""

    quiet: bool = False
    color: bool | None = None
    interactive: bool | None = None
    progress_enabled: bool = True
    max_message_length: int = MAX_MESSAGE_LENGTH

    def __post_init__(self) -> None:
        """Validate presentation limits."""
        if self.max_message_length <= 0:
            raise ValueError(
                "max_message_length must be positive."
            )


@dataclass(frozen=True, slots=True)
class ProgressState:
    """
    Describe a bounded unit of analysis progress.

    Progress is a representation of known completed work.
    It must not imply that the entire environment has been
    exhaustively inspected.

    A total of zero represents an indeterminate stage.
    """

    stage: str
    completed: int = 0
    total: int = 0
    detail: str = ""

    def __post_init__(self) -> None:
        """Reject invalid progress counters."""
        if self.completed < 0:
            raise ValueError(
                "Progress completed count cannot be negative."
            )

        if self.total < 0:
            raise ValueError(
                "Progress total cannot be negative."
            )


@dataclass(frozen=True, slots=True)
class TerminalSummary:
    """Provide a concise final analysis summary."""

    profile: str
    operation: str
    observations: int = 0
    facts: int = 0
    derived_facts: int = 0
    findings: int = 0
    limitations: int = 0
    html_report: str | Path | None = None
    json_report: str | Path | None = None
    completed: bool = True

    def __post_init__(self) -> None:
        """Validate nonnegative summary counters."""
        counters = (
            self.observations,
            self.facts,
            self.derived_facts,
            self.findings,
            self.limitations,
        )

        if any(value < 0 for value in counters):
            raise ValueError(
                "Summary counters cannot be negative."
            )


def _clean_text(
    value: object,
    *,
    limit: int = MAX_MESSAGE_LENGTH,
) -> str:
    """
    Convert a value into bounded, terminal-safe text.

    Newlines, terminal control characters, and escape
    sequences are removed before display.

    The function is intended for labels and messages,
    not for printing raw evidence or subprocess output.
    """
    text = str(value)

    text = _ANSI_ESCAPE.sub("", text)

    characters: list[str] = []

    for character in text:
        if character in "\r\n\t":
            characters.append(" ")
            continue

        codepoint = ord(character)

        if codepoint < 32 or codepoint == 127:
            continue

        if 0x80 <= codepoint <= 0x9F:
            continue

        if (
            0x202A <= codepoint <= 0x202E
            or 0x2066 <= codepoint <= 0x2069
        ):
            continue

        characters.append(character)

        if len(characters) >= limit:
            break

    result = "".join(characters).strip()

    if len(text) > limit and result:
        result = result[:-1] + "…"

    return result


def _terminal_width(stream: TextIO) -> int:
    """Return a bounded terminal width with a safe fallback."""
    try:
        descriptor = stream.fileno()
        width = os.get_terminal_size(descriptor).columns
    except (AttributeError, OSError, ValueError):
        width = shutil.get_terminal_size(
            fallback=(80, 24)
        ).columns

    return max(
        MIN_TERMINAL_WIDTH,
        min(MAX_TERMINAL_WIDTH, width),
    )


def _is_interactive(stream: TextIO) -> bool:
    """Check whether a stream is connected to a terminal."""
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _color_supported(stream: TextIO) -> bool:
    """
    Detect basic ANSI color support.

    NO_COLOR is respected when present in the environment.
    """
    if "NO_COLOR" in os.environ:
        return False

    if os.environ.get("TERM", "").lower() == "dumb":
        return False

    return _is_interactive(stream)


def _format_progress(
    progress: ProgressState,
    *,
    width: int,
) -> str:
    """
    Format a compact progress indicator.

    Indeterminate progress intentionally omits percentages
    rather than inventing a completion estimate.
    """
    stage = _clean_text(progress.stage, limit=28)
    detail = _clean_text(progress.detail, limit=72)

    if progress.total > 0:
        completed = min(
            progress.completed,
            progress.total,
        )

        fraction = completed / progress.total
        percentage = int(fraction * 100)

        filled = round(
            fraction * PROGRESS_BAR_WIDTH
        )

        bar = (
            "=" * filled
            + "-" * (PROGRESS_BAR_WIDTH - filled)
        )

        indicator = (
            f"[{bar}] {percentage:3d}% "
            f"({completed}/{progress.total})"
        )
    else:
        indicator = (
            f"[working] {progress.completed} completed"
        )

    parts = [f"[{stage}]", indicator]

    if detail:
        parts.append(detail)

    line = " ".join(parts)

    if len(line) >= width:
        line = line[: max(0, width - 2)] + "…"

    return line


class TerminalUI:
    """
    Render EnvSight's optional command-line interface.

    All output is serialized using a reentrant lock.

    On an interactive terminal, progress updates reuse
    one line. When stdout is redirected, progress updates
    are suppressed to avoid noisy logs.

    Quiet mode suppresses decorative output, not essential results.
    """

    _COLORS = {
        TerminalLevel.INFO: "\x1b[36m",
        TerminalLevel.SUCCESS: "\x1b[32m",
        TerminalLevel.WARNING: "\x1b[33m",
        TerminalLevel.ERROR: "\x1b[31m",
        TerminalLevel.STAGE: "\x1b[35m",
    }

    _LABELS = {
        TerminalLevel.INFO: "INFO",
        TerminalLevel.SUCCESS: "OK",
        TerminalLevel.WARNING: "WARN",
        TerminalLevel.ERROR: "ERROR",
        TerminalLevel.STAGE: "STAGE",
    }

    def __init__(
        self,
        config: TerminalConfig | None = None,
        *,
        stream: TextIO | None = None,
        error_stream: TextIO | None = None,
    ) -> None:
        """Initialize presentation settings and output streams."""
        self.config = config or TerminalConfig()

        self.stream = (
            stream if stream is not None else sys.stdout
        )
        self.error_stream = (
            error_stream
            if error_stream is not None
            else sys.stderr
        )

        self._lock = threading.RLock()

        detected_interactive = _is_interactive(
            self.stream
        )

        self._interactive = (
            self.config.interactive
            if self.config.interactive is not None
            else detected_interactive
        )

        detected_color = _color_supported(
            self.stream
        )

        self._color = (
            self.config.color
            if self.config.color is not None
            else detected_color
        )

        if not detected_interactive:
            self._color = False

        self._progress_active = False
        self._progress_width = 0

    @property
    def quiet(self) -> bool:
        """Return whether minimal presentation is selected."""
        return self.config.quiet

    @property
    def interactive(self) -> bool:
        """Return whether interactive presentation is enabled."""
        return self._interactive and not self.quiet

    def _clear_progress(self) -> None:
        """
        Finish the current progress line before other output.

        This method must be called while holding the UI lock.
        """
        if not self._progress_active:
            return

        try:
            self.stream.write("\r\x1b[2K")
            self.stream.flush()
        except (OSError, UnicodeError):
            pass

        self._progress_active = False
        self._progress_width = 0

    def _write_line(
        self,
        text: str,
        *,
        error: bool = False,
    ) -> None:
        """
        Write one complete line.

        Output errors must not crash the evidence collection
        engine merely because a terminal was disconnected.
        """
        target = (
            self.error_stream
            if error
            else self.stream
        )

        with self._lock:
            self._clear_progress()

            try:
                target.write(text + "\n")
                target.flush()
            except (OSError, UnicodeError):
                pass

    def _format_level(
        self,
        level: TerminalLevel,
        message: str,
    ) -> str:
        """Apply a compact status prefix and optional color."""
        label = self._LABELS[level]

        if self._color:
            color = self._COLORS[level]
            prefix = (
                f"{color}[{label}]\x1b[0m"
            )
        else:
            prefix = f"[{label}]"

        return f"{prefix} {message}"

    def banner(
        self,
        *,
        profile: str,
        operation: str,
    ) -> None:
        """Display the project banner and selected execution mode."""
        if self.quiet:
            return

        width = min(_terminal_width(self.stream), 72)
        inner = width - 4
        border = "+" + "-" * (width - 2) + "+"
        self._write_line(border)
        for line in (
            "EnvSight v0.1.0",
            "Recursive Environment Intelligence Engine",
            "Read-only Linux security inspection",
        ):
            clean = _clean_text(line, limit=inner)
            self._write_line("| " + clean.ljust(inner) + " |")
        self._write_line(border)
        self._write_line(
            "[*] Profile   : " + _clean_text(profile, limit=48)
        )
        self._write_line(
            "[*] Operation : " + _clean_text(operation, limit=48)
        )
        self._write_line("-" * min(width, 72))

    def message(
        self,
        level: TerminalLevel,
        text: str,
    ) -> None:
        """Display one sanitized status message."""
        if self.quiet and level not in (
            TerminalLevel.WARNING,
            TerminalLevel.ERROR,
        ):
            return

        if not isinstance(level, TerminalLevel):
            raise TypeError(
                "Message level must be a TerminalLevel."
            )

        cleaned = _clean_text(
            text,
            limit=self.config.max_message_length,
        )

        formatted = self._format_level(
            level,
            cleaned,
        )

        self._write_line(
            formatted,
            error=(level == TerminalLevel.ERROR),
        )

    def info(self, message: str) -> None:
        """Display an informational message."""
        self.message(TerminalLevel.INFO, message)

    def success(self, message: str) -> None:
        """Display a successful operation message."""
        self.message(TerminalLevel.SUCCESS, message)

    def warning(self, message: str) -> None:
        """Display a nonfatal warning."""
        self.message(TerminalLevel.WARNING, message)

    def error(self, message: str) -> None:
        """Display an error without terminating the process."""
        self.message(TerminalLevel.ERROR, message)

    def stage(self, name: str, detail: str = "") -> None:
        """Display the start of an analysis stage."""
        if self.quiet:
            return

        label = _clean_text(name, limit=48)
        description = _clean_text(
            detail,
            limit=self.config.max_message_length,
        )

        if description:
            self.message(
                TerminalLevel.STAGE,
                f"{label}: {description}",
            )
        else:
            self.message(
                TerminalLevel.STAGE,
                label,
            )

    def progress(self, state: ProgressState) -> None:
        """
        Update one interactive progress line.

        This method does not emit progress output when the
        stream is redirected or quiet mode is enabled.

        The caller supplies actual completed and total work.
        The UI never estimates hidden discovery coverage.
        """
        if (
            self.quiet
            or not self._interactive
            or not self.config.progress_enabled
        ):
            return

        if not isinstance(state, ProgressState):
            raise TypeError(
                "Progress requires a ProgressState."
            )

        with self._lock:
            width = _terminal_width(self.stream)

            line = _format_progress(
                state,
                width=width,
            )

            try:
                self.stream.write(
                    "\r\x1b[2K" + line
                )
                self.stream.flush()

                self._progress_active = True
                self._progress_width = len(line)
            except (OSError, UnicodeError):
                self._progress_active = False

    def finish_progress(self) -> None:
        """Clear the active progress line safely."""
        if self.quiet:
            return

        with self._lock:
            self._clear_progress()

    def statistics(
        self,
        *,
        observations: int,
        facts: int,
        findings: int,
    ) -> None:
        """Display a compact analysis statistics line."""
        if self.quiet:
            return

        values = (
            observations,
            facts,
            findings,
        )

        if any(value < 0 for value in values):
            raise ValueError(
                "Statistics cannot be negative."
            )

        self._write_line(
            "Observations: "
            f"{observations} | "
            f"Facts: {facts} | "
            f"Findings: {findings}"
        )

    def summary(
        self,
        result: TerminalSummary,
    ) -> None:
        """Show full results normally and essential results in quiet mode."""
        if not isinstance(result, TerminalSummary):
            raise TypeError("Summary requires a TerminalSummary.")

        with self._lock:
            self._clear_progress()

            if self.quiet:
                state = (
                    "[OK] EnvSight analysis completed"
                    if result.completed
                    else "[WARN] EnvSight analysis incomplete"
                )
                self._write_line(state)
                self._write_line(
                    "Profile: " + _clean_text(result.profile, limit=48)
                    + " | Operation: "
                    + _clean_text(result.operation, limit=48)
                )
                self._write_line(
                    f"Findings: {result.findings} | "
                    f"Limitations: {result.limitations}"
                )
            else:
                self._write_line("")
                self._write_line(
                    "-" * min(_terminal_width(self.stream), 62)
                )
                if result.completed:
                    self.success("Analysis completed")
                else:
                    self.warning("Analysis finished with incomplete processing")

                self._write_line("Profile: " + _clean_text(result.profile))
                self._write_line("Operation: " + _clean_text(result.operation))
                self._write_line(f"Observations: {result.observations}")
                self._write_line(f"Facts: {result.facts}")
                self._write_line(f"Derived facts: {result.derived_facts}")
                self._write_line(f"Assessment findings: {result.findings}")
                self._write_line(f"Limitations: {result.limitations}")

            if result.html_report is not None:
                self._write_line(
                    "HTML report: " + _clean_text(
                        result.html_report,
                        limit=self.config.max_message_length,
                    )
                )
            if result.json_report is not None:
                self._write_line(
                    "JSON report: " + _clean_text(
                        result.json_report,
                        limit=self.config.max_message_length,
                    )
                )

            # Show the browser command in both normal and quiet modes.
            # Quote the path as one shell argument, but never execute it.
            # Do not display a truncated command that could open a
            # different file. Unsafe or overlong paths retain the
            # original report-path display above, without a command.
            if result.html_report is not None:
                raw_path = str(result.html_report)
                safe_path = _clean_text(
                    raw_path,
                    limit=self.config.max_message_length,
                )
                if (
                    safe_path == raw_path
                    and raw_path
                    and not any(ord(char) < 32 or ord(char) == 127 for char in raw_path)
                    and not any(0x80 <= ord(char) <= 0x9F for char in raw_path)
                    and not any(0x202A <= ord(char) <= 0x202E or 0x2066 <= ord(char) <= 0x2069 for char in raw_path)
                    and "\x1b" not in raw_path
                ):
                    command = "xdg-open " + shlex.quote(raw_path)
                    if len(command) <= self.config.max_message_length:
                        self._write_line(
                            "[INFO] To view the human-readable report, "
                            "open it in your browser:"
                        )
                        self._write_line("       " + command)

            if result.limitations:
                self.warning(
                    "Some environmental evidence was unavailable "
                    "or could not be validated."
                )
            if not self.quiet:
                self._write_line(
                    "Security findings require appropriate "
                    "independent validation."
                )


def create_terminal(
    *,
    quiet: bool = False,
    color: bool | None = None,
    progress_enabled: bool = True,
    stream: TextIO | None = None,
    error_stream: TextIO | None = None,
) -> TerminalUI:
    """
    Create the standard EnvSight terminal interface.

    The CLI should instantiate one TerminalUI per run and
    use it consistently across collection, reasoning,
    assessment, and reporting.
    """
    return TerminalUI(
        config=TerminalConfig(
            quiet=quiet,
            color=color,
            progress_enabled=progress_enabled,
        ),
        stream=stream,
        error_stream=error_stream,
    )
