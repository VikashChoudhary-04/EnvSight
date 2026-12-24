
"""
EnvSight — Python Module Execution Entry Point.

This module enables EnvSight to be launched directly through
Python's module execution mechanism:

    python3 -m envsight

It belongs to the command-line application entry-point subsystem.

The module delegates application execution to the main() function
defined in envsight/cli.py.

This ensures that both supported invocation methods use the same
argument parsing, operational profiles, execution workflow,
error handling, and exit-code behavior:

    envsight
    python3 -m envsight

Keeping the entry point small prevents duplication of application
logic and avoids inconsistent behavior between launch methods.

The module does not perform Linux enumeration, privilege assessment,
privilege escalation, or report generation directly.
"""

from __future__ import annotations

from .cli import main


def run() -> None:
    """
    Execute EnvSight through Python's module entry point.

    This function invokes the shared CLI main() function and
    converts its integer return value into a process exit status.

    Parameters:
        None.

    Returns:
        None. Normal execution terminates through SystemExit.

    Raises:
        SystemExit:
            Carries the exit status returned by the CLI.

    Notes:
        The CLI is responsible for argument validation, operation
        selection, collection, reasoning, reporting, and handling
        expected application failures.

        Unexpected exceptions are not silently converted into
        successful execution results.
    """

    # Use the same CLI function as the installed console command.
    # This avoids maintaining separate application workflows.
    exit_code = main()

    # Return the actual CLI status to the operating system.
    # Shell scripts and automation can inspect this exit code
    # to determine whether EnvSight completed successfully.
    raise SystemExit(exit_code)


# Execute only when Python launches this module directly.
#
# Importing envsight.__main__ from another module must not
# automatically start environmental inspection or other actions.
if __name__ == "__main__":
    run()
