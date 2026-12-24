
"""
EnvSight — Recursive Environment Intelligence Engine.

Assemble scattered pieces to reveal the bigger picture.

This module initializes the EnvSight Python package and defines
centralized project identity and version information.

EnvSight is an offline-first Linux environment intelligence engine
designed to automatically collect accessible system information,
correlate evidence, recursively derive supported conclusions,
and adaptively discover additional inspection opportunities.

The package supports two operational profiles:

    Standalone:
        Collect and analyze accessible Linux environment evidence
        using the current user's privileges.

    Extended:
        Assess Linux privilege-escalation opportunities, attempt
        approved escalation methods when authorized and applicable,
        verify actual privilege contexts, and collect additional
        accessible information.

Both profiles share the same evidence, execution, reasoning,
discovery, and reporting infrastructure.

This module intentionally performs no system inspection, command
execution, network communication, or privilege-related operations
during import.

Other EnvSight modules may import the constants defined here
without triggering any operational side effects.
"""

from __future__ import annotations


# Centralized project identity.
#
# These values are used by the CLI, terminal interface, reporting
# subsystem, and project documentation to identify EnvSight.
PROJECT_NAME = "EnvSight"

PROJECT_TITLE = "Recursive Environment Intelligence Engine"

PROJECT_FULL_TITLE = (
    f"{PROJECT_NAME} — {PROJECT_TITLE}"
)

PROJECT_MOTTO = (
    "Assemble scattered pieces to reveal the bigger picture."
)

PROJECT_AUTHOR = "Vikash Choudhary"


# Software version.
#
# Keep this value synchronized with the version declared in
# pyproject.toml whenever a new release is prepared.
#
# Version 0.1.0 identifies the initial development release.
# It does not represent a separate project edition.
__version__ = "0.1.0"


# Supported operational profiles.
#
# Standalone is the default profile.
# Extended requires an explicit operation selected through the CLI.
PROFILE_STANDALONE = "standalone"
PROFILE_EXTENDED = "extended"

SUPPORTED_PROFILES = (
    PROFILE_STANDALONE,
    PROFILE_EXTENDED,
)


# Supported Extended operations.
#
# Assessment identifies and evaluates privilege-related conditions
# and may attempt approved, authorized privilege transitions.
#
# Collection uses the privileges actually available to the
# execution context and never assumes that an earlier assessment
# successfully elevated a separate process.
OPERATION_ASSESS_PRIVESC = "assess-privesc"
OPERATION_COLLECT = "collect"

SUPPORTED_EXTENDED_OPERATIONS = (
    OPERATION_ASSESS_PRIVESC,
    OPERATION_COLLECT,
)


# Public package interface.
#
# __all__ explicitly identifies the metadata intended for use
# by other modules importing from the EnvSight package.
#
# Internal implementation details should remain inside their
# respective modules rather than being exposed here.
__all__ = [
    "PROJECT_NAME",
    "PROJECT_TITLE",
    "PROJECT_FULL_TITLE",
    "PROJECT_MOTTO",
    "PROJECT_AUTHOR",
    "__version__",
    "PROFILE_STANDALONE",
    "PROFILE_EXTENDED",
    "SUPPORTED_PROFILES",
    "OPERATION_ASSESS_PRIVESC",
    "OPERATION_COLLECT",
    "SUPPORTED_EXTENDED_OPERATIONS",
]
