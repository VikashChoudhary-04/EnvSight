"""Trusted normalization of EnvSight's built-in discovery inspections.

Only explicitly recognized, successful, bounded read-only inspection outputs
are converted into observations. Output is never evaluated or executed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .collectors import CollectionContext
from .models import ActionStatus, ExecutionRecord, InspectionAction, ValidationState

_KERNEL_RELEASE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+~:-]{0,254}$")
_IDENTITY = re.compile(r"^uid=(\d+)\([^()\r\n]*\) gid=(\d+)\([^()\r\n]*\)(?:\s|$)")
_MAX_RESULT_CHARS = 4096


@dataclass(slots=True)
class InspectionResultConsumer:
    """Normalize only recognized inspection results with explicit provenance.

    A successful command is not sufficient to establish verification. Kernel
    output is treated as unverified corroboration; identity is verified only
    when its numeric UID/GID match the independently captured process context.
    """

    context: CollectionContext

    def __call__(self, action: InspectionAction, execution: ExecutionRecord) -> None:
        if execution.status != ActionStatus.SUCCESS:
            return
        if execution.action_id != action.identifier:
            return
        if execution.output_truncated:
            return
        if not isinstance(execution.stdout, str):
            return
        if len(execution.stdout) > _MAX_RESULT_CHARS:
            return

        if (
            action.name == "kernel"
            and action.executable == "/usr/bin/uname"
            and action.arguments == ("-r",)
        ):
            self._kernel(action, execution)
        elif (
            action.name == "identity"
            and action.executable == "/usr/bin/id"
            and action.arguments == ("-a",)
        ):
            self._identity(action, execution)

    def _record(
        self,
        *,
        action: InspectionAction,
        execution: ExecutionRecord,
        subject: str,
        attribute: str,
        value: str | int,
        validation: ValidationState,
    ) -> None:
        observation = self.context.add_observation(
            collector="discovery_inspection",
            category="discovery",
            subject=subject,
            attribute=attribute,
            value=value,
            source_type="approved_command",
            locator=f"inspection:{action.name}:{execution.identifier}",
            validation=validation,
            action_id=action.identifier,
        )
        evidence = self.context.evidence_store.normalize_observation(
            observation.identifier
        )
        self.context.evidence_store.add_observed_fact(evidence.identifier)

    def _kernel(self, action: InspectionAction, execution: ExecutionRecord) -> None:
        value = execution.stdout.strip()
        if not _KERNEL_RELEASE.fullmatch(value):
            return
        self._record(
            action=action,
            execution=execution,
            subject="local-host",
            attribute="kernel_release",
            value=value,
            validation=ValidationState.UNVERIFIED,
        )

    def _identity(self, action: InspectionAction, execution: ExecutionRecord) -> None:
        value = execution.stdout.strip()
        if "\n" in value or "\r" in value:
            return
        match = _IDENTITY.match(value)
        if match is None:
            return

        uid = int(match.group(1))
        gid = int(match.group(2))
        captured = self.context.privilege_context
        verified = (
            captured is not None
            and captured.verified
            and captured.uid == uid
            and captured.gid == gid
            and execution.privilege_context_id == captured.identifier
        )
        state = (
            ValidationState.VERIFIED if verified else ValidationState.UNVERIFIED
        )
        self._record(
            action=action,
            execution=execution,
            subject="envsight-process",
            attribute="real_uid_inspected",
            value=uid,
            validation=state,
        )
        self._record(
            action=action,
            execution=execution,
            subject="envsight-process",
            attribute="real_gid_inspected",
            value=gid,
            validation=state,
        )
