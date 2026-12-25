"""
EnvSight — Offline HTML and JSON Reporting.

Generate exactly two report files for each completed analysis:

    <unique-run-directory>/
        index.html
        report.json

The HTML report is fully self-contained. It does not load
JavaScript, stylesheets, fonts, images, or other resources
from the internet.

The JSON report preserves the normalized analysis dataset,
including observations, evidence, facts, justifications,
findings, coverage, and collection limitations.

Reporting guarantees:

- Never overwrite an existing run directory.
- Never overwrite an existing report file.
- Escape untrusted content before inserting it into HTML.
- Do not execute evidence-derived HTML or JavaScript.
- Apply defense-in-depth redaction to sensitive strings.
- Use deterministic ordering for displayed records.
- Preserve evidence and finding identifiers.
- Clearly label unverified and inconclusive conclusions.
- Avoid claiming complete coverage when limitations exist.
- Avoid claiming privilege escalation without verification.
- Use bounded output and resource-conscious rendering.
- Avoid external dependencies and network connections.

A report is a representation of evidence, not a substitute
for independent security validation.

Security note:

Redaction is best-effort and cannot guarantee removal of
every possible secret. Sensitive evidence should be
minimized during collection, before reaching this module.
"""

from __future__ import annotations

import html
import json
import os
import re
import secrets
import shutil
import stat

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .models import AnalysisDataset, to_json_compatible


MAX_REPORT_JSON_BYTES = 32 * 1024 * 1024
MAX_HTML_RECORDS_PER_SECTION = 500
MAX_DISPLAY_VALUE_CHARS = 1600
MAX_REPORT_DIRECTORY_ATTEMPTS = 12

_SENSITIVE_KEY = re.compile(
    r"(?:password|passwd|passphrase|secret|api[_-]?key|"
    r"access[_-]?token|refresh[_-]?token|private[_-]?key|"
    r"authorization|credential)",
    re.IGNORECASE,
)

_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|passphrase|secret|"
    r"api[_-]?key|access[_-]?token|refresh[_-]?token|"
    r"authorization)\b(\s*[:=]\s*)([^\s,;]+)"
)

_BEARER_TOKEN = re.compile(
    r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+"
)

_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?"
    r"-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class ReportPaths:
    """Describe the two reports generated for one run."""

    directory: Path
    html_path: Path
    json_path: Path


@dataclass(frozen=True, slots=True)
class ReportSummary:
    """Describe report content without making security claims."""

    run_id: str
    profile: str
    operation: str
    observations: int
    evidence: int
    active_facts: int
    derived_facts: int
    findings: int
    coverage_categories: int
    limitations: int
    contradictions: int


class ReportError(RuntimeError):
    """Raised when a report cannot be safely generated."""


def _redact_string(value: str) -> str:
    """
    Apply best-effort redaction to a textual value.

    Redaction does not make arbitrary sensitive content safe
    to collect or publish.
    """
    result = _PRIVATE_KEY_BLOCK.sub("[REDACTED]", value)
    result = _BEARER_TOKEN.sub(
        "Bearer [REDACTED]",
        result,
    )
    result = _SENSITIVE_ASSIGNMENT.sub(
        lambda match: (
            f"{match.group(1)}{match.group(2)}[REDACTED]"
        ),
        result,
    )
    return result


def _sanitize(value: Any, *, key: str = "") -> Any:
    """
    Recursively redact potentially sensitive report values.

    The structural identifiers needed for provenance are
    preserved unless their field names are explicitly sensitive.
    """
    if key and _SENSITIVE_KEY.search(key):
        return "[REDACTED]"

    if isinstance(value, str):
        return _redact_string(value)

    if isinstance(value, Mapping):
        return {
            str(item_key): _sanitize(
                item_value,
                key=str(item_key),
            )
            for item_key, item_value in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _sanitize(item)
            for item in value
        ]

    return value


def _display(value: Any, *, limit: int = MAX_DISPLAY_VALUE_CHARS) -> str:
    """Convert a report value into safely escaped HTML text."""
    if isinstance(value, str):
        text = value
    elif value is None:
        text = "—"
    else:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

    if len(text) > limit:
        text = text[:limit] + "… [truncated for display]"

    return html.escape(text, quote=True)


def _as_records(value: Any) -> list[dict[str, Any]]:
    """Return a list of dictionary records from a dataset field."""
    if not isinstance(value, list):
        return []

    return [
        record
        for record in value
        if isinstance(record, dict)
    ]


def _sorted_records(
    records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Sort report records consistently without altering evidence."""
    return sorted(
        records,
        key=lambda record: (
            str(record.get("identifier", "")),
            str(record.get("category", "")),
            str(record.get("subject", "")),
        ),
    )


def _summary(
    dataset: Mapping[str, Any],
) -> ReportSummary:
    """Calculate factual counts from the sanitized dataset."""
    facts = _as_records(dataset.get("facts"))
    findings = _as_records(dataset.get("findings"))

    return ReportSummary(
        run_id=str(dataset.get("run_id", "")),
        profile=str(dataset.get("profile", "")),
        operation=str(dataset.get("operation", "")),
        observations=len(
            _as_records(dataset.get("observations"))
        ),
        evidence=len(
            _as_records(dataset.get("evidence"))
        ),
        active_facts=sum(
            1 for fact in facts
            if fact.get("active") is True
        ),
        derived_facts=sum(
            1 for fact in facts
            if (
                fact.get("active") is True
                and fact.get("status") == "derived"
            )
        ),
        findings=len(findings),
        coverage_categories=len(
            _as_records(dataset.get("coverage"))
        ),
        limitations=len(
            _as_records(dataset.get("limitations"))
        ),
        contradictions=len(
            _as_records(dataset.get("contradictions"))
        ),
    )


def _render_table(
    records: list[dict[str, Any]],
    columns: tuple[tuple[str, str], ...],
    *,
    empty_message: str,
) -> str:
    """
    Render a bounded table of already-sanitized records.

    All values are HTML-escaped, including paths and evidence
    originating from the inspected environment.
    """
    if not records:
        return (
            '<p class="empty">'
            + _display(empty_message)
            + "</p>"
        )

    ordered = _sorted_records(records)
    shown = ordered[:MAX_HTML_RECORDS_PER_SECTION]

    headers = "".join(
        f"<th scope=\"col\">{_display(label)}</th>"
        for _, label in columns
    )

    rows: list[str] = []

    for record in shown:
        cells = "".join(
            "<td>"
            + _display(record.get(field))
            + "</td>"
            for field, _ in columns
        )
        rows.append(f"<tr>{cells}</tr>")

    overflow = len(ordered) - len(shown)

    note = ""

    if overflow:
        note = (
            '<p class="notice">'
            f"Showing {len(shown)} of {len(ordered)} records. "
            "See report.json for the complete dataset."
            "</p>"
        )

    return (
        '<div class="table-scroll">'
        '<table><thead><tr>'
        + headers
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        + note
    )


def _render_findings(
    records: list[dict[str, Any]],
) -> str:
    """
    Render findings as readable cards with explicit uncertainty.

    Finding states are displayed verbatim. The report does
    not upgrade candidate or inconclusive states.
    """
    if not records:
        return (
            '<p class="empty">'
            "No assessment findings were recorded. "
            "This does not establish that the environment "
            "is free of vulnerabilities."
            "</p>"
        )

    ordered = _sorted_records(records)
    cards: list[str] = []

    for finding in ordered[:MAX_HTML_RECORDS_PER_SECTION]:
        title = _display(finding.get("title", "Untitled"))
        state = _display(finding.get("state", "unknown"))
        component = _display(
            finding.get("affected_component", "unknown")
        )

        description = _display(
            finding.get("description", "")
        )
        impact = _display(finding.get("impact", ""))
        remediation = _display(
            finding.get("remediation", "")
        )
        limitations = _display(
            finding.get("limitations", "")
        )
        identifier = _display(
            finding.get("identifier", "")
        )

        evidence_ids = _display(
            finding.get("evidence_ids", [])
        )
        fact_ids = _display(
            finding.get("fact_ids", [])
        )

        cards.append(
            '<article class="finding">'
            '<div class="finding-top">'
            f"<h3>{title}</h3>"
            f'<span class="state">{state}</span>'
            "</div>"
            f'<p class="component">{component}</p>'
            f"<p>{description}</p>"
            '<dl class="finding-details">'
            f"<dt>Potential impact</dt><dd>{impact}</dd>"
            f"<dt>Limitations</dt><dd>{limitations}</dd>"
            f"<dt>Remediation</dt><dd>{remediation}</dd>"
            f"<dt>Evidence IDs</dt><dd>{evidence_ids}</dd>"
            f"<dt>Fact IDs</dt><dd>{fact_ids}</dd>"
            f"<dt>Finding ID</dt><dd>{identifier}</dd>"
            "</dl>"
            "</article>"
        )

    if len(ordered) > MAX_HTML_RECORDS_PER_SECTION:
        cards.append(
            '<p class="notice">'
            "Additional findings are available in report.json."
            "</p>"
        )

    return "".join(cards)



# Human-readable labels and explanations are presentation-only. They never
# change evidence, validation states, findings, or serialized JSON.
_CATEGORY_LABELS = {
    "os": "Operating System", "operating_system": "Operating System",
    "hardware": "Hardware and Memory", "identity": "Identity and Privileges",
    "kernel_security": "Kernel Hardening", "security_modules": "Security Modules",
    "process_security": "Process Protections", "network": "Networking",
    "services": "Services", "processes": "Running Processes",
    "filesystem": "Filesystems", "filesystems": "Filesystems",
    "executable_permissions": "Executable Permissions",
    "directory_security": "Directory Security", "sudo": "Sudo Configuration",
    "discovery": "Discovery", "system": "System Information",
}

_EXPLANATIONS = {
    "kernel_pointer_restriction": "Controls restrictions on exposing kernel pointer addresses. A value of 0 means this specific restriction is disabled; it does not by itself prove an exploitable weakness.",
    "ptrace_scope": "Controls restrictions on inspecting other processes with ptrace. Lower values generally permit broader tracing, subject to other permissions.",
    "randomize_va_space": "Controls address-space layout randomization (ASLR). A value of 2 requests full randomization for supported memory regions.",
    "selinux_active": "Shows whether SELinux is registered as an active Linux Security Module. Inactive SELinux does not mean other mandatory access controls are absent.",
    "apparmor_enabled": "Shows whether AppArmor is enabled. This does not establish which profiles are enforced for individual processes.",
    "no_new_privileges": "Indicates whether the inspected process has disabled acquisition of new privileges through execve.",
    "seccomp_mode": "Shows the seccomp restriction mode of the inspected process, not every process on the system.",
    "suid": "A set-user-ID executable can run with its file owner's identity. Its presence is not automatically a vulnerability.",
}


def _friendly_label(value: Any) -> str:
    """Format known machine predicates without guessing their meaning."""
    raw = str(value or "Unknown")
    special = {"uid": "User ID (UID)", "euid": "Effective user ID (EUID)",
               "gid": "Group ID (GID)", "egid": "Effective group ID (EGID)",
               "lsm": "Linux Security Modules (LSM)",
               "suid": "Set-user-ID (SUID)", "sgid": "Set-group-ID (SGID)",
               "aslr": "Address-space randomization (ASLR)",
               "ipv4": "IPv4", "ipv6": "IPv6", "cpu": "CPU",
               "os": "Operating system", "sudo": "Sudo"}
    return special.get(raw.lower(), raw.replace("_", " ").replace("-", " ").strip().capitalize())


def _human_value(value: Any) -> str:
    if value is True:
        return "Yes (true)"
    if value is False:
        return "No (false)"
    return _display(value)


def _technical_details(record: Mapping[str, Any], *, label: str = "Technical evidence") -> str:
    """Expose all record fields without making them the primary reading view."""
    rows = "".join(
        '<div class="detail-row"><dt>' + _display(_friendly_label(key)) +
        '</dt><dd>' + _display(value) + '</dd></div>'
        for key, value in sorted(record.items())
    )
    return ('<details class="technical"><summary>' + _display(label) +
            '</summary><dl class="technical-grid">' + rows + '</dl></details>')


def _render_intelligence(
    observations: list[dict[str, Any]], facts: list[dict[str, Any]],
    justifications: list[dict[str, Any]],
) -> str:
    """Present observed machine state by collection category, then conclusions."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for observation in observations:
        category = str(observation.get("category") or "uncategorized")
        groups.setdefault(category, []).append(observation)

    parts = ['<section id="machine-inventory"><h2>Machine Configuration</h2>',
             '<p class="muted">Values below were collected by EnvSight. '
             'They describe the inspected environment at the time of the scan. '
             'Open Technical evidence to see original values, sources, and identifiers.</p>']
    for category in sorted(groups, key=lambda x: (_CATEGORY_LABELS.get(x, _friendly_label(x)).lower(), x)):
        records = _sorted_records(groups[category])
        title = _CATEGORY_LABELS.get(category, _friendly_label(category))
        parts.append('<div class="inventory-group"><h3>' + _display(title) +
                     ' <span class="count">(' + str(len(records)) + ' observations)</span></h3>')
        # Native HTML details work offline and require no scripts.
        parts.append('<div class="inventory-items">')
        for observation in records:
            attribute = str(observation.get("attribute") or "unknown")
            subject = observation.get("subject", "unknown")
            explanation = _EXPLANATIONS.get(attribute)
            parts.append('<article class="inventory-item"><div class="item-main">'
                         '<span class="item-name">' + _display(_friendly_label(attribute)) + '</span>'
                         '<span class="item-value">' + _human_value(observation.get("value")) + '</span></div>'
                         '<p class="item-subject">Subject: ' + _display(subject) + '</p>')
            if explanation:
                parts.append('<p class="explanation">' + _display(explanation) + '</p>')
            parts.append(_technical_details(observation, label="Source and validation details"))
            parts.append('</article>')
        parts.append('</div></div>')
    if not groups:
        parts.append('<p class="empty">No machine observations were recorded.</p>')
    parts.append('</section>')

    derived = [f for f in facts if f.get("status") == "derived"]
    observed = [f for f in facts if f.get("status") != "derived"]
    justification_by_id = {str(j.get("identifier")): j for j in justifications}
    parts.append('<section id="reasoning"><h2>Derived Intelligence</h2>'
                 '<p class="muted">' + str(len(observed)) + ' non-derived fact records and ' +
                 str(len(derived)) + ' derived fact records. Derived conclusions are '
                 'reasoning results, not independently verified exploits.</p>')
    if not derived:
        parts.append('<p class="empty">No derived conclusions were recorded.</p>')
    for fact in _sorted_records(derived):
        predicate = str(fact.get("predicate") or "unknown")
        parts.append('<article class="reasoning-card"><h3>' + _display(_friendly_label(predicate)) +
                     '</h3><p><strong>Conclusion:</strong> ' + _human_value(fact.get("value")) +
                     '</p><p><strong>Subject:</strong> ' + _display(fact.get("subject")) +
                     '</p><p><strong>Validation:</strong> ' + _display(fact.get("validation")) + '</p>')
        if predicate in _EXPLANATIONS:
            parts.append('<p class="explanation">' + _display(_EXPLANATIONS[predicate]) + '</p>')
        linked = [justification_by_id[str(jid)] for jid in fact.get("justification_ids", [])
                  if str(jid) in justification_by_id]
        for justification in linked:
            parts.append(_technical_details(justification, label="Reasoning justification"))
        parts.append(_technical_details(fact, label="Fact and supporting evidence IDs"))
        parts.append('</article>')
    parts.append('</section>')
    return ''.join(parts)

def _render_html(
    dataset: Mapping[str, Any],
    summary: ReportSummary,
) -> str:
    """
    Build a self-contained HTML document.

    No inline scripts or remote resources are required.
    A restrictive Content Security Policy prevents loading
    remote assets and blocks script execution.
    """
    findings = _as_records(dataset.get("findings"))
    coverage = _as_records(dataset.get("coverage"))
    limitations = _as_records(dataset.get("limitations"))
    contradictions = _as_records(
        dataset.get("contradictions")
    )
    facts = _as_records(dataset.get("facts"))
    observations = _as_records(
        dataset.get("observations")
    )
    justifications = _as_records(dataset.get("justifications"))
    actions = _as_records(dataset.get("actions"))
    executions = _as_records(
        dataset.get("executions")
    )
    privilege_contexts = _as_records(dataset.get("privilege_contexts"))
    metadata = dataset.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = {}
    child_workflow = metadata.get("child_workflow")
    if not isinstance(child_workflow, Mapping):
        child_workflow = {}

    # Render only supplied metadata. A verified child is not a verified
    # privilege transition, even when its effective UID is zero.
    child_status = child_workflow.get("status", "not_reported")
    child_attempted = child_workflow.get("attempted", False)
    child_verified = child_workflow.get("privileged_child_verified", False)
    transition_claim = child_workflow.get("privilege_transition_demonstrated", False)
    transition_status = (
        "Claimed in metadata; independently verify before relying on this report"
        if transition_claim is True
        else "Not demonstrated"
    )
    child_workflow_table = _render_table(
        [{
            "status": child_status,
            "attempted": child_attempted,
            "privileged_child_verified": child_verified,
            "transition": transition_status,
        }],
        (
            ("status", "Workflow status"),
            ("attempted", "Attempted"),
            ("privileged_child_verified", "Privileged child verified"),
            ("transition", "Privilege transition"),
        ),
        empty_message="No child workflow metadata available.",
    )
    privilege_contexts_table = _render_table(
        privilege_contexts,
        (
            ("identifier", "Context ID"),
            ("parent_context_id", "Parent context ID"),
            ("uid", "UID"),
            ("euid", "Effective UID"),
            ("gid", "GID"),
            ("egid", "Effective GID"),
            ("verified", "Identity verified"),
            ("verification_method", "Verification method"),
        ),
        empty_message="No privilege contexts recorded.",
    )

    summary_items = (
        ("Observations", summary.observations),
        ("Evidence records", summary.evidence),
        ("Active facts", summary.active_facts),
        ("Derived facts", summary.derived_facts),
        ("Assessment findings", summary.findings),
        ("Coverage categories", summary.coverage_categories),
        ("Limitations", summary.limitations),
        ("Contradictions", summary.contradictions),
    )

    metric_cards = "".join(
        '<div class="metric">'
        f'<span class="metric-number">{count}</span>'
        f'<span class="metric-label">{_display(label)}</span>'
        "</div>"
        for label, count in summary_items
    )

    coverage_table = _render_table(
        coverage,
        (
            ("category", "Category"),
            ("attempted", "Attempted"),
            ("successful", "Successful"),
            ("skipped", "Skipped"),
            ("blocked", "Blocked"),
            ("failed", "Failed"),
            ("limitations", "Limitations"),
        ),
        empty_message="No collection coverage records available.",
    )

    limitations_table = _render_table(
        limitations,
        (
            ("category", "Category"),
            ("description", "Description"),
            ("reason", "Reason"),
            ("action_id", "Action ID"),
        ),
        empty_message="No explicit collection limitations recorded.",
    )

    contradictions_table = _render_table(
        contradictions,
        (
            ("subject", "Subject"),
            ("predicate", "Predicate"),
            ("conflicting_fact_ids", "Conflicting facts"),
            ("resolved", "Resolved"),
            ("explanation", "Explanation"),
        ),
        empty_message="No contradictions recorded.",
    )

    facts_table = _render_table(
        facts,
        (
            ("subject", "Subject"),
            ("predicate", "Predicate"),
            ("value", "Value"),
            ("status", "Origin"),
            ("validation", "Validation"),
            ("active", "Active"),
            ("identifier", "Fact ID"),
        ),
        empty_message="No facts recorded.",
    )

    observations_table = _render_table(
        observations,
        (
            ("category", "Category"),
            ("subject", "Subject"),
            ("attribute", "Attribute"),
            ("value", "Value"),
            ("validation", "Validation"),
            ("source", "Source provenance (including privilege context)"),
            ("identifier", "Observation ID"),
        ),
        empty_message="No observations recorded.",
    )

    actions_table = _render_table(
        actions,
        (
            ("name", "Action"),
            ("purpose", "Purpose"),
            ("approved", "Approved"),
            ("identifier", "Action ID"),
        ),
        empty_message="No inspection actions recorded.",
    )

    executions_table = _render_table(
        executions,
        (
            ("action_id", "Action ID"),
            ("status", "Status"),
            ("failure_category", "Failure category"),
            ("reason", "Reason"),
        ),
        empty_message="No execution records available.",
    )

    human_inventory = _render_intelligence(observations, facts, justifications)

    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline';
               img-src 'none'; script-src 'none';
               connect-src 'none'; object-src 'none';
               base-uri 'none'; form-action 'none'">
<title>EnvSight — Environment Intelligence Report</title>
<style>
:root {
  color-scheme: dark;
  --bg: #0b1220;
  --panel: #121d30;
  --panel-soft: #18263b;
  --text: #e7edf6;
  --muted: #aab8ca;
  --border: #2a3b53;
  --accent: #7dd3fc;
  --accent-soft: #123449;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font: 15px/1.65 system-ui, -apple-system,
        BlinkMacSystemFont, "Segoe UI", sans-serif;
}
main {
  width: min(1180px, calc(100% - 36px));
  margin: 0 auto;
  padding: 36px 0 80px;
}
header { margin-bottom: 28px; }
.brand {
  color: var(--accent);
  font-size: 13px;
  font-weight: 750;
  letter-spacing: .16em;
  text-transform: uppercase;
}
h1 {
  font-size: clamp(27px, 4vw, 42px);
  line-height: 1.2;
  margin: 12px 0;
}
h2 { font-size: 21px; margin: 0 0 18px; }
h3 { font-size: 17px; margin: 0; }
p { margin: 10px 0; }
.subtitle, .muted { color: var(--muted); }
.metadata {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin: 22px 0;
}
.metadata span {
  background: var(--panel-soft);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 11px;
  overflow-wrap: anywhere;
}
.metrics {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
  gap: 12px;
  margin: 24px 0;
}
.metric {
  display: flex;
  flex-direction: column;
  padding: 18px;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
}
.metric-number {
  font-size: 28px;
  font-weight: 750;
  color: var(--accent);
}
.metric-label { color: var(--muted); font-size: 13px; }
section {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 13px;
  padding: 23px;
  margin: 20px 0;
}
.notice {
  border-left: 3px solid var(--accent);
  background: var(--accent-soft);
  padding: 11px 14px;
  color: var(--text);
}
.empty { color: var(--muted); }
.table-scroll { overflow-x: auto; }
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 13px;
}
th, td {
  padding: 10px 12px;
  border-bottom: 1px solid var(--border);
  text-align: left;
  vertical-align: top;
  overflow-wrap: anywhere;
  max-width: 400px;
}
th {
  color: var(--accent);
  font-weight: 700;
  white-space: nowrap;
}
.finding {
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--panel-soft);
  padding: 18px;
  margin: 14px 0;
  overflow-wrap: anywhere;
}
.finding-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 14px;
}
.state {
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 3px 8px;
  font-size: 12px;
  white-space: nowrap;
  color: var(--accent);
}
.component { color: var(--muted); font-size: 13px; }
.finding-details {
  display: grid;
  grid-template-columns: minmax(100px, 145px) minmax(0, 1fr);
  gap: 8px 14px;
  font-size: 13px;
}
dt { color: var(--accent); font-weight: 650; }
dd { margin: 0; overflow-wrap: anywhere; }
footer {
  color: var(--muted);
  text-align: center;
  padding: 25px;
  font-size: 13px;
}
@media (max-width: 600px) {
  main { width: min(100% - 20px, 1180px); }
  section { padding: 15px; }
  .finding-details { grid-template-columns: 1fr; }
  .finding-top { flex-wrap: wrap; }
}
@media print {
  :root {
    color-scheme: light;
    --bg: white;
    --panel: white;
    --panel-soft: #f4f7fb;
    --text: #172234;
    --muted: #465568;
    --border: #d5dce5;
    --accent: #12577b;
    --accent-soft: #e7f4fa;
  }
  body { font-size: 12px; }
  section, .finding { break-inside: avoid; }
}
.inventory-group { border-top: 1px solid var(--border); padding: 20px 0; }
.inventory-group h3 { margin-bottom: 12px; }
.count { color: var(--muted); font-size: 13px; font-weight: normal; }
.inventory-items { display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,350px),1fr)); gap: 10px; }
.inventory-item, .reasoning-card { border: 1px solid var(--border); border-radius: 10px; background: var(--panel-soft); padding: 14px; min-width: 0; overflow-wrap: anywhere; }
.item-main { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
.item-name { font-weight: 650; }
.item-value { color: var(--accent); overflow-wrap: anywhere; }
.item-subject { color: var(--muted); font-size: 12px; margin: 4px 0; }
.explanation { font-size: 13px; line-height: 1.6; }
.technical { margin-top: 10px; font-size: 12px; }
.technical summary { color: var(--accent); cursor: pointer; }
.technical-grid { display: grid; grid-template-columns: minmax(100px, 170px) minmax(0,1fr); gap: 7px 12px; margin: 12px 0 0; }
.detail-row { display: contents; }
.technical-grid dd { overflow-wrap: anywhere; }
.reasoning-card { margin: 12px 0; }
@media print { .technical:not([open]) { display: none; } }
</style>
</head>
<body>
<main>
<header>
<div class="brand">EnvSight / Intelligence Report</div>
<h1>Recursive Environment Intelligence</h1>
<p class="subtitle">
Assemble scattered pieces to reveal the bigger picture.
</p>
<div class="metadata">
<span>Run: """ + _display(summary.run_id) + """</span>
<span>Profile: """ + _display(summary.profile) + """</span>
<span>Operation: """ + _display(summary.operation) + """</span>
<span>Started: """ + _display(
        dataset.get("started_at")
    ) + """</span>
<span>Finished: """ + _display(
        dataset.get("finished_at")
    ) + """</span>
</div>
<p class="notice">
This report describes evidence available during the analysis.
Candidates and unverified conclusions are not demonstrated
vulnerabilities. Missing data does not establish absence of risk.
</p>
</header>
<div class="metrics">""" + metric_cards + """</div>
""" + human_inventory + """
<section>
<h2>Security Assessment Findings</h2>
""" + _render_findings(findings) + """
</section>
<section>
<h2>Collection Coverage</h2>
""" + coverage_table + """
</section>
<section>
<h2>Coverage Limitations</h2>
""" + limitations_table + """
</section>
<section>
<h2>Contradictions</h2>
""" + contradictions_table + """
</section>
<section>
<details><summary>Fact Records (Technical Appendix)</summary>
<p class="muted">The full fact set is available in report.json. This is a bounded audit preview.</p>
""" + facts_table + """
</details>
</section>
<section>
<h2>Privilege Contexts</h2>
 <p class="muted">Each context describes a process identity. A verified
 identity or effective UID of zero does not establish a privilege transition.</p>
 """ + privilege_contexts_table + """
</section>
<section>
<h2>Authenticated Child Workflow</h2>
 <p class="muted">Child evidence is distinct from parent evidence.
 Workflow status is reported, not inferred from the execution profile.</p>
 """ + child_workflow_table + """
</section>
<section>
<details><summary>Observation Records (Technical Appendix)</summary>
 """ + observations_table + """
</details>
</section>
<section>
<h2>Inspection Actions</h2>
""" + actions_table + """
</section>
<section>
<h2>Execution Outcomes</h2>
""" + executions_table + """
</section>
<footer>
EnvSight — Recursive Environment Intelligence Engine.
Offline, evidence-driven analysis.
<br>
Detailed provenance and remaining records are available
in the accompanying report.json.
</footer>
</main>
</body>
</html>
"""


def _validate_output_root(path: Path) -> Path:
    """
    Validate an output root without silently changing its scope.

    The root may be created by the caller or already exist.
    The report writer does not follow a symlink at the final
    output-root component.
    """
    root = path.absolute()

    if root.is_symlink():
        raise ReportError(
            "The report output root must not be a symlink."
        )

    if root.exists() and not root.is_dir():
        raise ReportError(
            "The report output root is not a directory."
        )

    return root


def _create_run_directory(output_root: Path) -> Path:
    """
    Allocate a unique report directory using atomic mkdir.

    Existing run directories are never reused or overwritten.
    """
    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%SZ")

    for _ in range(MAX_REPORT_DIRECTORY_ATTEMPTS):
        suffix = secrets.token_hex(6)
        candidate = output_root / (
            f"envsight-{timestamp}-{suffix}"
        )

        try:
            candidate.mkdir(mode=0o700)
            return candidate
        except FileExistsError:
            continue

    raise ReportError(
        "Unable to allocate a unique report directory."
    )


def _write_new_file(
    path: Path,
    content: bytes,
) -> None:
    """
    Create a new report file without following an existing link.

    O_EXCL prevents overwriting a preexisting file.
    O_NOFOLLOW is used where supported.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL

    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW

    descriptor = os.open(
        path,
        flags,
        0o600,
    )

    try:
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = -1
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


class ReportWriter:
    """
    Generate a unique pair of offline EnvSight reports.

    Each invocation creates a fresh run directory and writes
    exactly two files inside it.

    Report generation does not modify the AnalysisDataset.
    """

    def __init__(
        self,
        *,
        output_root: str | Path = "reports",
        max_json_bytes: int = MAX_REPORT_JSON_BYTES,
    ) -> None:
        """Configure the report destination and JSON size limit."""
        if max_json_bytes <= 0:
            raise ValueError(
                "max_json_bytes must be positive."
            )

        self.output_root = Path(output_root)
        self.max_json_bytes = max_json_bytes

    def write(
        self,
        dataset: AnalysisDataset,
    ) -> ReportPaths:
        """
        Write the self-contained HTML and structured JSON reports.

        The JSON payload is serialized once and used as the
        source for HTML rendering. This ensures both outputs
        represent the same sanitized analysis snapshot.

        A failed write removes the newly allocated run
        directory on a best-effort basis.

        Report output is not uploaded or transmitted anywhere.
        """
        if not isinstance(dataset, AnalysisDataset):
            raise TypeError(
                "ReportWriter requires an AnalysisDataset."
            )

        serialized = to_json_compatible(dataset)

        if not isinstance(serialized, dict):
            raise ReportError(
                "The analysis dataset could not be serialized."
            )

        sanitized = _sanitize(serialized)

        json_text = json.dumps(
            sanitized,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"

        json_bytes = json_text.encode("utf-8")

        if len(json_bytes) > self.max_json_bytes:
            raise ReportError(
                "The JSON report exceeds the configured size limit."
            )

        summary = _summary(sanitized)
        html_text = _render_html(sanitized, summary)
        html_bytes = html_text.encode("utf-8")

        root = _validate_output_root(self.output_root)

        # The caller controls the destination. Creation is
        # restricted to a dedicated output directory.
        root.mkdir(
            parents=True,
            exist_ok=True,
            mode=0o700,
        )

        root = _validate_output_root(root)
        run_directory = _create_run_directory(root)

        html_path = run_directory / "index.html"
        json_path = run_directory / "report.json"

        try:
            _write_new_file(json_path, json_bytes)
            _write_new_file(html_path, html_bytes)
        except Exception as error:
            # Only remove the directory allocated by this
            # invocation, never a preexisting run directory.
            try:
                shutil.rmtree(run_directory)
            except OSError:
                pass

            raise ReportError(
                "Report generation failed; incomplete output "
                "was cleaned up where possible."
            ) from error

        return ReportPaths(
            directory=run_directory,
            html_path=html_path,
            json_path=json_path,
        )


def write_reports(
    dataset: AnalysisDataset,
    *,
    output_root: str | Path = "reports",
) -> ReportPaths:
    """
    Convenience entry point for the reporting subsystem.

    Returns the paths to the two newly generated report files.
    """
    writer = ReportWriter(output_root=output_root)
    return writer.write(dataset)
