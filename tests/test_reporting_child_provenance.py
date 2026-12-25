"""Regression tests for offline reporting of authenticated child provenance.

Synthetic data only: these tests never launch children or elevate privileges.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from envsight.models import AnalysisDataset, OperationalProfile, PrivilegeContext
from envsight.reporting import (
    ReportError,
    ReportWriter,
    _render_html,
    _sanitize,
    _summary,
)


def _dataset(*, status="verified_child", child_euid=0):
    dataset = AnalysisDataset(
        schema_version="1.0",
        run_id="report-child-test",
        profile=OperationalProfile.EXTENDED,
        operation="assess-privesc",
        started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:00:01Z",
    )
    dataset.privilege_contexts.extend([
        PrivilegeContext(
            identifier="parent-context", uid=1000, euid=1000,
            gid=1000, egid=1000, groups=(), verified=True,
            verification_method="test_parent",
        ),
        PrivilegeContext(
            identifier="child-context", uid=child_euid, euid=child_euid,
            gid=1000, egid=1000, groups=(), verified=True,
            verification_method="test_child", parent_context_id="parent-context",
        ),
    ])
    dataset.metadata.update({
        "privileged_transition_demonstrated": False,
        "child_workflow": {
            "status": status,
            "attempted": status != "not_configured",
            "privileged_child_verified": status == "verified_child" and child_euid == 0,
            "privilege_transition_demonstrated": False,
        },
    })
    return dataset


def _html_from_mapping(payload):
    sanitized = _sanitize(payload)
    return _render_html(sanitized, _summary(sanitized))


def test_html_contains_contexts_and_parent_relationship():
    dataset = _dataset()
    from envsight.models import to_json_compatible
    html = _html_from_mapping(to_json_compatible(dataset))
    assert "Privilege Contexts" in html
    assert "parent-context" in html
    assert "child-context" in html
    assert "test_child" in html
    assert "Effective UID" in html


def test_html_reports_child_workflow_without_claiming_transition():
    from envsight.models import to_json_compatible
    html = _html_from_mapping(to_json_compatible(_dataset()))
    assert "Authenticated Child Workflow" in html
    assert "verified_child" in html
    assert "Not demonstrated" in html
    assert "does not establish a privilege transition" in html


@pytest.mark.parametrize("status", ["not_configured", "blocked", "failed", "verified_child"])
def test_workflow_status_is_rendered_verbatim(status):
    from envsight.models import to_json_compatible
    html = _html_from_mapping(to_json_compatible(_dataset(status=status)))
    assert status in html
    assert "Not demonstrated" in html


def test_missing_workflow_metadata_is_not_interpreted_as_success():
    html = _html_from_mapping({"metadata": {}, "privilege_contexts": []})
    assert "not_reported" in html
    assert "Not demonstrated" in html
    assert "No privilege contexts recorded" in html


def test_untrusted_child_status_is_escaped():
    html = _html_from_mapping({
        "metadata": {"child_workflow": {"status": '<script>alert("x")</script>'}},
        "privilege_contexts": [],
    })
    assert '<script>alert("x")</script>' not in html
    assert "&lt;script&gt;" in html


def test_untrusted_context_values_are_escaped():
    html = _html_from_mapping({
        "metadata": {},
        "privilege_contexts": [{"identifier": '<img src=x onerror=alert(1)>'}],
    })
    assert '<img src=x onerror=alert(1)>' not in html
    assert "&lt;img" in html


def test_sensitive_child_metadata_is_redacted():
    html = _html_from_mapping({
        "metadata": {"child_workflow": {"status": "password=secret-value"}},
        "privilege_contexts": [{"identifier": "child-context", "verification_method": "Bearer abc123"}],
    })
    assert "secret-value" not in html
    assert "abc123" not in html
    assert "[REDACTED]" in html


def test_observation_table_displays_child_provenance():
    html = _html_from_mapping({
        "metadata": {}, "privilege_contexts": [],
        "observations": [{
            "identifier": "observation-child", "category": "child_process_security",
            "subject": "child-process:43210:123456", "attribute": "NoNewPrivs",
            "value": "1", "validation": "verified",
            "source": {
                "source_type": "authenticated_child_procfs",
                "locator": "/proc/self/status",
                "collector": "child_process_security_status",
                "privilege_context_id": "child-context",
            },
        }],
    })
    assert "observation-child" in html
    assert "child-context" in html
    assert "authenticated_child_procfs" in html


def test_report_writer_outputs_two_offline_files(tmp_path):
    dataset = _dataset()
    paths = ReportWriter(output_root=tmp_path).write(dataset)
    assert paths.directory.parent == tmp_path
    assert {p.name for p in paths.directory.iterdir()} == {"index.html", "report.json"}
    html = paths.html_path.read_text(encoding="utf-8")
    payload = json.loads(paths.json_path.read_text(encoding="utf-8"))
    assert "Privilege Contexts" in html
    assert "Authenticated Child Workflow" in html
    assert "<script" not in html.lower()
    assert payload["metadata"]["child_workflow"]["privilege_transition_demonstrated"] is False
    assert len(payload["privilege_contexts"]) == 2


def test_report_writer_never_overwrites_previous_run(tmp_path):
    writer = ReportWriter(output_root=tmp_path)
    first = writer.write(_dataset())
    second = writer.write(_dataset())
    assert first.directory != second.directory
    assert first.html_path.is_file() and second.html_path.is_file()


def test_report_writer_rejects_oversized_payload_without_creating_run(tmp_path):
    writer = ReportWriter(output_root=tmp_path, max_json_bytes=32)
    with pytest.raises(ReportError):
        writer.write(_dataset())
    assert not list(tmp_path.glob("envsight-*"))


def test_report_writer_does_not_mutate_input_dataset(tmp_path):
    dataset = _dataset()
    original_metadata = json.dumps(dataset.metadata, sort_keys=True)
    original_contexts = tuple(dataset.privilege_contexts)
    ReportWriter(output_root=tmp_path).write(dataset)
    assert json.dumps(dataset.metadata, sort_keys=True) == original_metadata
    assert tuple(dataset.privilege_contexts) == original_contexts


def test_html_is_bounded_for_large_context_list():
    payload = {
        "metadata": {},
        "privilege_contexts": [
            {"identifier": f"ctx-{i:04d}"} for i in range(510)
        ],
    }
    html = _html_from_mapping(payload)
    assert "ctx-0000" in html
    assert "ctx-0499" in html
    assert "ctx-0509" not in html
    assert "Showing 500 of 510 records" in html
