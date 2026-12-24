"""Security-boundary tests for fixed, authenticated child status collection.

All tests are offline and non-elevating. No privileged command is launched.
"""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest

from envsight import child_collection as module
from envsight.child_identity import ChildIdentityError, VerifiedChildIdentity
from envsight.privileged_session import SessionMessage, SessionProtocolError


@pytest.fixture
def identity():
    return VerifiedChildIdentity(
        pid=12345, uid=1000, euid=1000, suid=1000, fsuid=1000,
        gid=1000, egid=1000, sgid=1000, fsgid=1000, start_time_ticks=98765,
    )


@pytest.fixture
def fields(identity):
    return {
        "Pid": str(identity.pid), "Uid": "1000 1000 1000 1000",
        "Gid": "1000 1000 1000 1000", "CapEff": "0000000000000000",
        "NoNewPrivs": "1", "Seccomp": "2", "Name": "python3",
    }


@pytest.fixture
def payload(identity, fields):
    return {
        "operation": "process_security_status", "source": "/proc/self/status",
        "collector_pid": identity.pid, "fields": dict(fields),
    }


@pytest.fixture
def child():
    fake = Mock()
    fake.pid = 12345
    fake.closed = False
    fake.session = Mock()
    fake.session.send.return_value = None
    with patch.object(module, "LaunchedChild", new=type(fake)):
        yield fake


def test_valid_result_preserves_only_reviewed_fields(payload, identity):
    assert module._validate_result(payload, identity) == payload["fields"]


def test_valid_result_is_defensive_copy(payload, identity):
    result = module._validate_result(payload, identity)
    result["Pid"] = "0"
    assert payload["fields"]["Pid"] == str(identity.pid)


@pytest.mark.parametrize("key,value", [
    ("operation", "arbitrary_read"),
    ("source", "/etc/shadow"),
    ("collector_pid", 99),
    ("collector_pid", True),
    ("collector_pid", "12345"),
])
def test_rejects_unapproved_metadata(payload, identity, key, value):
    payload[key] = value
    with pytest.raises(module.ChildCollectionError):
        module._validate_result(payload, identity)


@pytest.mark.parametrize("key", ["operation", "fields", "source", "collector_pid"])
def test_rejects_missing_payload_keys(payload, identity, key):
    del payload[key]
    with pytest.raises(module.ChildCollectionError):
        module._validate_result(payload, identity)


def test_rejects_extra_payload_key(payload, identity):
    payload["unexpected"] = "value"
    with pytest.raises(module.ChildCollectionError):
        module._validate_result(payload, identity)


@pytest.mark.parametrize("bad_fields", [None, [], "hello", {"Unknown": "value"}])
def test_rejects_invalid_field_container(payload, identity, bad_fields):
    payload["fields"] = bad_fields
    with pytest.raises(module.ChildCollectionError):
        module._validate_result(payload, identity)


@pytest.mark.parametrize("key", ["Pid", "Uid", "Gid", "CapEff", "NoNewPrivs", "Seccomp"])
def test_rejects_missing_required_field(payload, identity, key):
    del payload["fields"][key]
    with pytest.raises(module.ChildCollectionError):
        module._validate_result(payload, identity)


@pytest.mark.parametrize("key,value", [
    ("Pid", "999"), ("Uid", "0 0 0 0"), ("Gid", "0 0 0 0"),
    ("Uid", "1000 1000"), ("Gid", "1000 x 1000 1000"),
    ("CapEff", "not-hex"), ("NoNewPrivs", "yes"), ("Seccomp", "-1"),
    ("Name", "a" * 257), ("Name", 42),
])
def test_rejects_malformed_security_field(payload, identity, key, value):
    payload["fields"][key] = value
    with pytest.raises(module.ChildCollectionError):
        module._validate_result(payload, identity)


def test_effective_root_requires_kernel_identity(payload, identity):
    root = replace(identity, uid=0, euid=0, suid=0, fsuid=0, gid=0, egid=0, sgid=0, fsgid=0)
    payload["fields"]["Uid"] = "0 0 0 0"
    payload["fields"]["Gid"] = "0 0 0 0"
    assert module._validate_result(payload, root)["Uid"] == "0 0 0 0"
    with pytest.raises(module.ChildCollectionError):
        module._validate_result(payload, identity)


def test_rejects_wrong_child_type():
    with pytest.raises(TypeError):
        module.collect_child_process_status(object())


def test_rejects_closed_child(child):
    child.closed = True
    with pytest.raises(module.ChildCollectionError, match="closed"):
        module.collect_child_process_status(child)
    child.session.send.assert_not_called()


def _run(child, identity, payload, *, response_kind="collection_result", response_id=None, stable=True):
    with (
        patch.object(module, "verify_child_identity", return_value=identity),
        patch.object(module, "identity_still_matches", return_value=stable),
        patch.object(module.uuid, "uuid4") as uuid4,
    ):
        uuid4.return_value.hex = "test-request"
        child.session.receive.return_value = SessionMessage(
            response_kind, response_id or "test-request", payload
        )
        return module.collect_child_process_status(child)


def test_success_binds_request_and_closes(child, identity, payload):
    result = _run(child, identity, payload)
    assert result.operation == "process_security_status"
    assert result.request_id == "test-request"
    assert result.identity == identity
    assert result.source == "/proc/self/status"
    assert result.privileged is False
    child.session.send.assert_called_once()
    message = child.session.send.call_args.args[0]
    assert message.kind == "collection_request"
    assert message.request_id == result.request_id
    assert message.payload == {"operation": "process_security_status"}
    child.close.assert_called_once()


def test_verified_root_result_is_marked_privileged(child, identity, payload):
    root = replace(identity, uid=0, euid=0, suid=0, fsuid=0, gid=0, egid=0, sgid=0, fsgid=0)
    payload["fields"]["Uid"] = "0 0 0 0"
    payload["fields"]["Gid"] = "0 0 0 0"
    assert _run(child, root, payload).privileged is True


@pytest.mark.parametrize("kind,request_id", [
    ("error", "test-request"),
    ("collection_result", "wrong-request"),
    ("identity", "test-request"),
])
def test_rejects_wrong_response_and_closes(child, identity, payload, kind, request_id):
    with pytest.raises(module.ChildCollectionError):
        _run(child, identity, payload, response_kind=kind, response_id=request_id)
    child.close.assert_called_once()


def test_rejects_identity_change_and_closes(child, identity, payload):
    with pytest.raises(module.ChildCollectionError, match="changed"):
        _run(child, identity, payload, stable=False)
    child.close.assert_called_once()


def test_rejects_unverified_payload_and_closes(child, identity, payload):
    payload["fields"]["Uid"] = "0 0 0 0"
    with pytest.raises(module.ChildCollectionError):
        _run(child, identity, payload)
    child.close.assert_called_once()


def test_identity_verification_error_closes(child):
    with patch.object(module, "verify_child_identity", side_effect=ChildIdentityError("unavailable")):
        with pytest.raises(module.ChildCollectionError):
            module.collect_child_process_status(child)
    child.close.assert_called_once()


def test_protocol_failure_closes(child, identity):
    with patch.object(module, "verify_child_identity", return_value=identity):
        child.session.send.side_effect = SessionProtocolError("closed")
        with pytest.raises(module.ChildCollectionError):
            module.collect_child_process_status(child)
    child.close.assert_called_once()
