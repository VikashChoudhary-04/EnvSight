"""Bounded collection through one authenticated, independently checked child.

This module neither launches a child nor authorizes elevation. Results remain
untrusted unless the kernel identity is stable around the same-session request
and the returned procfs identity fields agree with that identity.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Mapping

from .child_identity import (
    ChildIdentityError,
    VerifiedChildIdentity,
    identity_still_matches,
    verify_child_identity,
)
from .child_launcher import LaunchedChild
from .privileged_session import SessionError, SessionMessage

_ALLOWED_OPERATION = "process_security_status"
_DECIMAL = re.compile(r"[0-9]+\Z")
_ALLOWED_FIELDS = frozenset({
    "Name", "State", "Pid", "PPid", "Uid", "Gid", "Groups",
    "NoNewPrivs", "Seccomp", "Seccomp_filters", "CapInh", "CapPrm",
    "CapEff", "CapBnd", "CapAmb",
})
_MAX_FIELD_LENGTH = 256


class ChildCollectionError(Exception):
    """Collection could not be authenticated or validated; reject its output."""


@dataclass(frozen=True, slots=True)
class VerifiedChildCollection:
    """A fixed child procfs observation tied to stable kernel identity."""

    operation: str
    identity: VerifiedChildIdentity
    request_id: str
    fields: Mapping[str, str]
    source: str
    privileged: bool


def _four_ids(value: str) -> tuple[int, int, int, int]:
    parts = value.split()
    if len(parts) != 4 or any(_DECIMAL.fullmatch(part) is None for part in parts):
        raise ChildCollectionError("Malformed child credential field.")
    return tuple(int(part) for part in parts)  # type: ignore[return-value]


def _validate_result(
    payload: Mapping[str, object], identity: VerifiedChildIdentity
) -> dict[str, str]:
    if set(payload) != {"operation", "fields", "source", "collector_pid"}:
        raise ChildCollectionError("Unexpected collection result fields.")
    if payload["operation"] != _ALLOWED_OPERATION or payload["source"] != "/proc/self/status":
        raise ChildCollectionError("Unapproved collection source.")
    if type(payload["collector_pid"]) is not int or payload["collector_pid"] != identity.pid:
        raise ChildCollectionError("Collector process differs from verified child.")
    fields = payload["fields"]
    if not isinstance(fields, dict) or len(fields) > len(_ALLOWED_FIELDS) or not set(fields).issubset(_ALLOWED_FIELDS):
        raise ChildCollectionError("Invalid collection fields.")
    if any(
        not isinstance(k, str) or not isinstance(v, str) or len(v) > _MAX_FIELD_LENGTH
        for k, v in fields.items()
    ):
        raise ChildCollectionError("Malformed collection field values.")
    required = {"Pid", "Uid", "Gid", "CapEff", "NoNewPrivs", "Seccomp"}
    if not required.issubset(fields):
        raise ChildCollectionError("Required security fields are missing.")
    if fields["Pid"] != str(identity.pid):
        raise ChildCollectionError("Collected process PID differs from verified child.")
    if _four_ids(fields["Uid"]) != (
        identity.uid, identity.euid, identity.suid, identity.fsuid
    ):
        raise ChildCollectionError("Collected UID values differ from kernel verification.")
    if _four_ids(fields["Gid"]) != (
        identity.gid, identity.egid, identity.sgid, identity.fsgid
    ):
        raise ChildCollectionError("Collected GID values differ from kernel verification.")
    for name in ("NoNewPrivs", "Seccomp"):
        if _DECIMAL.fullmatch(fields[name]) is None:
            raise ChildCollectionError("Malformed process security setting.")
    if re.fullmatch(r"[0-9a-fA-F]+", fields["CapEff"]) is None:
        raise ChildCollectionError("Malformed effective capability mask.")
    return dict(fields)


def collect_child_process_status(child: LaunchedChild) -> VerifiedChildCollection:
    """Collect one fixed operation, verifying the same child before and after.

    The caller must independently authorize and launch the child. Any failure
    closes the child session; no partial result is returned. This check binds
    the result to the peer and its kernel identity at the two check points,
    but cannot rule out a transient identity change between them. It is not
    proof of a privilege transition from an earlier parent identity.
    """
    if not isinstance(child, LaunchedChild):
        raise TypeError("An authenticated launched child is required.")
    if child.closed:
        raise ChildCollectionError("Child session is closed.")
    try:
        identity = verify_child_identity(child.session, expected_pid=child.pid)
        request_id = uuid.uuid4().hex
        child.session.send(SessionMessage("collection_request", request_id, {
            "operation": _ALLOWED_OPERATION
        }))
        response = child.session.receive()
        if response.request_id != request_id or response.kind != "collection_result":
            raise ChildCollectionError("Unmatched or unsuccessful child response.")
        if not identity_still_matches(child.session, identity):
            raise ChildCollectionError("Child kernel identity changed during collection.")
        fields = _validate_result(response.payload, identity)
        return VerifiedChildCollection(
            operation=_ALLOWED_OPERATION,
            identity=identity,
            request_id=request_id,
            fields=fields,
            source="/proc/self/status",
            privileged=identity.euid == 0,
        )
    except (SessionError, ChildIdentityError, OSError, ValueError, TypeError) as exc:
        raise ChildCollectionError("Child collection could not be verified.") from exc
    finally:
        # One request per child: eliminate replay and post-verification reuse.
        child.close()
