"""Conservatively attach isolated child evidence to an EnvSight dataset.

This is a trusted application-internal presentation boundary, NOT an
authentication boundary. Callers must obtain ChildWorkflowResult directly from
collect_authorized_child_evidence; Python dataclasses are not unforgeable proof.
No child is launched, no authorization is granted, and no privilege transition
is demonstrated here. The original dataset and evidence stores are unchanged.
"""

from __future__ import annotations

from copy import copy
from dataclasses import fields

from .child_evidence import ChildEvidenceResult
from .child_orchestration import ChildWorkflowResult, ChildWorkflowState
from .models import AnalysisDataset, FactStatus, ValidationState

_ALLOWED_ATTRIBUTES = frozenset({
    "Pid", "Uid", "Gid", "Groups", "NoNewPrivs", "Seccomp",
    "Seccomp_filters", "CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb",
})


class ChildDatasetIntegrationError(ValueError):
    """Child records cannot safely be attached to the analysis dataset."""


def _reject(message: str) -> None:
    raise ChildDatasetIntegrationError(message)


def _unique_ids(values: tuple[str, ...], label: str) -> set[str]:
    if not isinstance(values, tuple) or not values or any(
        not isinstance(item, str) or not item for item in values
    ):
        _reject(f"Invalid child {label} references.")
    identifiers = set(values)
    if len(identifiers) != len(values):
        _reject(f"Duplicate child {label} references.")
    return identifiers


def attach_verified_child_evidence(
    *, dataset: AnalysisDataset, workflow_result: ChildWorkflowResult
) -> AnalysisDataset:
    """Return a new dataset containing one validated, isolated child collection.

    The input dataset is not modified, including when validation fails. This
    function does not merge stores or rerun recursive reasoning. It only adds
    validated child observations, normalized evidence, observed facts, and the
    child privilege context for downstream reporting.
    """
    if not isinstance(dataset, AnalysisDataset):
        raise TypeError("An AnalysisDataset is required.")
    if not isinstance(workflow_result, ChildWorkflowResult):
        raise TypeError("A trusted child workflow result is required.")
    if workflow_result.state is not ChildWorkflowState.VERIFIED_CHILD:
        _reject("Child workflow was not verified.")
    if workflow_result.privilege_transition_demonstrated is not False:
        _reject("Privilege transition claims are not supported.")

    store = workflow_result.evidence_store
    result = workflow_result.evidence_result
    from .evidence import EvidenceStore
    if not isinstance(store, EvidenceStore) or not isinstance(result, ChildEvidenceResult):
        _reject("Authenticated child evidence is unavailable.")
    if result.privilege_transition_demonstrated is not False:
        _reject("Child collection cannot demonstrate a privilege transition.")
    context = result.privilege_context
    if not context.verified or not context.verification_method:
        _reject("Child privilege context is unverified.")
    if not context.parent_context_id or not any(
        item.identifier == context.parent_context_id for item in dataset.privilege_contexts
    ):
        _reject("Child context has no matching parent context in the dataset.")
    if any(item.identifier == context.identifier for item in dataset.privilege_contexts):
        _reject("Child privilege context is already present.")
    if result.privileged_child_verified is not (context.euid == 0):
        _reject("Child privileged status contradicts verified identity.")
    if not isinstance(result.collection_request_id, str) or not result.collection_request_id:
        _reject("Child collection request identifier is missing.")

    observation_ids = _unique_ids(result.observation_ids, "observation")
    evidence_ids = _unique_ids(result.evidence_ids, "evidence")
    fact_ids = _unique_ids(result.fact_ids, "fact")
    if not (len(observation_ids) == len(evidence_ids) == len(fact_ids)):
        _reject("Child record reference counts differ.")
    if len(observation_ids) > len(_ALLOWED_ATTRIBUTES):
        _reject("Child collection exceeds the approved field count.")

    snapshot = store.snapshot()
    if any(snapshot.get(key) for key in (
        "justifications", "contradictions", "withdrawn_observation_ids",
        "withdrawn_evidence_ids", "withdrawn_justification_ids",
    )):
        _reject("Child collection contains unsupported or withdrawn records.")
    if set(snapshot.get("active_evidence_ids", ())) != evidence_ids:
        _reject("Child evidence is not fully active.")
    if {item["identifier"] for item in snapshot["observations"]} != observation_ids:
        _reject("Child observation references do not match isolated storage.")
    if {item["identifier"] for item in snapshot["evidence"]} != evidence_ids:
        _reject("Child evidence references do not match isolated storage.")
    if {item["identifier"] for item in snapshot["facts"]} != fact_ids:
        _reject("Child fact references do not match isolated storage.")

    observations = [store.get_observation(identifier) for identifier in sorted(observation_ids)]
    evidence = [store.get_evidence(identifier) for identifier in sorted(evidence_ids)]
    facts = [store.get_fact(identifier) for identifier in sorted(fact_ids)]
    if any(item is None for item in (*observations, *evidence, *facts)):
        _reject("Child records disappeared during integration.")

    expected_subject = None
    attributes: set[str] = set()
    for observation in observations:
        source = observation.source
        if (
            observation.category != "child_process_security"
            or observation.attribute not in _ALLOWED_ATTRIBUTES
            or observation.attribute in attributes
            or observation.validation is not ValidationState.VERIFIED
            or source.source_type != "authenticated_child_procfs"
            or source.locator != "/proc/self/status"
            or source.collector != "child_process_security_status"
            or source.privilege_context_id != context.identifier
            or source.action_id is not None
        ):
            _reject("Child observation has invalid provenance or validation.")
        attributes.add(observation.attribute)
        if expected_subject is None:
            expected_subject = observation.subject
        if observation.subject != expected_subject:
            _reject("Child observations reference different processes.")
    if not expected_subject or not expected_subject.startswith("child-process:"):
        _reject("Child process subject is invalid.")
    parts = expected_subject.split(":")
    if len(parts) != 3 or parts[1] != str(next(
        (ob.value for ob in observations if ob.attribute == "Pid"), ""
    )) or not parts[2].isdigit():
        _reject("Child process identity is inconsistent.")
    if not {"Pid", "Uid", "Gid", "CapEff", "NoNewPrivs", "Seccomp"}.issubset(attributes):
        _reject("Required child security observations are missing.")

    observations_by_id = {item.identifier: item for item in observations}
    evidence_by_id = {item.identifier: item for item in evidence}
    for item in evidence:
        if len(item.observation_ids) != 1 or item.observation_ids[0] not in observation_ids:
            _reject("Child evidence has unexpected observation support.")
        observation = observations_by_id[item.observation_ids[0]]
        if (item.subject, item.predicate, item.value) != (
            observation.subject, observation.attribute, observation.value
        ) or item.validation is not ValidationState.VERIFIED:
            _reject("Child evidence differs from its observation.")
    for item in facts:
        if (
            item.status is not FactStatus.OBSERVED or not item.active
            or len(item.evidence_ids) != 1 or item.evidence_ids[0] not in evidence_ids
            or item.justification_ids
        ):
            _reject("Child fact has invalid support or lifecycle state.")
        supporting = evidence_by_id[item.evidence_ids[0]]
        if (item.subject, item.predicate, item.value) != (
            supporting.subject, supporting.predicate, supporting.value
        ):
            _reject("Child fact differs from its evidence.")

    for key, incoming in (("observations", observation_ids), ("evidence", evidence_ids), ("facts", fact_ids)):
        if incoming.intersection(item.identifier for item in getattr(dataset, key)):
            _reject("Child record identifiers conflict with the main dataset.")
    if dataset.metadata.get("privileged_transition_demonstrated") is True:
        _reject("Existing dataset makes an unsupported transition claim.")

    # Commit only to a detached top-level dataset. No changes to the input
    # dataset or either EvidenceStore; child records retain their original IDs.
    merged = copy(dataset)
    for field in fields(dataset):
        value = getattr(dataset, field.name)
        if isinstance(value, list):
            setattr(merged, field.name, list(value))
        elif isinstance(value, dict):
            setattr(merged, field.name, dict(value))
    merged.observations.extend(observations)
    merged.evidence.extend(evidence)
    merged.facts.extend(facts)
    merged.privilege_contexts.append(context)
    merged.metadata["child_workflow"] = {
        "status": "verified_child",
        "attempted": True,
        "privileged_child_verified": result.privileged_child_verified,
        "privilege_transition_demonstrated": False,
        "collection_request_id": result.collection_request_id,
        "child_privilege_context_id": context.identifier,
        "observation_count": len(observations),
    }
    merged.metadata["privileged_child_session_available"] = False
    merged.metadata["privileged_transition_demonstrated"] = False
    return merged
