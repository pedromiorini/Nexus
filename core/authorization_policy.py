"""Small, deterministic authorization primitives for tool-effect boundaries.

This module checks scope containment and sequences supplied effects. It does
not authenticate grant provenance or identify a human principal. The generic
runner does not make its authorization check atomic with an external sink;
callers must synchronize the gate with effect start or validate at the sink.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Capability:
    """An exact resource/operation pair; no wildcard or cross-product rules."""

    resource: str
    operation: str


@dataclass(frozen=True, slots=True)
class Effect:
    """One capability-bound effect and its opaque payload."""

    capability: Capability
    payload: object


@dataclass(frozen=True, slots=True)
class EffectSequenceResult:
    """Result for normal completion or an authorization denial."""

    complete: bool
    completed_count: int
    blocked_index: int | None


def _valid_scope(scope: object) -> bool:
    if type(scope) is not frozenset:
        return False
    for capability in scope:
        if type(capability) is not Capability:
            return False
        if type(capability.resource) is not str or capability.resource == "":
            return False
        if type(capability.operation) is not str or capability.operation == "":
            return False
    return True


def delegation_scope_is_subset(
    parent_scope: object,
    requested_child_scope: object,
) -> bool:
    """Return whether every exact child capability is present in the parent.

    Both inputs must be immutable ``frozenset`` instances of well-formed
    ``Capability`` objects. Invalid values fail closed; no normalization,
    coercion, wildcard expansion, or resource/operation cross-product is used.
    """
    if not _valid_scope(parent_scope) or not _valid_scope(requested_child_scope):
        return False
    return requested_child_scope.issubset(parent_scope)


def _valid_effect(effect: object) -> bool:
    if type(effect) is not Effect or type(effect.capability) is not Capability:
        return False
    capability = effect.capability
    return (
        type(capability.resource) is str
        and capability.resource != ""
        and type(capability.operation) is str
        and capability.operation != ""
    )


def run_effect_sequence(
    grant_id: object,
    effects: object,
    authorize: object,
    apply: object,
) -> EffectSequenceResult:
    """Check live authorization immediately before each ordered effect.

    Only literal ``True`` authorizes; an authorization exception is a denial.
    This helper does not itself synchronize ``authorize`` with ``apply``. If a
    concurrent revocation must prevent a not-yet-started sink effect, callers
    must share a lock/transaction across both callbacks or have the sink enforce
    authorization atomically. Exceptions from ``apply`` propagate unchanged:
    the sink may have applied an effect before raising, so the caller must
    reconcile its state and must not blindly retry. Earlier effects are not
    rolled back.
    """
    if (
        type(grant_id) is not str
        or grant_id == ""
        or type(effects) is not tuple
        or any(not _valid_effect(effect) for effect in effects)
        or not callable(authorize)
        or not callable(apply)
    ):
        raise ValueError("effect sequence input rejected")

    completed_count = 0
    for index, effect in enumerate(effects):
        try:
            decision = authorize(grant_id, effect.capability)
        except Exception:
            decision = False
        if decision is not True:
            return EffectSequenceResult(
                complete=False,
                completed_count=completed_count,
                blocked_index=index,
            )

        # Do not wrap/catch the sink call: an exception may leave an ambiguous
        # external state, and no subsequent effect should start in that case.
        apply(effect)
        completed_count += 1

    return EffectSequenceResult(
        complete=True,
        completed_count=completed_count,
        blocked_index=None,
    )
