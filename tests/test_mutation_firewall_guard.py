from __future__ import annotations

from types import SimpleNamespace

import pytest

from autobliteratus.tuning.mutation_firewall import (
    MutationAuthorizationError,
    require_mutation_authorized,
)

_MISSING = object()


def _authorized_context(proposal: object = _MISSING) -> dict[str, object]:
    context: dict[str, object] = {
        "allow_mutation": True,
        "mutation_gate": {"status": "armed"},
        "mutation_transaction": SimpleNamespace(active=True),
        "mapping_capability": {"status": "promoted"},
        "mapping_expected_identity": {"model": "fixture"},
    }
    if proposal is not _MISSING:
        context["topology_proposal_report"] = proposal
    return context


@pytest.fixture
def authorized_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from autobliteratus.tuning import mapping_promotion_gate

    monkeypatch.setattr(
        mapping_promotion_gate,
        "validate_mapping_capability",
        lambda *_args: None,
    )


@pytest.mark.parametrize(
    ("proposal", "should_raise"),
    [
        (None, False),
        (_MISSING, False),
        ({"validated": True}, False),
        ({"validated": False}, True),
        ({}, True),
        ("malformed", True),
        ([], True),
        ({"validated": 1}, True),
    ],
    ids=[
        "none-means-no-proposal",
        "missing-proposal-key-means-no-proposal",
        "validated-dictionary",
        "false-flag",
        "missing-validation-flag",
        "string",
        "list",
        "truthy-non-boolean",
    ],
)
def test_topology_proposal_type_and_validation(
    authorized_context: None,
    proposal: object,
    should_raise: bool,
) -> None:
    context = _authorized_context(proposal)
    stage_id = "tuning.refusal_direction_ablation"

    if should_raise:
        with pytest.raises(
            MutationAuthorizationError,
            match="invalid topology proposal",
        ):
            require_mutation_authorized(stage_id, context)  # type: ignore[arg-type]
    else:
        require_mutation_authorized(stage_id, context)  # type: ignore[arg-type]


def test_topology_proposal_guard_preserves_gate_order(
    authorized_context: None,
) -> None:
    context = _authorized_context("malformed")
    context["mutation_gate"] = {"status": "disarmed"}

    with pytest.raises(MutationAuthorizationError, match="armed mutation gate"):
        require_mutation_authorized(  # type: ignore[arg-type]
            "tuning.refusal_direction_ablation",
            context,
        )
