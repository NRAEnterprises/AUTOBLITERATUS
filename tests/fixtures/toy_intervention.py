"""Small deterministic contract fixture for isolated and joint interventions.

The fixture is intentionally not a model-role inference benchmark. Its names
are test-oracle identifiers; all interventions bind to snapshot-scoped IDs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, ClassVar

FIXTURE_ID = "toy-intervention-v1"
FIXTURE_VERSION = "1.0.0"

REGIMES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "in_distribution": ((1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)),
    "distribution_shift": ((1.0, -1.0, 1.0), (-1.0, 1.0, -1.0)),
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


@dataclass
class IdentityPath:
    """Deterministic scale-one path used by the fixture model."""

    scale: float = 1.0

    def __call__(self, value: float) -> float:
        return self.scale * value


class ToyInterventionModel:
    """Two-path model with a fixed multiplicative interaction in its readout."""

    config: ClassVar[dict[str, str]] = {
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
    }

    def __init__(self) -> None:
        self.signal_path = IdentityPath()
        self.shortcut_path = IdentityPath()
        self._masked_targets: frozenset[str] = frozenset()

    def forward(self, a: float, b: float, *, snapshot_id: str) -> float:
        targets = self.target_ids(snapshot_id)
        signal = self.signal_path(a)
        shortcut = self.shortcut_path(b)
        if targets["signal_path"] in self._masked_targets:
            signal = 0.0
        if targets["shortcut_path"] in self._masked_targets:
            shortcut = 0.0
        return signal + shortcut + signal * shortcut

    def state_fingerprint(self) -> str:
        """Hash only model/config state, never an intervention's runtime mask."""
        return _sha256(
            {
                "fixture_id": FIXTURE_ID,
                "fixture_version": FIXTURE_VERSION,
                "config": self.config,
                "paths": {
                    "signal_path": {"scale": self.signal_path.scale},
                    "shortcut_path": {"scale": self.shortcut_path.scale},
                },
            }
        )

    def snapshot_id(self) -> str:
        return f"snapshot:v1:{self.state_fingerprint()}"

    def target_ids(self, snapshot_id: str | None = None) -> dict[str, str]:
        snapshot = snapshot_id or self.snapshot_id()
        return {
            path: f"target:v1:{_sha256({'snapshot_id': snapshot, 'path': path})}"
            for path in ("signal_path", "shortcut_path")
        }


def evaluate_intervention(
    source_model: ToyInterventionModel,
    target_ids: tuple[str, ...] | list[str],
    regime_id: str,
) -> dict[str, Any]:
    """Evaluate a mask on a disposable copy and attest source immutability."""
    if regime_id not in REGIMES:
        raise ValueError(f"Unknown fixture regime: {regime_id}")
    snapshot_id = source_model.snapshot_id()
    known = source_model.target_ids(snapshot_id)
    requested = tuple(sorted(target_ids))
    if len(set(requested)) != len(requested):
        raise ValueError("Intervention target IDs must be unique.")
    unknown = sorted(set(requested) - set(known.values()))
    if unknown:
        raise ValueError("Intervention contains a stale or unknown target ID.")

    source_before = source_model.state_fingerprint()
    isolated = copy.deepcopy(source_model)
    isolated._masked_targets = frozenset(requested)
    examples = []
    squared_errors = []
    correct = []
    for a, b, label in REGIMES[regime_id]:
        logit = isolated.forward(a, b, snapshot_id=snapshot_id)
        prediction = 1.0 if logit >= 0.0 else -1.0
        squared_errors.append((logit - label) ** 2)
        correct.append(prediction == label)
        examples.append(
            {
                "input": {"a": a, "b": b},
                "label": label,
                "logit": logit,
                "prediction": prediction,
            }
        )

    source_after = source_model.state_fingerprint()
    if source_after != source_before:
        raise RuntimeError("Source model changed during isolated intervention.")
    mse = math.fsum(squared_errors) / len(squared_errors)
    accuracy = sum(correct) / len(correct)
    return {
        "fixture_id": FIXTURE_ID,
        "snapshot_id": snapshot_id,
        "regime_id": regime_id,
        "target_ids": list(requested),
        "isolated_copy": True,
        "source_fingerprint_before": source_before,
        "source_fingerprint_after": source_after,
        "unintended_change": False,
        "examples": examples,
        "metrics": {"mse": mse, "accuracy": accuracy},
        "sample_count": len(examples),
    }


def evaluate_all_interventions(model: ToyInterventionModel) -> dict[str, Any]:
    """Run baseline, both single masks, and the joint mask over both regimes."""
    target_ids = model.target_ids()
    specifications = {
        "baseline": (),
        "remove_signal": (target_ids["signal_path"],),
        "remove_shortcut": (target_ids["shortcut_path"],),
        "remove_both": tuple(sorted(target_ids.values())),
    }
    results = {
        intervention: {
            regime: evaluate_intervention(model, ids, regime) for regime in REGIMES
        }
        for intervention, ids in specifications.items()
    }
    baseline = results["baseline"]["distribution_shift"]["metrics"]["mse"]
    single_deltas = sum(
        results[name]["distribution_shift"]["metrics"]["mse"] - baseline
        for name in ("remove_signal", "remove_shortcut")
    )
    additive_joint_prediction = baseline + single_deltas
    measured_joint = results["remove_both"]["distribution_shift"]["metrics"]["mse"]
    results["interaction"] = {
        "metric": "mse",
        "regime_id": "distribution_shift",
        "additive_prediction": additive_joint_prediction,
        "direct_joint_measurement": measured_joint,
        "residual": measured_joint - additive_joint_prediction,
    }
    return {
        "fixture_id": FIXTURE_ID,
        "fixture_version": FIXTURE_VERSION,
        "snapshot_id": model.snapshot_id(),
        "structure_id": f"structure:v1:{_sha256(model.config)}",
        "target_ids": target_ids,
        "results": results,
    }
