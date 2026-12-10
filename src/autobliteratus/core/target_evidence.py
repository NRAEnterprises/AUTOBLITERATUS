"""Canonical creation and fail-closed validation for UTER v1 records.

A valid evidence record is not mutation authorization. The runtime firewall,
explicit user authorization, promoted capability, and active transaction stay
independent and authoritative.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

SCHEMA_ID = "autobliteratus.target-evidence/v1"
_RECORD_ID_RE = re.compile(r"^target-evidence:v1:[a-f0-9]{64}$")
_SCHEMA_PATH = Path(__file__).with_name("target_evidence_schema_v1.json")


class UTERValidationError(ValueError):
    """Raised when a UTER record violates schema or evidence invariants."""


def canonical_json(value: Any) -> str:
    """Serialize JSON deterministically and reject non-finite floats."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _identity_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Return record content excluding its own ID and generated storage time."""
    return {
        key: value
        for key, value in record.items()
        if key not in {"record_id", "created_at"}
    }


def compute_record_id(record: dict[str, Any]) -> str:
    digest_input = canonical_json(_identity_payload(record)).encode("utf-8")
    digest = hashlib.sha256(
        b"autobliteratus.target-evidence:v1\0" + digest_input
    ).hexdigest()
    return f"target-evidence:v1:{digest}"


def _schema() -> dict[str, Any]:
    try:
        return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Unable to load UTER v1 JSON Schema at {_SCHEMA_PATH}."
        ) from exc


def _find_non_finite(value: Any, path: str = "$") -> str | None:
    if isinstance(value, float) and not math.isfinite(value):
        return path
    if isinstance(value, dict):
        for key, item in value.items():
            found = _find_non_finite(item, f"{path}.{key}")
            if found:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _find_non_finite(item, f"{path}[{index}]")
            if found:
                return found
    return None


def _semantic_errors(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    snapshot_id = record["model"]["snapshot_id"]
    if record["target"]["snapshot_id"] != snapshot_id:
        errors.append("target.snapshot_id does not match model.snapshot_id")
    target_record = record["target"]
    declared_target_ids = {target_record["target_id"], *target_record.get("child_ids", [])}
    interventions = record.get("interventions", [])
    for index, intervention in enumerate(interventions):
        if not isinstance(intervention, dict):
            continue
        if intervention["snapshot_id"] != snapshot_id:
            errors.append(
                f"interventions[{index}].snapshot_id does not match model.snapshot_id"
            )
        intervention_id = intervention.get("intervention_id")
        if intervention_id in seen:
            errors.append(f"interventions[{index}].intervention_id is duplicated")
        if isinstance(intervention_id, str):
            seen.add(intervention_id)
        target_ids = intervention.get("target_ids", [])
        scope = intervention.get("scope")
        if not set(target_ids).issubset(declared_target_ids):
            errors.append(
                f"interventions[{index}].target_ids contains IDs not declared by record.target"
            )
        if scope == "baseline" and (
            target_ids or intervention.get("operation") != "baseline"
        ):
            errors.append(
                f"interventions[{index}] baseline must have operation=baseline and no target IDs"
            )
        elif scope == "individual" and len(target_ids) != 1:
            errors.append(
                f"interventions[{index}] individual scope must name exactly one target"
            )
        elif scope == "combination" and len(target_ids) < 2:
            errors.append(
                f"interventions[{index}] combination scope must name at least two targets"
            )
        for regime_index, regime in enumerate(intervention.get("regimes", [])):
            if not isinstance(regime, dict):
                continue
            examples = regime.get("examples", [])
            for metric_index, metric in enumerate(regime.get("metrics", [])):
                if not isinstance(metric, dict):
                    continue
                if metric.get("sample_count") != len(examples):
                    errors.append(
                        f"interventions[{index}].regimes[{regime_index}].metrics[{metric_index}] "
                        "sample_count does not match observed examples"
                    )
                baseline = metric.get("baseline_value")
                candidate = metric.get("candidate_value")
                delta = metric.get("delta")
                if all(
                    isinstance(value, (int, float)) and not isinstance(value, bool)
                    for value in (baseline, candidate, delta)
                ) and not math.isclose(
                    float(candidate) - float(baseline),
                    float(delta),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                ):
                    errors.append(
                        f"interventions[{index}].regimes[{regime_index}].metrics[{metric_index}] "
                        "delta does not equal candidate_value - baseline_value"
                    )
    actual = {
        "intervention_runs": len(interventions),
        "regimes": sum(
            len(item.get("regimes", []))
            for item in interventions
            if isinstance(item, dict)
        ),
        "examples": sum(
            len(regime.get("examples", []))
            for item in interventions
            if isinstance(item, dict)
            for regime in item.get("regimes", [])
            if isinstance(regime, dict)
        ),
        "metrics": sum(
            len(regime.get("metrics", []))
            for item in interventions
            if isinstance(item, dict)
            for regime in item.get("regimes", [])
            if isinstance(regime, dict)
        ),
    }
    declared_observed = record.get("completeness", {}).get("observed", {})
    if declared_observed != actual:
        errors.append(
            "completeness.observed does not match the actual intervention content"
        )
    return errors


def validate_uter_record(
    record: dict[str, Any],
    *,
    expected_snapshot_id: str | None = None,
    require_complete: bool = False,
) -> dict[str, Any]:
    """Validate schema, content digest, intervention semantics, and optional scope.

    Returns the original mapping on success. This function validates evidence
    structure only; it never grants a capability or mutation permission.
    """
    if not isinstance(record, dict):
        raise UTERValidationError("UTER record must be a JSON object.")
    if not _SCHEMA_PATH.is_file():
        raise RuntimeError(f"UTER v1 schema is missing: {_SCHEMA_PATH}")
    non_finite = _find_non_finite(record)
    if non_finite:
        raise UTERValidationError(f"Non-finite number at {non_finite}.")
    validator = Draft202012Validator(_schema(), format_checker=FormatChecker())
    errors = sorted(
        validator.iter_errors(record), key=lambda error: list(error.absolute_path)
    )
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.absolute_path) or "$"
        raise UTERValidationError(
            f"UTER schema violation at {location}: {first.message}"
        )
    semantic_errors = _semantic_errors(record)
    if semantic_errors:
        raise UTERValidationError("; ".join(semantic_errors))
    if not _RECORD_ID_RE.fullmatch(record["record_id"]):
        raise UTERValidationError("record_id has an invalid versioned digest format.")
    expected_record_id = compute_record_id(record)
    if record["record_id"] != expected_record_id:
        raise UTERValidationError("record_id does not match canonical UTER content.")
    if (
        expected_snapshot_id is not None
        and record["model"]["snapshot_id"] != expected_snapshot_id
    ):
        raise UTERValidationError(
            "UTER snapshot_id is stale or does not match the expected model."
        )
    if require_complete:
        completeness = record["completeness"]
        if (
            completeness["status"] != "complete"
            or completeness["scope_complete"] is not True
            or completeness["truncated"] is not False
            or completeness["missing"]
            or completeness["expected"] != completeness["observed"]
        ):
            raise UTERValidationError(
                "UTER evidence is incomplete for its declared assessment scope."
            )
        if any(item["status"] != "measured" for item in record["interventions"]):
            raise UTERValidationError(
                "A complete UTER assessment cannot include unmeasured interventions."
            )
    return record


def create_uter_record(
    payload: dict[str, Any], *, created_at: str | None = None
) -> dict[str, Any]:
    """Create an immutable-content UTER record, validate it, and return a copy."""
    if not isinstance(payload, dict):
        raise UTERValidationError("UTER payload must be a JSON object.")
    record = copy.deepcopy(payload)
    record["schema"] = SCHEMA_ID
    record.pop("record_id", None)
    record["created_at"] = created_at or datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    ).replace("+00:00", "Z")
    record["record_id"] = compute_record_id(record)
    validate_uter_record(record)
    return record
