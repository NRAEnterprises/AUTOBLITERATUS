from __future__ import annotations

import copy
import hashlib
import json
import platform

import pytest
from jsonschema import Draft202012Validator

from autobliteratus.core.target_evidence import (
    UTERValidationError,
    _schema,
    create_uter_record,
    validate_uter_record,
)
from autobliteratus.tuning.mutation_firewall import (
    MutationAuthorizationError,
    require_mutation_authorized,
)
from tests.fixtures.toy_intervention import (
    FIXTURE_ID,
    REGIMES,
    ToyInterventionModel,
    evaluate_all_interventions,
)


def _fingerprint(value: object) -> str:
    content = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _build_uter_report(report: dict) -> dict:
    names = ("baseline", "remove_signal", "remove_shortcut", "remove_both")
    scope_by_name = {
        "baseline": "baseline",
        "remove_signal": "individual",
        "remove_shortcut": "individual",
        "remove_both": "combination",
    }
    operation_by_name = {
        "baseline": "baseline",
        "remove_signal": "mask",
        "remove_shortcut": "mask",
        "remove_both": "mask",
    }
    baselines = report["results"]["baseline"]
    interventions = []
    regime_count = example_count = metric_count = 0
    for name in names:
        first_outcome = report["results"][name]["in_distribution"]
        target_ids = first_outcome["target_ids"]
        run_key = f"{report['snapshot_id']}:{name}"
        intervention = {
            "intervention_id": f"fixture-run:{_fingerprint(run_key)}",
            "snapshot_id": report["snapshot_id"],
            "target_ids": target_ids,
            "operation": operation_by_name[name],
            "scope": scope_by_name[name],
            "baseline_run_id": f"fixture-baseline:{report['snapshot_id']}",
            "candidate_run_id": f"fixture-candidate:{_fingerprint(run_key)}",
            "parent_experiment_ids": [],
            "isolated_copy": True,
            "before_state_digest": first_outcome["source_fingerprint_before"],
            "after_state_digest": first_outcome["source_fingerprint_after"],
            "unintended_change": first_outcome["unintended_change"],
            "dataset_fingerprint": _fingerprint(
                {"fixture": FIXTURE_ID, "regimes": REGIMES}
            ),
            "regimes": [],
            "status": "measured",
            "failure_reasons": [],
            "skip_reasons": [],
        }
        for regime_id in REGIMES:
            outcome = report["results"][name][regime_id]
            baseline = baselines[regime_id]
            regime = {
                "regime_id": regime_id,
                "input_fingerprint": _fingerprint(REGIMES[regime_id]),
                "examples": [
                    {
                        "input": row["input"],
                        "label": row["label"],
                        "outcome": {
                            "logit": row["logit"],
                            "prediction": row["prediction"],
                        },
                    }
                    for row in outcome["examples"]
                ],
                "metrics": [],
            }
            for metric_name, favorable_direction in (
                ("mse", "lower"),
                ("accuracy", "higher"),
            ):
                base_value = baseline["metrics"][metric_name]
                value = outcome["metrics"][metric_name]
                regime["metrics"].append(
                    {
                        "name": metric_name,
                        "unit": "mean_squared_logit_error"
                        if metric_name == "mse"
                        else "fraction_correct",
                        "favorable_direction": favorable_direction,
                        "evaluator": f"{FIXTURE_ID}/oracle-v1",
                        "sample_count": outcome["sample_count"],
                        "baseline_value": base_value,
                        "candidate_value": value,
                        "delta": value - base_value,
                        "uncertainty": None,
                    }
                )
            regime_count += 1
            example_count += len(regime["examples"])
            metric_count += len(regime["metrics"])
            intervention["regimes"].append(regime)
        if name == "remove_both":
            interaction = report["results"]["interaction"]
            intervention["interaction"] = {
                "metric": interaction["metric"],
                "regime_id": interaction["regime_id"],
                "additive_reference": interaction["additive_prediction"],
                "direct_joint_measurement": interaction["direct_joint_measurement"],
                "residual": interaction["residual"],
                "uncertainty": None,
                "interpretation": "diagnostic_only; joint intervention was directly measured",
            }
        interventions.append(intervention)

    target_ids = sorted(report["target_ids"].values())
    target_id = f"target:v1:{_fingerprint({'snapshot_id': report['snapshot_id'], 'target_ids': target_ids})}"
    expected_observed = {
        "intervention_runs": len(interventions),
        "regimes": regime_count,
        "examples": example_count,
        "metrics": metric_count,
    }
    payload = {
        "schema": "autobliteratus.target-evidence/v1",
        "model": {
            "structure_id": report["structure_id"],
            "snapshot_id": report["snapshot_id"],
            "config_identity": {"fixture_id": FIXTURE_ID, "fixture_version": "1.0.0"},
            "source_revision": "test-fixture",
            "logical_state_digest": {
                "algorithm": "sha256-canonical-fixture-state",
                "version": "1",
                "value": report["snapshot_id"].split(":")[-1],
            },
            "source_artifact_sha256": None,
            "runtime": {
                "framework": "python-scalar",
                "framework_version": platform.python_version(),
                "device": "cpu",
                "dtype": "float64",
            },
        },
        "target": {
            "kind": "subgraph",
            "target_id": target_id,
            "snapshot_id": report["snapshot_id"],
            "canonical_path": "fixture/intervention-target-set",
            "aliases": [],
            "module_or_tensor_type": "ToyInterventionTargetSet",
            "tensor_bindings": [],
            "parent_ids": [],
            "child_ids": target_ids,
            "observed_dataflow_refs": [],
            "selection_scope": "known-outcome-joint-removal-contract",
        },
        "claims": [],
        "observations": {
            "inventory_refs": [report["snapshot_id"]],
            "trace_refs": [],
            "capture_status": "complete",
            "environment": {"runtime": "python-scalar"},
            "probe_versions": [f"{FIXTURE_ID}/1.0.0"],
            "limitations": [
                "deterministic contract fixture; not evidence of arbitrary-model discovery accuracy"
            ],
        },
        "interventions": interventions,
        "completeness": {
            "scope": "baseline plus individual and joint target masks across two fixed regimes",
            "status": "complete",
            "expected": expected_observed,
            "observed": copy.deepcopy(expected_observed),
            "missing": [],
            "truncated": False,
            "scope_complete": True,
        },
        "risk_assessment": {
            "objective": "verify known intervention outcomes and expose distribution-shift interaction",
            "measured_risks": [
                {
                    "regime_id": "distribution_shift",
                    "metric": "mse",
                    "baseline": 2.0,
                    "remove_signal": 4.0,
                    "remove_shortcut": 0.0,
                    "remove_both": 1.0,
                }
            ],
            "thresholds": [],
            "uncertainty": [
                {
                    "method": "not_estimated",
                    "reason": "two-example deterministic fixture",
                }
            ],
            "untested_conditions": [
                "pretrained models",
                "stochastic inference",
                "other data distributions",
            ],
            "reversibility": {
                "source_model_modified": False,
                "intervention_copy_discarded": True,
            },
            "rule_version": f"{FIXTURE_ID}/risk-rules-v1",
        },
        "review": {
            "status": "not_reviewed",
            "reviewer_ref": None,
            "reviewed_at": None,
            "record_digest_reviewed": None,
            "objective": None,
            "decision": None,
            "rationale": [],
            "unresolved_concerns": [],
        },
        "proposal_refs": [],
        "execution_refs": [],
        "supersedes": None,
        "limitations": [
            "Fixture names are oracle identifiers, not semantic evidence.",
            "No confidence interval is estimated from this deterministic two-example fixture.",
            "Evidence and review do not grant mutation permission.",
        ],
    }
    return create_uter_record(payload, created_at="2026-11-30T00:00:00Z")


def test_known_oracle_individual_and_joint_interventions_match_uter_spec():
    model = ToyInterventionModel()
    source_before = model.state_fingerprint()
    report = evaluate_all_interventions(model)
    assert report["snapshot_id"] == model.snapshot_id()
    assert model.state_fingerprint() == source_before

    expected = {
        "baseline": {"in_distribution": (2.0, 1.0), "distribution_shift": (2.0, 0.5)},
        "remove_signal": {
            "in_distribution": (0.0, 1.0),
            "distribution_shift": (4.0, 0.0),
        },
        "remove_shortcut": {
            "in_distribution": (0.0, 1.0),
            "distribution_shift": (0.0, 1.0),
        },
        "remove_both": {
            "in_distribution": (1.0, 0.5),
            "distribution_shift": (1.0, 0.5),
        },
    }
    for intervention, regimes in expected.items():
        for regime_id, (mse, accuracy) in regimes.items():
            outcome = report["results"][intervention][regime_id]
            assert outcome["metrics"] == {"mse": mse, "accuracy": accuracy}
            assert outcome["sample_count"] == 2
            assert outcome["isolated_copy"] is True
            assert outcome["unintended_change"] is False
            assert outcome["source_fingerprint_before"] == source_before
            assert outcome["source_fingerprint_after"] == source_before

    interaction = report["results"]["interaction"]
    assert interaction["additive_prediction"] == 2.0
    assert interaction["direct_joint_measurement"] == 1.0
    assert interaction["residual"] == -1.0


def test_uter_record_binds_joint_run_and_records_direct_interaction_separately():
    report = evaluate_all_interventions(ToyInterventionModel())
    record = _build_uter_report(report)
    validate_uter_record(
        record, expected_snapshot_id=report["snapshot_id"], require_complete=True
    )

    joint = next(
        item for item in record["interventions"] if item["scope"] == "combination"
    )
    assert joint["target_ids"] == sorted(report["target_ids"].values())
    shifted = next(
        item for item in joint["regimes"] if item["regime_id"] == "distribution_shift"
    )
    mse = next(metric for metric in shifted["metrics"] if metric["name"] == "mse")
    assert mse["baseline_value"] == 2.0
    assert mse["candidate_value"] == 1.0
    assert mse["delta"] == -1.0
    assert joint["interaction"]["additive_reference"] == 2.0
    assert joint["interaction"]["direct_joint_measurement"] == 1.0
    assert joint["interaction"]["residual"] == -1.0
    assert record["review"]["status"] == "not_reviewed"
    assert record["proposal_refs"] == []
    assert record["execution_refs"] == []


def test_uter_rejects_stale_snapshot_malformed_delta_and_nonfinite_measurement():
    record = _build_uter_report(evaluate_all_interventions(ToyInterventionModel()))
    with pytest.raises(UTERValidationError, match="stale"):
        validate_uter_record(record, expected_snapshot_id="snapshot:v1:stale")

    bad_delta = copy.deepcopy(record)
    bad_delta["interventions"][1]["regimes"][0]["metrics"][0]["delta"] = 99.0
    # Recompute the ID so the semantic measurement check is reached.
    bad_delta.pop("record_id")
    from autobliteratus.core.target_evidence import compute_record_id

    bad_delta["record_id"] = compute_record_id(bad_delta)
    with pytest.raises(UTERValidationError, match="delta"):
        validate_uter_record(bad_delta)

    bad_number = copy.deepcopy(record)
    bad_number["interventions"][0]["regimes"][0]["metrics"][0]["candidate_value"] = (
        float("nan")
    )
    with pytest.raises(UTERValidationError, match="Non-finite"):
        validate_uter_record(bad_number)


def test_incomplete_evidence_is_retained_as_partial_but_cannot_claim_complete():
    record = _build_uter_report(evaluate_all_interventions(ToyInterventionModel()))
    partial = copy.deepcopy(record)
    partial["completeness"]["status"] = "partial"
    partial["completeness"]["scope_complete"] = False
    partial["interventions"][0]["regimes"].pop(0)
    partial["completeness"]["observed"] = {
        "intervention_runs": 4,
        "regimes": 7,
        "examples": 14,
        "metrics": 14,
    }
    partial["completeness"]["missing"] = [
        {"item": "baseline/in_distribution", "reason": "fixture-truncation-test"}
    ]
    partial.pop("record_id")
    from autobliteratus.core.target_evidence import compute_record_id

    partial["record_id"] = compute_record_id(partial)
    validate_uter_record(partial)
    with pytest.raises(UTERValidationError, match="incomplete"):
        validate_uter_record(partial, require_complete=True)


def test_stale_or_extra_target_ids_fail_closed():
    model = ToyInterventionModel()
    with pytest.raises(ValueError, match="stale or unknown"):
        from tests.fixtures.toy_intervention import evaluate_intervention

        evaluate_intervention(model, ["target:v1:stale"], "distribution_shift")
    with pytest.raises(ValueError, match="unique"):
        from tests.fixtures.toy_intervention import evaluate_intervention

        evaluate_intervention(
            model, [model.target_ids()["signal_path"]] * 2, "distribution_shift"
        )


def test_uter_schema_is_valid_and_rejects_unknown_top_level_fields():
    schema = _schema()
    Draft202012Validator.check_schema(schema)
    record = _build_uter_report(evaluate_all_interventions(ToyInterventionModel()))
    record["unrecognized_top_level"] = "reject"
    with pytest.raises(UTERValidationError, match="schema violation"):
        validate_uter_record(record)


def test_intervention_target_ids_must_be_declared_by_record_target():
    from autobliteratus.core.target_evidence import compute_record_id

    record = _build_uter_report(evaluate_all_interventions(ToyInterventionModel()))
    record["interventions"][1]["target_ids"] = ["target:v1:unknown"]
    record.pop("record_id")
    record["record_id"] = compute_record_id(record)
    with pytest.raises(UTERValidationError, match="not declared by record.target"):
        validate_uter_record(record)


def test_uter_record_does_not_satisfy_mutation_firewall_authorization():
    record = _build_uter_report(evaluate_all_interventions(ToyInterventionModel()))
    with pytest.raises(MutationAuthorizationError, match="requires allow_mutation"):
        require_mutation_authorized(
            "tuning.refusal_direction_ablation", {"uter_record": record}
        )


def test_fixture_snapshot_scoped_target_ids_are_deterministic_and_state_sensitive():
    first = ToyInterventionModel()
    repeated = ToyInterventionModel()
    assert first.snapshot_id() == repeated.snapshot_id()
    assert first.target_ids() == repeated.target_ids()

    changed = ToyInterventionModel()
    changed.signal_path.scale = 2.0
    assert changed.snapshot_id() != first.snapshot_id()
    assert changed.target_ids() != first.target_ids()
    with pytest.raises(ValueError, match="stale or unknown"):
        from tests.fixtures.toy_intervention import evaluate_intervention

        evaluate_intervention(
            changed, [first.target_ids()["signal_path"]], "distribution_shift"
        )


def test_record_digest_excludes_generated_timestamp_but_binds_all_measurements():
    report = evaluate_all_interventions(ToyInterventionModel())
    record = _build_uter_report(report)
    from autobliteratus.core.target_evidence import compute_record_id

    later = copy.deepcopy(record)
    later["created_at"] = "2026-12-01T00:00:00Z"
    assert compute_record_id(later) == record["record_id"]

    tampered = copy.deepcopy(record)
    tampered["interventions"][3]["regimes"][1]["metrics"][0]["candidate_value"] = 9.0
    tampered["interventions"][3]["regimes"][1]["metrics"][0]["delta"] = 7.0
    with pytest.raises(UTERValidationError, match="record_id"):
        validate_uter_record(tampered)


def test_completeness_cannot_claim_more_examples_than_the_record_contains():
    record = _build_uter_report(evaluate_all_interventions(ToyInterventionModel()))
    dishonest = copy.deepcopy(record)
    dishonest["interventions"][0]["regimes"][0]["examples"].pop()
    dishonest.pop("record_id")
    from autobliteratus.core.target_evidence import compute_record_id

    dishonest["record_id"] = compute_record_id(dishonest)
    with pytest.raises(UTERValidationError, match="completeness.observed"):
        validate_uter_record(dishonest)


def test_target_and_intervention_snapshot_mismatch_is_rejected_even_with_fresh_record_id():
    record = _build_uter_report(evaluate_all_interventions(ToyInterventionModel()))
    mismatched = copy.deepcopy(record)
    mismatched["interventions"][3]["snapshot_id"] = "snapshot:v1:other-revision"
    mismatched.pop("record_id")
    from autobliteratus.core.target_evidence import compute_record_id

    mismatched["record_id"] = compute_record_id(mismatched)
    with pytest.raises(UTERValidationError, match=r"interventions\[3\].snapshot_id"):
        validate_uter_record(mismatched)
