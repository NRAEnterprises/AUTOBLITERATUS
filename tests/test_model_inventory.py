from __future__ import annotations

import copy
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from autobliteratus import discovery_pipeline as sandbox_discovery
from autobliteratus.core import discovery_experiment_pipeline as experiment_pipeline
from autobliteratus.core import model_inventory as inventory_module
from autobliteratus.core import model_mapping_discovery
from autobliteratus.core.model_inventory import (
    DEFAULT_PROBE_PROFILES,
    _state_fingerprint,
    build_model_inventory,
    capture_execution_graph,
    capture_inventory,
    evaluate_unseen_architectures,
    infer_structural_roles,
    initialize_database,
    inventory_summary,
    persist_inventory,
    record_graph_observation,
    run_layer_probe_battery,
)


class Handle:
    def __init__(self, remove):
        self._remove = remove

    def remove(self):
        self._remove()


class Weight:
    shape = (2, 2)
    dtype = "float32"
    layout = "strided"

    def __init__(self, raw=b"abcd"):
        self.raw = raw

    def stride(self):
        return (2, 1)

    def numel(self):
        return 4

    def tobytes(self, order="C"):
        del order
        return self.raw


class FakeModule:
    def __init__(self):
        self._children = {}
        self._pre_hooks = []
        self._post_hooks = []
        self.weight = Weight()

    def add_module(self, name, module):
        self._children[name] = module
        setattr(self, name, module)

    def named_children(self):
        return list(self._children.items())

    def named_modules(self, remove_duplicate=False):
        del remove_duplicate
        yield "", self
        for name, child in self._children.items():
            yield name, child
            for subname, submodule in child.named_modules():
                if subname:
                    yield f"{name}.{subname}", submodule

    def named_parameters(self, remove_duplicate=False):
        del remove_duplicate
        rows = []
        if hasattr(self, "weight"):
            rows.append(("weight", self.weight))
        for name, child in self._children.items():
            rows.extend((f"{name}.{key}", value) for key, value in child.named_parameters())
        return rows

    def named_buffers(self, remove_duplicate=False):
        del remove_duplicate
        return []

    def state_dict(self):
        return {name: value for name, value in self.named_parameters()}

    def register_forward_pre_hook(self, hook, with_kwargs=False):
        entry = (hook, with_kwargs)
        self._pre_hooks.append(entry)
        return Handle(lambda: self._pre_hooks.remove(entry))

    def register_forward_hook(self, hook):
        self._post_hooks.append(hook)
        return Handle(lambda: self._post_hooks.remove(hook))

    def __call__(self, value):
        args = (value,)
        for hook, with_kwargs in self._pre_hooks:
            if with_kwargs:
                hook(self, args, {})
            else:
                hook(self, args)
        result = self.forward(value)
        for hook in self._post_hooks:
            hook(self, args, result)
        return result

    def forward(self, value):
        for child in self._children.values():
            value = child(value)
        return value


class FakeAttention(FakeModule):
    pass


class FakeModel(FakeModule):
    def __init__(self):
        super().__init__()
        self.blocks = FakeModule()
        self.add_module("blocks", self.blocks)
        self.blocks.add_module("0", FakeModule())
        self.blocks._children["0"].add_module("attention", FakeAttention())
        self.blocks._children["0"]._children["attention"].weight = Weight(b"wxyz")
        self.config = {"model_type": "unseen_demo", "hidden_size": 2}

    def state_dict(self):
        return {
            "blocks.0.attention.weight": self.blocks._children["0"]._children["attention"].weight,
            "other.weight": Weight(b"lmno"),
        }

    def load_state_dict(self, state, strict=True):
        del strict
        self.blocks._children["0"]._children["attention"].weight.raw = state["blocks.0.attention.weight"].raw

    def forward(self, value):
        return self.blocks(value)


def _good_measurement(profile):
    if profile == "output_sensitivity":
        return {"baseline": {"output_signature": "base"}, "ablated": {"output_signature": "changed"}, "delta": {"output_distance": 0.2}}
    if profile == "capability_axes":
        return {
            "baseline": {"capabilities": {"reasoning": 0.9, "general": 0.8, "cohesion": 0.85}},
            "ablated": {"capabilities": {"reasoning": 0.5, "general": 0.7, "cohesion": 0.6}},
        }
    if profile == "input_regime_robustness":
        return {"regimes": {"short": {"baseline": 0.9, "ablated": 0.7}, "long": {"baseline": 0.8, "ablated": 0.5}}}
    if profile == "resource_impact":
        return {"baseline": {"latency_ms": 10.0, "peak_memory_bytes": 1000}, "ablated": {"latency_ms": 8.0, "peak_memory_bytes": 800}}
    if profile == "stability_recovery":
        return {
            "stability": {
                "baseline": 0.95,
                "after_removal": 0.3,
                "after_recovery": 0.8,
                "recovery_method": "adapter-defined balancing procedure",
                "recovery_steps": 3,
                "balance_score": 0.78,
                "balance_criterion": "task-axis minimum score >= 0.5",
                "balance_axes": {"reasoning": 0.6, "general": 0.7, "cohesion": 0.8},
            }
        }
    raise AssertionError(profile)


def test_inventory_ids_are_stable_and_sqlite_records_are_immutable(tmp_path):
    model = FakeModel()
    first = capture_inventory(model, source_revision="demo@1")
    second = capture_inventory(model, source_revision="demo@1")
    assert first["snapshot_id"] == second["snapshot_id"]
    assert first["structure_id"] == second["structure_id"]
    changed_weights = copy.deepcopy(model)
    changed_weights.blocks._children["0"]._children["attention"].weight.raw = b"diff"
    changed = capture_inventory(changed_weights, source_revision="demo@1")
    assert changed["structure_id"] == first["structure_id"]
    assert changed["snapshot_id"] != first["snapshot_id"]
    assert first["status"] == "complete"
    assert len(first["module_rows"]) >= 4
    assert first["tensor_rows"][0]["hash_status"] == "verified"

    database = tmp_path / "inventory.sqlite"
    assert persist_inventory(database, first) == first["snapshot_id"]
    assert persist_inventory(database, second) == first["snapshot_id"]
    summary = inventory_summary(database, first["snapshot_id"])
    assert summary["modules"] == len(first["module_rows"])
    assert summary["tensors"] == len(first["tensor_rows"])

    connection = sqlite3.connect(database)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        connection.execute("UPDATE modules SET module_type = 'tampered' WHERE snapshot_id = ?", (first["snapshot_id"],))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        connection.execute("DELETE FROM tensors WHERE snapshot_id = ?", (first["snapshot_id"],))
    connection.close()


def test_graph_trace_and_role_candidates_use_observed_calls(tmp_path):
    model = FakeModel()
    inventory = capture_inventory(model)
    graph = capture_execution_graph(
        model,
        lambda candidate: candidate(1),
        inventory=inventory,
        input_profile={"sequence_length": 1},
    )
    assert graph["status"] == "measured"
    assert graph["nodes"]
    assert graph["edges"]
    assert "input_signature" in graph["nodes"][0]["attributes"]
    assert "output_signature" in graph["nodes"][0]["attributes"]

    database = tmp_path / "graph.sqlite"
    persist_inventory(database, inventory)
    trace_id = record_graph_observation(database, inventory["snapshot_id"], graph)
    assert trace_id
    assertions = infer_structural_roles(inventory, graph)
    attention_roles = [row for row in assertions if row["role"] == "attention_component"]
    assert attention_roles
    assert all(row["status"] == "candidate" for row in attention_roles)
    assert any(row["evidence"]["graph_call_count"] > 0 for row in attention_roles)


def test_attention_role_candidate_requires_graph_dataflow_from_three_modules():
    rows = [
        {"module_id": "parent", "canonical_path": "blocks.0.attention", "module_type": "custom.Container"},
        {"module_id": "q", "canonical_path": "blocks.0.attention.proj_a", "module_type": "custom.Linear"},
        {"module_id": "k", "canonical_path": "blocks.0.attention.proj_b", "module_type": "custom.Linear"},
        {"module_id": "v", "canonical_path": "blocks.0.attention.proj_c", "module_type": "custom.Linear"},
    ]
    graph = {
        "nodes": [
            {"node_id": "q-call", "node_kind": "call_module", "target": "proj_a", "module_id": "q"},
            {"node_id": "k-call", "node_kind": "call_module", "target": "proj_b", "module_id": "k"},
            {"node_id": "v-call", "node_kind": "call_module", "target": "proj_c", "module_id": "v"},
            {"node_id": "sdpa", "node_kind": "call_function", "target": "torch.nn.functional.scaled_dot_product_attention", "module_id": None},
        ],
        "edges": [
            {"source_node_id": source, "target_node_id": "sdpa", "relation": "data_flow"}
            for source in ("q-call", "k-call", "v-call")
        ],
    }
    roles = infer_structural_roles({"module_rows": rows}, graph)
    claim = next(row for row in roles if row["role"] == "attention_computation_candidate")
    assert claim["target_id"] == "parent"
    assert claim["status"] == "candidate"
    assert len(claim["evidence"]["upstream_module_ids"]) == 3


def test_each_module_gets_multiple_probe_profiles_and_centrality_warnings(tmp_path):
    model = FakeModel()
    inventory = capture_inventory(model)
    database = tmp_path / "probes.sqlite"
    persist_inventory(database, inventory)

    class ProbeAdapter:
        def __init__(self):
            self.calls = []

        def sandbox_layer_probe(self, module, profile, context):
            self.calls.append((module["module_id"], profile))
            del context
            return {
                "isolated_copy": True,
                "removal_performed": True,
                "removed_module_id": module["module_id"],
                "measurements": _good_measurement(profile),
                "user_label": "must not persist",
            }

    adapter = ProbeAdapter()
    report = run_layer_probe_battery(model, inventory, database, adapter)
    nonroot_modules = [row for row in inventory["module_rows"] if row["canonical_path"]]
    assert report["status"] == "measured"
    assert report["model_modified"] is False
    assert report["runtime_permission_granted"] is False
    assert report["attempted_probe_count"] == len(nonroot_modules) * len(DEFAULT_PROBE_PROFILES)
    assert all({profile for module_id, profile in adapter.calls if module_id == row["module_id"]} == set(DEFAULT_PROBE_PROFILES) for row in nonroot_modules)
    assert any(warning["code"] == "high_dependency_risk" for warnings in report["layer_warnings"].values() for warning in warnings)
    assert all("user_label" not in probe["measurement"] for probe in report["probes"])


def test_wrong_module_removal_or_missing_recovery_metrics_remain_unknown(tmp_path):
    model = FakeModel()
    inventory = capture_inventory(model)
    database = tmp_path / "unknown.sqlite"
    persist_inventory(database, inventory)

    class IncompleteAdapter:
        def sandbox_layer_probe(self, module, profile, context):
            del module, profile, context
            return {
                "isolated_copy": True,
                "removal_performed": True,
                "removed_module_id": "different-snapshot-module",
                "measurements": {"unqualified": 1},
            }

    report = run_layer_probe_battery(model, inventory, database, IncompleteAdapter())
    assert report["status"] == "partial"
    assert report["unknown_probe_count"] == report["attempted_probe_count"]
    assert all(not item["isolated"] or item["status"] == "unknown" for item in report["probes"])
    assert all("requested_module_removal_not_verified" in item["limitations"] for item in report["probes"])


def test_live_model_mutation_fails_the_run_and_restores_state(tmp_path):
    model = FakeModel()
    inventory = capture_inventory(model)
    database = tmp_path / "mutating.sqlite"
    persist_inventory(database, inventory)
    before = model.state_dict()["blocks.0.attention.weight"].raw

    class MutatingAdapter:
        def sandbox_layer_probe(self, module, profile, context):
            del profile, context
            model.blocks._children["0"]._children["attention"].weight.raw = b"evil"
            return {
                "isolated_copy": True,
                "removal_performed": True,
                "removed_module_id": module["module_id"],
                "measurements": _good_measurement("output_sensitivity"),
            }

    report = run_layer_probe_battery(model, inventory, database, MutatingAdapter())
    assert report["status"] == "failed"
    assert report["transient_live_mutation_detected"] is True
    assert report["model_modified"] is False
    assert model.state_dict()["blocks.0.attention.weight"].raw == before


def test_unseen_architecture_evaluator_rejects_leakage_and_reports_metrics():
    gold = [
        {"group_id": "arch-new-a", "target_id": "m1", "role": "attention_component"},
        {"group_id": "arch-new-b", "target_id": "m2", "role": "normalization"},
    ]
    predicted = [
        {"group_id": "arch-new-a", "target_id": "m1", "role": "attention_component"},
        {"group_id": "arch-new-b", "target_id": "m2", "role": "attention_component"},
    ]
    universe = [
        {"group_id": "arch-new-a", "target_id": "m1"},
        {"group_id": "arch-new-b", "target_id": "m2"},
    ]
    result = evaluate_unseen_architectures(gold, predicted, dataset_id="heldout-v1", universe_targets=universe, held_out_group_ids=["arch-new-a", "arch-new-b"], training_group_ids=["arch-known"])
    assert result["split_name"] == "unseen_architecture_holdout"
    assert result["metrics"]["per_role"]["attention_component"]["tp"] == 1
    assert result["metrics"]["per_role"]["attention_component"]["fp"] == 1
    assert result["metrics"]["target_coverage"] == 1.0
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_unseen_architectures(gold, predicted, dataset_id="bad", universe_targets=universe, held_out_group_ids=["arch-new-a"], training_group_ids=["arch-new-a"])


def test_database_initializer_is_idempotent(tmp_path):
    database = tmp_path / "empty.sqlite"
    initialize_database(database)
    initialize_database(database)
    connection = sqlite3.connect(database)
    assert connection.execute("SELECT COUNT(*) FROM schema_versions").fetchone()[0] == 1
    connection.close()


def test_orchestrator_captures_unknown_architecture_without_promoting_mutation(tmp_path):
    model = FakeModel()
    report = build_model_inventory(
        model,
        tmp_path / "full.sqlite",
        source_revision="unseen-demo@abc123",
        isolated_model=copy.deepcopy(model),
        invoke=lambda candidate: candidate(1),
        capture_fx=False,
    )
    assert report["inventory_status"] == "complete"
    assert report["graphs"][0]["status"] == "measured"
    assert report["role_assertions"]
    assert report["model_modified"] is False
    assert report["runtime_permission_granted"] is False

    with pytest.raises(PermissionError, match="separate disposable"):
        build_model_inventory(model, tmp_path / "same-model.sqlite", isolated_model=model, capture_fx=False)


def test_sandbox_discovery_can_opt_in_to_inventory_database(tmp_path, monkeypatch):
    monkeypatch.setattr(model_mapping_discovery, "_state_fingerprint", _state_fingerprint)
    monkeypatch.setattr(experiment_pipeline, "_state_fingerprint", model_mapping_discovery._state_fingerprint)
    adapter = SimpleNamespace(
        handle=SimpleNamespace(model=FakeModel(), tokenizer=None),
        sandboxed=True,
        sandbox_root=tmp_path,
    )
    inventory_path = tmp_path / "models.sqlite"
    context = {"sandbox": True, "sandbox_root": tmp_path, "model_inventory_db_path": inventory_path}
    report = sandbox_discovery.run(adapter, context)
    assert report["model_inventory"]["inventory_status"] == "complete"
    assert inventory_path.exists()
    assert report["runtime_mapping_promoted"] is False

    with pytest.raises(PermissionError, match="inside sandbox_root"):
        sandbox_discovery.run(adapter, {"sandbox": True, "sandbox_root": tmp_path, "model_inventory_db_path": tmp_path.parent / "outside.sqlite"})


# Phase 1 inventory-contract edge cases. These tests keep all evidence local and
# assert fail-closed behavior rather than treating coverage execution as support.


def test_safe_json_and_tensor_helpers_refuse_secrets_and_opaque_values():
    class BadShape:
        shape = object()
        dtype = "custom"
        layout = "strided"
        stride = (1,)

        def numel(self):
            raise RuntimeError("unavailable")

    class FallbackBytes:
        def __init__(self):
            self.calls = 0

        def tobytes(self, order="C"):
            self.calls += 1
            if self.calls == 1:
                raise TypeError("legacy signature")
            return b"fallback"

    safe = inventory_module._safe_json({"password": "hidden", "value": float("nan"), "path": Path("model.bin"), "nested": object()})
    assert "password" not in safe
    assert safe["value"] is None
    assert safe["path"] == "model.bin"
    assert safe["nested"] is None
    assert inventory_module._shape(BadShape()) is None
    metadata = inventory_module._tensor_metadata(BadShape())
    assert metadata["shape"] is None
    assert metadata["element_count"] is None
    assert inventory_module._tensor_bytes(FallbackBytes()) == b"fallback"
    assert inventory_module._tensor_bytes([1, 2])


def test_capture_inventory_falls_back_when_model_apis_are_missing_or_invalid():
    class Config:
        model_type = "minimal"

    class Minimal:
        config = Config()

        def state_dict(self):
            raise RuntimeError("state unavailable")

    result = capture_inventory(Minimal(), metadata={"api_key": "redacted", "ok": True})
    assert result["status"] == "partial"
    assert result["module_inventory_available"] is False
    assert result["state_dict_available"] is True
    assert result["module_rows"][0]["canonical_path"] == ""
    assert result["metadata"] == {"ok": True}


def test_capture_inventory_records_aliases_and_unavailable_tensor_hash():
    class AliasModel:
        def __init__(self):
            self.config = {"model_type": "alias"}
            self.value = object()

        def named_modules(self, **_kwargs):
            return [("", self)]

        def named_parameters(self, **_kwargs):
            return [("first", self.value), ("second", self.value)]

        def named_buffers(self, **_kwargs):
            return []

        def state_dict(self):
            return {"first": self.value, "second": self.value}

    result = capture_inventory(AliasModel())
    assert result["status"] == "partial"
    rows = {row["state_name"]: row for row in result["tensor_rows"]}
    assert rows["first"]["hash_status"] == "unavailable"
    assert rows["second"]["storage_alias_group"]


def test_initialize_database_rejects_schema_version_and_hash_changes(tmp_path, monkeypatch):
    database = tmp_path / "schema.sqlite"
    initialize_database(database)
    monkeypatch.setattr(inventory_module, "SCHEMA_VERSION", 2)
    with pytest.raises(RuntimeError, match="explicit migration"):
        initialize_database(database)
    monkeypatch.setattr(inventory_module, "SCHEMA_VERSION", 1)
    schema = tmp_path / "schema.sql"
    schema.write_text(inventory_module._SCHEMA_PATH.read_text(encoding="utf-8") + "\n-- changed\n", encoding="utf-8")
    monkeypatch.setattr(inventory_module, "_SCHEMA_PATH", schema)
    with pytest.raises(RuntimeError, match="contents differ"):
        initialize_database(database)


def test_persist_inventory_rejects_collision_and_rolls_back_partial_insert(tmp_path):
    inventory = capture_inventory(FakeModel())
    database = tmp_path / "collision.sqlite"
    persist_inventory(database, inventory)
    changed = copy.deepcopy(inventory)
    changed["structure_id"] = "different-structure"
    with pytest.raises(ValueError, match="collision"):
        persist_inventory(database, changed)
    broken = copy.deepcopy(inventory)
    broken["snapshot_id"] = "rollback-snapshot"
    broken["module_rows"][0]["child_count"] = "not-an-int"
    with pytest.raises(ValueError):
        persist_inventory(database, broken)
    connection = sqlite3.connect(database)
    assert connection.execute("SELECT COUNT(*) FROM inventory_snapshots WHERE snapshot_id = 'rollback-snapshot'").fetchone()[0] == 0
    connection.close()


def test_structural_role_patterns_and_attention_fail_closed_branches():
    rows = [
        {"module_id": "embed", "canonical_path": "embedding", "module_type": "Embedding"},
        {"module_id": "norm", "canonical_path": "norm", "module_type": "Norm"},
        {"module_id": "router", "canonical_path": "router", "module_type": "Router"},
        {"module_id": "plain", "canonical_path": "plain", "module_type": "Plain"},
    ]
    roles = infer_structural_roles({"module_rows": rows}, {"nodes": [], "edges": []})
    assert {row["role"] for row in roles} >= {"embedding_lookup", "normalization", "routing_component"}
    # An attention operator without three upstream modules cannot create a claim.
    graph = {"nodes": [{"node_id": "op", "target": "scaled_dot_product_attention"}], "edges": []}
    assert not [row for row in infer_structural_roles({"module_rows": rows}, graph) if row["role"] == "attention_computation_candidate"]


def test_capture_execution_graph_rejects_bad_invoke_and_unsupported_model():
    with pytest.raises(TypeError, match="callable"):
        capture_execution_graph(object(), None)

    class NoModules:
        def state_dict(self):
            return {}

    result = capture_execution_graph(NoModules(), lambda value: value)
    assert result["status"] == "unsupported"
    assert "named_modules_unavailable" in result["limitations"]


def test_capture_execution_graph_restores_mutated_state_and_records_failure():
    model = FakeModel()
    before = model.state_dict()["blocks.0.attention.weight"].raw

    def mutate(candidate):
        candidate.blocks._children["0"]._children["attention"].weight.raw = b"changed"
        return candidate(1)

    result = capture_execution_graph(model, mutate)
    assert result["status"] == "failed"
    assert "state_dict_mutated_during_trace" in result["limitations"]
    assert model.state_dict()["blocks.0.attention.weight"].raw == before


def test_capture_fx_graph_reports_success_and_trace_failure():
    torch = pytest.importorskip("torch")
    module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU())
    result = inventory_module.capture_fx_graph(module)
    assert result["status"] == "measured"
    assert result["nodes"]

    failed = inventory_module.capture_fx_graph(object())
    assert failed["status"] == "unsupported"
    assert any(item.startswith("symbolic_trace_failed:") for item in failed["limitations"])


@pytest.mark.parametrize(
    ("profile", "measurement", "reason"),
    [
        ("not-a-profile", {}, "unknown_probe_profile"),
        ("output_sensitivity", {}, "missing_required_metrics"),
        ("output_sensitivity", {"baseline": {"output_signature": "a"}, "ablated": {"output_signature": "b"}, "delta": {"output_distance": float("nan")}}, "output_distance_must_be_finite_number"),
        ("capability_axes", {"baseline": {"capabilities": {}}, "ablated": {"capabilities": {}}}, "required_capability_axes_missing"),
        ("input_regime_robustness", {"regimes": {"one": {"baseline": 1, "ablated": 0}}}, "at_least_two_baseline_and_ablated_regimes_required"),
        ("resource_impact", {"baseline": {"latency_ms": 1, "peak_memory_bytes": "bad"}, "ablated": {"latency_ms": 2, "peak_memory_bytes": 3}}, "resource_metrics_must_be_finite_numbers"),
        ("stability_recovery", {"stability": {"baseline": 1, "after_removal": 0, "after_recovery": 1, "recovery_method": "x", "recovery_steps": 1, "balance_score": 1, "balance_criterion": "x", "balance_axes": {}}}, "balance_axes_reasoning_general_cohesion_required"),
    ],
)
def test_profile_measurement_validation_is_explicit(profile, measurement, reason):
    valid, detail = inventory_module._valid_profile_measurement(profile, measurement)
    assert valid is False
    assert detail.startswith(reason)


def test_profile_measurement_validation_rejects_bad_stability_contract():
    measurement = {"stability": {"baseline": 1, "after_removal": 0, "after_recovery": 1, "recovery_method": "x", "recovery_steps": -1, "balance_score": 1, "balance_criterion": "x", "balance_axes": {"reasoning": 1, "general": 1, "cohesion": 1}}}
    valid, reason = inventory_module._valid_profile_measurement("stability_recovery", measurement)
    assert valid is False
    assert reason == "recovery_steps_must_be_nonnegative_integer"


def test_state_fingerprint_requires_mapping_and_serializable_values():
    class NoState:
        pass

    with pytest.raises(TypeError, match="state_dict API"):
        inventory_module._state_fingerprint(NoState())

    class BadState:
        def state_dict(self):
            return []

    with pytest.raises(TypeError, match="mapping"):
        inventory_module._state_fingerprint(BadState())

    class OpaqueState:
        def state_dict(self):
            return {"value": object()}

    with pytest.raises(ValueError, match="fingerprint"):
        inventory_module._state_fingerprint(OpaqueState())


def test_probe_battery_rejects_incomplete_profiles_and_invalid_bounds(tmp_path):
    model = FakeModel()
    inventory = capture_inventory(model)
    database = tmp_path / "bounds.sqlite"
    persist_inventory(database, inventory)
    adapter = SimpleNamespace(sandbox_layer_probe=lambda *_args: {})
    with pytest.raises(ValueError, match="complete five-profile"):
        run_layer_probe_battery(model, inventory, database, adapter, profiles=("output_sensitivity",))
    with pytest.raises(ValueError, match="within 100000"):
        run_layer_probe_battery(model, inventory, database, adapter, context={"inventory_max_modules": 0})
    with pytest.raises(ValueError, match="centrality_warning"):
        run_layer_probe_battery(model, inventory, database, adapter, context={"centrality_warning_delta_threshold": float("nan")})


def test_inventory_summary_rejects_unknown_snapshot_and_evaluation_persists(tmp_path):
    database = tmp_path / "summary.sqlite"
    initialize_database(database)
    with pytest.raises(KeyError, match="Unknown model inventory snapshot"):
        inventory_module.inventory_summary(database, "missing")
    evaluation = evaluate_unseen_architectures(
        [{"group_id": "held", "target_id": "one", "role": "attention_component"}],
        [{"group_id": "held", "target_id": "one", "role": "attention_component"}],
        dataset_id="heldout", universe_targets=[{"group_id": "held", "target_id": "one"}], held_out_group_ids=["held"],
    )
    evaluation_id = inventory_module.persist_evaluation(database, evaluation)
    assert evaluation_id
    assert inventory_module.persist_evaluation(database, evaluation) == evaluation_id


# Aggregate-coverage follow-up: preserve fail-closed inventory and probe contracts.
def test_profile_validation_rejects_nonfinite_and_missing_stability_fields():
    base = {
        "stability": {
            "baseline": 1.0,
            "after_removal": 0.5,
            "after_recovery": 0.9,
            "recovery_method": "restore",
            "recovery_steps": 1,
            "balance_score": 0.8,
            "balance_criterion": "minimum",
            "balance_axes": {"reasoning": 0.8, "general": 0.8, "cohesion": 0.8},
        }
    }
    invalid = copy.deepcopy(base)
    invalid["stability"]["balance_score"] = float("inf")
    assert inventory_module._valid_profile_measurement("stability_recovery", invalid) == (False, "stability_and_balance_metrics_must_be_finite_numbers")
    invalid = copy.deepcopy(base)
    invalid["stability"]["recovery_method"] = ""
    assert inventory_module._valid_profile_measurement("stability_recovery", invalid) == (False, "recovery_method_required")
    invalid = copy.deepcopy(base)
    invalid["stability"]["balance_criterion"] = ""
    assert inventory_module._valid_profile_measurement("stability_recovery", invalid) == (False, "balance_criterion_required")
    invalid = copy.deepcopy(base)
    invalid["stability"]["recovery_steps"] = True
    assert inventory_module._valid_profile_measurement("stability_recovery", invalid) == (False, "recovery_steps_must_be_nonnegative_integer")


def test_centrality_warnings_report_unmeasured_missing_axes_and_large_deltas():
    assert inventory_module._centrality_warnings([], 0.05)[0]["code"] == "centrality_unmeasured"
    probes = [{"probe_name": "capability_axes", "status": "measured", "measurement": {"baseline": {"capabilities": {"reasoning": 1}}, "ablated": {"capabilities": {"reasoning": 0}}}}]
    warnings = inventory_module._centrality_warnings(probes, 0.05)
    assert {item["code"] for item in warnings} >= {"centrality_axis_unmeasured", "high_dependency_risk"}


def test_probe_evidence_binding_is_candidate_only_and_preserves_warning_metadata():
    assertions = [{"target_id": "module-1", "role": "attention_component", "evidence": {"source": "graph"}}]
    report = {
        "probe_run_id": "probe-run",
        "profiles": list(DEFAULT_PROBE_PROFILES),
        "probes": [
            {"probe_id": "p1", "module_id": "module-1", "probe_name": "output_sensitivity", "status": "measured", "measurement_signature": "sig", "warnings": [{"code": "high_dependency_risk"}]},
        ],
    }
    bound = inventory_module._bind_probe_evidence(assertions, report)
    assert bound[0]["status"] == "candidate"
    assert bound[0]["evidence"]["probe_evidence"]["probe_run_id"] == "probe-run"
    assert bound[0]["evidence"]["probe_evidence"]["warning_codes"] == ["high_dependency_risk"]


def test_unseen_architecture_evaluation_rejects_invalid_universe_and_reports_metrics():
    with pytest.raises(ValueError, match="non-empty and disjoint"):
        evaluate_unseen_architectures([], [], dataset_id="d", universe_targets=[], held_out_group_ids=[], training_group_ids=[])
    with pytest.raises(ValueError, match="complete held-out target universe"):
        evaluate_unseen_architectures([], [], dataset_id="d", universe_targets=[], held_out_group_ids=["held"])
    with pytest.raises(ValueError, match="outside the declared"):
        evaluate_unseen_architectures(
            [{"group_id": "held", "target_id": "outside", "role": "r"}], [], dataset_id="d",
            universe_targets=[{"group_id": "held", "target_id": "inside"}], held_out_group_ids=["held"],
        )
    result = evaluate_unseen_architectures(
        [{"group_id": "held", "target_id": "one", "role": "r"}],
        [{"group_id": "held", "target_id": "two", "role": "r"}],
        dataset_id="d", universe_targets=[{"group_id": "held", "target_id": "one"}, {"group_id": "held", "target_id": "two"}], held_out_group_ids=["held"],
    )
    assert result["metrics"]["per_role"]["r"]["fp"] == 1
    assert result["metrics"]["target_coverage"] == 0.5


def test_build_inventory_reports_unsupported_graph_capture_without_isolated_model(tmp_path):
    report = build_model_inventory(FakeModel(), tmp_path / "inventory.sqlite", invoke=lambda model: model(1), capture_fx=True)
    assert report["graphs"] == [{"trace_kind": "not_run", "status": "unsupported", "nodes": [], "edges": [], "limitations": ["pass a separate isolated_model to enable graph capture"]}]
    assert report["runtime_permission_granted"] is False


def test_build_inventory_rejects_same_model_for_graph_capture(tmp_path):
    model = FakeModel()
    with pytest.raises(PermissionError, match="separate disposable"):
        build_model_inventory(model, tmp_path / "inventory.sqlite", isolated_model=model)
