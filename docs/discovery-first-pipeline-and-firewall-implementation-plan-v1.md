# Discovery-First Pipeline and Safety Firewall Implementation Plan — v1

**Status:** The deterministic scalar fixture, UTER v1 schema/validator, and focused tests are ported to topic branch `build/uter-v1-deterministic-evidence-20261207` from synchronized `origin/main` commit `54031a16d5e11d588c2cfd442c9160993ea10bc1`. The focused 12-test suite, schema check, and packaged-wheel check pass. This is a bounded contract implementation, not completion of the plan: existing-evidence adapters, proposal handoff, persistence migration, arbitrary-model qualification, and end-to-end UTER-to-export continuity remain subsequent work.
**Scope:** Extend discovery and scientific testing into a reproducible evidence-to-proposal path while preserving authorized model modification and validated export as active, first-class outcomes.

## 1. Product and architecture commitments

AUTOBLITERATUS is not a research-only inventory, and evidence collection is not a substitute for modification. Discovery must identify and test exact, snapshot-bound targets well enough to support precise, objective-specific surgery. The Python mutation firewall, explicit authorization, promoted mapping/capability gate, active transaction, rollback, regression/resource checks, and validated export/reload/model-card path remain authoritative.

Eligibility is scoped to an exact model snapshot, target set, operation, objective, evaluation scope, and policy. Unknown evidence prevents an unsupported claim or automatic selection for that scope; it does not require a complete census of the model and does not disable unrelated qualified edits or export. Neither evidence status, review, nor proposal readiness is permission to mutate.

## 2. Planned implementation boundary

The initial implementation increment introduced the following files on the current topic branch. Their presence establishes only the specific tested contract below; it does not establish proposal integration, arbitrary-model qualification, or export continuity:

- `tests/fixtures/toy_intervention.py`: deterministic scalar model, snapshot-bound target IDs, disposable-copy masking, source-state fingerprint checks, known regimes, and direct individual/joint measurements.
- `src/autobliteratus/core/target_evidence_schema_v1.json`: Draft 2020-12 UTER v1 JSON Schema, packaged with the Python distribution.
- `src/autobliteratus/core/target_evidence.py`: canonical record ID generation, schema and semantic validation, stale-snapshot checking, finite-number rejection, and optional complete-scope enforcement. This validator validates evidence; it does not authorize changes.
- `tests/test_uter_joint_removal_integration.py`: oracle, interaction, identity, completeness, malformed evidence, unknown target, and authorization-separation integration tests.

The toy fixture proves only its declared mathematical contract and code invariants. It is not evidence of semantic discovery accuracy on arbitrary pretrained models.

## 3. Implementation sequence and gates

### Phase A — deterministic evidence contract

1. Keep the current immutable model inventory and its existing v1 SQLite schema unchanged. UTER v1 is initially a versioned JSON artifact; persistence requires a separate append-only migration with explicit migration tests.
2. Run `toy-intervention-v1` on CPU scalar/float64 semantics with fixed configuration, no training or stochasticity, fixed input rows, and fixed task labels. Resolve targets to snapshot-scoped IDs; do not use target path names as functional evidence.
3. On a disposable model copy, measure baseline, each individual mask, and the joint mask separately in both declared regimes. Compare logits, per-example labels/predictions, MSE, accuracy, source fingerprints, and exact requested target sets against the fixture oracle.
4. Store the joint outcome as a separate experiment. Report the shifted-regime additive reference (MSE 2.0), directly measured joint MSE (1.0), and residual (-1.0) as an interaction diagnostic. Never infer a combined outcome by adding individual deltas. Do not estimate a population confidence interval from two deterministic examples.
5. Require all expected interventions, regimes, examples, and metrics to be accounted for. A missing/failed/skipped item, stale identity, invalid target, unintended source change, non-finite metric, or contradictory sample count yields an explicit partial/unknown/failed outcome, not a pass.

**Gate A:** exact fixture oracle parity; repeated run identity stability; changed-state identity change; disposable-copy attestation; unchanged source fingerprints; direct joint outcome and interaction residual recorded; malformed/stale/incomplete cases fail closed; UTER JSON Schema and runtime semantic validator pass.

### Phase B — UTER adaptation of existing evidence paths

1. Add explicit, versioned adapters from inventory snapshots, observed execution/FX traces, structural role candidates, unknown-factor probes, and detailed five-profile probes into UTER references or claims.
2. Retain legacy readers. Do not rewrite existing inventory/probe history or claim that the old schema was UTER. Backfilled/adapted records must name adapter/version, original source IDs, unavailable fields, and limitations.
3. Preserve evidence distinctions: path/shape resolution is structural evidence; graph participation is observed execution evidence; a role is a scoped hypothesis; controlled interventions are functional outcome evidence; replay is reproducibility evidence; human review is judgment; authorization is an independent permission decision.
4. Map legacy booleans and missing fields to explicit unknown/partial/unsupported statuses. They must not be upgraded to `intervention_assessed`, `replayed`, or `modification_eligible` without the corresponding exact evidence.
5. Bind intervention comparisons to the same snapshot, target IDs/set, evaluator/version, dataset/regime fingerprint, run settings, and relevant environment. On mismatch, mark incomparable or require a new baseline.

**Gate B:** source-to-UTER round-trip tests; old records remain readable and immutable; every adapter records provenance and missing fields; no silent status promotion; repeat capture yields a stable canonical record ID for equal content; content change or correction creates a distinct record/supersession link.

### Phase C — action-scoped proposal and firewall handoff

1. Define a versioned proposal that names the exact snapshot, target IDs, operation/parameters, desired effect, tolerated trade-offs, applicable regimes, linked UTER record digests, and required mapping, replay, regression, resource, and export gates.
2. Separate measured findings from user objective and preference. Review binds the exact proposal and UTER digest, reviewer, time, decision, rationale, and unresolved concerns. A record cannot be edited after review without generating a new digest and review.
3. Evidence-policy evaluation may say that a specific proposal is sufficiently evidenced for submission to the existing gates. It must not set `allow_mutation`, arm a mutation gate, fabricate a promoted mapping capability, start a transaction, or call a mutating stage.
4. Send any accepted proposal through existing independent mapping promotion/replay/regression/capability validation, explicit user authorization, armed firewall, active transaction, mutation stage, and rollback handling. Preserve their order and fail-closed behavior.
5. Keep the minimum necessary evidence scope proposal-specific. Unknown optional labels or unrelated modules must not block a different action whose exact target and required evidence are qualified.

**Gate C:** negative integration tests show that UTER alone, an accepted review alone, a proposal-ready state, stale evidence, wrong snapshot, wrong target set, or invalid mapping capability cannot pass the mutation firewall. Positive authorization must continue to require the already-established authorization, promoted capability, armed gate, and active transaction.

### Phase D — modification/export continuity (co-equal; always active)

1. Keep model modification work active in parallel with discovery work; do not defer it until model-wide discovery or every target label is complete.
2. Add/retain a positive end-to-end integration test using an explicitly authorized, fixture-backed operation: prepare an independent source and destination, verify the exact changed target/tensor set, execute within an active transaction, run regression/resource validation, and confirm rollback behavior on failure.
3. Export to a distinct artifact using the supported safe format, verify file/manifest digests and tensor coverage, reload via the safe loading path, compare logical state and outputs within declared tolerances, and generate a model card linked to the source, UTER/proposal, execution, and artifact identities.
4. Keep the export path independent of unrelated unknown fixture targets and optional discovery profiles. UTER execution references remain empty until a real execution has occurred and are populated only from observed results.
5. Keep artifact identity distinct from logical tensor-state identity. Hashes bind content to a trusted reference but do not authenticate provenance; signing requires a separate trust/key-management design.

**Gate D (release-blocking continuity check):** an authorized exact modification completes and yields a distinct, reloadable, validated artifact plus a model card; the no-authorization path remains blocked; export/reload failure does not produce a success state. This gate is independent from Gate A and must pass in the same integration increment that connects UTER to modification proposals.

**Existing continuity coverage to retain and extend:** `tests/test_quantization_integration.py::test_load_calibrate_edit_export_reload_and_infer` exercises authorized in-memory editing, validated Safetensors export, source preservation, reload, inference, and (for its selected model/configuration) model-card generation. It is the current positive-path integration anchor, not a UTER handoff test; it must remain passing as proposal integration is added. Its execution is dependency- and optional-backend-dependent, so every run must report the exact selected parameters and any skips/failures.

### Phase E — real-model discovery qualification

1. Build an independently annotated evaluation corpus grouped by architecture and model revision. Hold out complete architecture/model groups rather than random layers from seen models.
2. Report target coverage, per-role precision/recall, unsafe false positives, ambiguous/unknown rates, evidence completeness, intervention fidelity, input-regime coverage, interaction outcomes, resource effects, recovery success/cost, and failures/skips/truncation with denominators.
3. Use controlled interventions for scoped functional claims; do not infer causal effect from names, graph co-usage, or correlation. Preserve contradictory outcomes and uncertainty rather than collapsing evidence to a single confidence score.
4. Expand supported adapters incrementally. Unsupported architectures remain inspectable where possible and explicitly unknown for unsupported evidence; they do not become unsafe auto-targets.

**Gate E:** preregistered held-out evaluation thresholds and uncertainty analysis, independently reviewed labels, reproducible run artifacts, no leakage between train/validation/test architecture groups, and all supported pipelines retain the Gate D export continuity result.

## 4. Data, logging, and lifecycle requirements

- Store immutable UTER JSON records and lifecycle events append-only. A current status is a projection over evidence and lifecycle events, not a mutable field that erases history.
- Keep local evidence allowlisted and privacy-conscious. Do not store model weights, raw prompts, private user data, secrets, or unbounded exception payloads in the evidence record.
- Record run IDs, software/evaluator versions, source/model/dataset identities, device/dtype where material, declared scope, sample counts, and failure/skip reasons.
- Distinguish `candidate`, `structurally_supported`, `function_hypothesis`, `intervention_assessed`, `replayed`, `reviewed_for_proposal`, `proposal_ready`, `modification_eligible`, `applied`, and `export_validated`. `modification_eligible` is still not authorization; `applied` is not validated export.
- Preserve uncertainty methods and sample sizes. A deterministic known-answer fixture has no population uncertainty estimate; real-model intervals require a justified paired sampling procedure and explicit assumptions.
- Emit telemetry for expected versus observed measurements and export stages, including all failures and skips. No stage success percentage may omit failed, skipped, unsupported, or truncated attempts from its denominator without showing that exclusion.

## 5. Implementation ownership and boundaries

Python remains the source of truth for model loading, inventory/probing, evidence validation, proposal policy, mutation authorization, transactions, regression checks, and export. SQL remains append-only storage/query infrastructure after a deliberate migration. JSON is the versioned interchange contract. Browser/UI layers may display evidence and collect preferences/review but may not edit model state or promote evidence. Optional Rust/Triton/JAX/Turing/Lean components remain out of this increment and may not be required to modify or export a model.

## 6. Definition of done for the current increment

- The fixture source model is deterministic, copy-isolated, fingerprinted, and tested against all exact oracle values in both regimes.
- A versioned UTER JSON Schema is packaged; canonical IDs and runtime validation reject malformed, stale, non-finite, internally inconsistent, and incomplete-as-complete records.
- Integration tests retain baseline, both single interventions, and a separately measured joint intervention; they record the interaction residual without fabricating uncertainty.
- A valid evidence record cannot authorize mutation, and the existing firewall is unchanged.
- The implementation plan keeps evidence discovery primary and the authorized edit-to-validated-export path co-equal and continuously active.
- Targeted checks and the strongest runnable export-continuity tests pass. Any skipped check is named with its exact dependency/toolchain reason; no arbitrary-model discovery or export qualification is claimed from the toy fixture.

**Status on 2026-12-07:** The deterministic fixture/schema/validator portion is implemented and its focused 12-test suite passes. An isolated wheel includes the schema and `jsonschema` runtime dependency. The repository-wide `make test` collection is blocked by missing `torch` and `yaml`, and the strongest existing model export/reload integration was not run in this environment. Gate D therefore remains open; this branch does not yet connect UTER records to mutation proposals or establish UTER-linked safe export/reload/model-card continuity. Preserve that continuity as a co-equal project outcome while building the adapters and action-scoped handoff.
