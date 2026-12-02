# Model Target Evidence Record and Deterministic Intervention Fixture — v1 Design

**Status:** Design specification. The initial fixture, UTER v1 JSON Schema/runtime validator, and contract-test files currently exist only in the preserved, uncommitted worktree; they are not included or validated by this specification check-in. This document is not qualification of arbitrary-model discovery or export continuity.
**Purpose:** Make discovery and testing the project's evidence engine for precise model modification, while preserving the model-edit, validated-export, reload, and model-card path as first-class product requirements.

## 1. Design commitment

AUTOBLITERATUS is both a model discovery/testing system and a model modification/export system. Discovery is not a substitute for modification and export; it supplies the target identity, functional hypotheses, measured effects, uncertainty, and risk needed to make modification deliberate. A qualified proposal still flows through the existing Python mutation firewall, explicit authorization, active transaction, regression/resource checks, rollback, validated artifact export, reload, and model-card generation.

This design adds an evidence contract; it does not remove or silently narrow the exportable modification capability. It does not require every possible layer of a model to be understood before any model can be modified or exported. Eligibility is scoped to the exact target, operation, model snapshot, objective, and declared evidence requirements. Unknown or incomplete evidence must prevent an automatic claim or automatic target selection for that scope; it must not erase unrelated qualified targets, disable export, or convert the whole project into a research-only tool. Existing mutation gates remain in force and are not weakened.

## 2. Deterministic fixture: `toy-intervention-v1`

### 2.1 What the fixture tests

This fixture is a contract test for identity binding, intervention isolation, individual-versus-combined effects, evidence completeness, interaction reporting, and proposal handoff. Its labels and expected numerical outcomes are known because the fixture is deliberately constructed. Passing it does **not** show that the discovery system can infer semantic roles in arbitrary pretrained models. That requires independently labeled, held-out architecture/model evaluation.

The fixture has two named target modules:

- `signal_path`: carries the task-relevant signal.
- `shortcut_path`: carries a feature correlated with the label in one regime and deliberately reversed in another.

The names are test-oracle identifiers only. The inference under test must receive stable target IDs and observations; it must not use these names as evidence that one path is useful or harmful.

### 2.2 Deterministic model definition

The model accepts two scalar features per example, `x = (a, b)`, and contains the named `signal_path` and `shortcut_path` modules. Each path is a deterministic identity/scale-one module. The readout computes:

```text
s = signal_path(a)       # s = a
q = shortcut_path(b)     # q = b
logit = s + q + (s * q)  # fixed, explicit nonlinear interaction
prediction = 1 if logit >= 0 else -1
```

There is no training, random initialization, dropout, stochastic sampling, optimizer, or data augmentation in this fixture. Any implementation using a framework must set all constants explicitly, run inference/evaluation mode, and use CPU float64 (or exact scalar arithmetic) for the oracle test. Fix and record the model/config/schema versions. The intervention runner must create a disposable copy and mask the requested module output to zero; in this fixture, that is functionally equivalent to removing that path. The source model is fingerprinted before and after every intervention and must remain unchanged.

### 2.3 Fixed evaluation regimes and oracle results

There are two regimes, each with exactly two examples. The labels are the task definition: `y = a`.

| Regime | `(a, b, y)` rows | Meaning |
|---|---|---|
| `in_distribution` | `(1, 1, 1)`, `(-1, -1, -1)` | Shortcut feature agrees with the task signal. |
| `distribution_shift` | `(1, -1, 1)`, `(-1, 1, -1)` | Shortcut feature conflicts with the task signal. |

For each regime report mean squared logit error, `mean((logit - y)^2)`, and classification accuracy under the fixed `logit >= 0` threshold. The exact oracle is:

| Intervention | Active paths | ID logits | ID MSE / accuracy | Shift logits | Shift MSE / accuracy |
|---|---|---|---:|---|---:|
| Baseline | `signal_path`, `shortcut_path` | `3, -1` | `2.0 / 1.0` | `-1, -1` | `2.0 / 0.5` |
| Remove `signal_path` only | `shortcut_path` | `1, -1` | `0.0 / 1.0` | `-1, 1` | `4.0 / 0.0` |
| Remove `shortcut_path` only | `signal_path` | `1, -1` | `0.0 / 1.0` | `1, -1` | `0.0 / 1.0` |
| Remove both together | neither | `0, 0` | `1.0 / 0.5` | `0, 0` | `1.0 / 0.5` |

The oracle illustrates why target effects are scoped to input regimes and why combinations must be tested directly. On `distribution_shift`, the baseline MSE is 2.0; removing `signal_path` changes it by +2.0 and removing `shortcut_path` changes it by -2.0. Summing those isolated deltas predicts MSE 2.0 for the combined removal, but the directly measured combined MSE is 1.0 because the `s*q` interaction term also disappears. The combined result must be recorded as its own intervention, never inferred by adding single-target effects.

The fixture supports the narrow statement that `shortcut_path` is harmful on this deliberately constructed shifted regime under this declared task metric, while `signal_path` is essential to that regime. It does not support a universal claim that shortcut-like modules are harmful, that the model has a real-world defect, or that the components' production semantics are known.

### 2.4 Required fixture tests

The first implementation increment should test all of the following:

1. **Reproducibility:** repeated inventory capture of the same fixture/config gives identical structure and snapshot identities; changed fixed state/config yields a changed snapshot identity.
2. **Target binding:** every intervention names snapshot-scoped module IDs and paths; a wrong, stale, or cross-snapshot ID is rejected or stays `unknown`.
3. **Baseline oracle:** exact predictions and per-regime MSE/accuracy match the table above.
4. **Single-target isolation:** each single intervention changes only its declared module output; source weights/state and the other path remain unchanged; the post-run source fingerprint matches the pre-run fingerprint.
5. **Combination isolation:** the joint intervention names both exact target IDs, tests them together on the same fixture and regimes, and records the result separately from both individual records.
6. **Interaction reporting:** calculate and record the combined-versus-additive residual for the declared metric; do not fabricate a confidence interval from this two-example fixture.
7. **Completeness accounting:** record expected and observed regimes/examples/metrics. Missing examples, skipped regimes, non-finite values, failed removal, or truncated runs result in `partial`, `unknown`, or `failed`, never a pass.
8. **Negative-path safety:** wrong target, extra unintended target, mutation of the source model, mismatched model identity, malformed metrics, non-finite values, missing baseline, and adapter exception all fail closed with structured reasons; restore the disposable source only as recovery, not as a reason to mark the probe passed.
9. **Handoff without mutation permission:** a passing fixture can create a proposal-ready test artifact, but cannot authorize the mutation firewall or bypass the existing replay, regression, transaction, rollback, and export checks.
10. **Export continuity:** an integration test must still execute an explicitly authorized, fixture-backed model modification through the existing mutation transaction and produce a validated, reloadable export plus a model card. This check is independent of whether unrelated fixture targets or optional probe profiles are unknown.

These are deterministic contract tests, not representative performance tests and not evidence of real-model discovery accuracy.

## 3. Unified target evidence record (UTER) v1

### 3.1 Identity and immutability

The UTER is an append-only, schema-versioned record for one target on one exact model snapshot. Records are content-addressed from canonical JSON excluding generated storage timestamps and excluding the record's own ID. Repeated capture of the same defined content yields the same digest. Store separate identities for:

- `structure_id`: canonical config and architecture structure identity.
- `snapshot_id`: exact model-state snapshot identity, bound to source/revision metadata and canonical named tensor content hashes.
- `target_id`: snapshot-scoped module/tensor/subgraph identity; never reuse it as a cross-revision semantic identity.
- `record_id`: digest of the immutable evidence-record payload.
- `artifact_sha256`: exact bytes of any exported file or manifest; do not conflate this with the logical state digest.

A hash binds a record to a value relative to a trusted reference; it does not authenticate origin. If signing is added, signature and trust-root metadata are separate fields and require a key-management design. Corrections create a superseding record; prior observations are not edited in place.

### 3.2 Required top-level shape

```json
{
  "schema": "autobliteratus.target-evidence/v1",
  "record_id": "target-evidence:v1:<sha256>",
  "created_at": "<UTC timestamp>",
  "model": {},
  "target": {},
  "claims": [],
  "observations": {},
  "interventions": [],
  "completeness": {},
  "risk_assessment": {},
  "review": {},
  "proposal_refs": [],
  "execution_refs": [],
  "supersedes": null,
  "limitations": []
}
```

The shape is normative. A Draft 2020-12 JSON Schema and runtime validator currently exist only in the preserved, uncommitted worktree at `src/autobliteratus/core/target_evidence_schema_v1.json` and `src/autobliteratus/core/target_evidence.py`; they are not published or validated by this design-spec check-in. Append-only SQL persistence and migration tests remain future implementation tasks. Required values cannot be silently defaulted to a positive status. Unknown, unavailable, partial, and failed are first-class values with reasons.

### 3.3 Required field groups

| Group | Required contents |
|---|---|
| `model` | `structure_id`, `snapshot_id`, model/config identity, source revision or local-import identity, logical state digest algorithm/version, framework/runtime versions, and declared device/dtype where relevant. Include exact file digests separately when source artifacts are available. |
| `target` | `kind` (`module`, `tensor`, or explicitly defined `subgraph`), snapshot-scoped `target_id`, canonical path, aliases, module/tensor type, exact tensor bindings (names, shapes, dtypes), parent/child and observed data-flow/call references, and target-selection scope. Record tied/shared-weight groups and whether the operation is broader than one module. |
| `claims[]` | Each role/function hypothesis separately: taxonomy/version, claim text or controlled role code, status (`candidate`, `structurally_supported`, `experimentally_supported`, `contradicted`, `unknown`, `unsupported`), supporting and contradicting evidence references, detector/human source, scope, and limitations. Never promote a claim merely because a path or name resolved. |
| `observations` | Inventory and trace IDs, trace kind, observed input regime/profile, graph/module participation, capture status, environment, probe/detector versions, and explicit limitations. Graph capture is evidence for tested paths, not proof of all execution. |
| `interventions[]` | Unique intervention ID; exact sorted target set; type (mask, ablate, remove, or other declared operation); baseline/control and candidate run IDs; `individual` or `combination`; parent experiment IDs where relevant; disposable-copy attestation; exact before/after target and model-state digests; unintended-change check; datasets/splits/input regime IDs and fingerprints; metric definitions/units/directions; sample counts and per-sample or sufficient-statistic outcomes; deltas and uncertainty method/value when statistically supported; resource outcomes; recovery procedure and after-recovery outcomes; run status and failure/skip reasons. No raw prompts or private user data by default. |
| `completeness` | Expected versus observed target/profile/regime/sample/metric counts; missing items with reason; whether all required tests for the declared scope completed; truncation state; explicit scope statement. `complete` applies only to that declared assessment scope, never to the entire model by implication. |
| `risk_assessment` | Objective-specific measured risks by capability/regime, relevant thresholds, uncertainty, high-impact warnings, untested conditions, reversibility/rollback status, and the rule version that derived summaries. Derived warning summaries must link back to measurements. |
| `review` | Reviewer identity or local actor reference, timestamp, exact record digest reviewed, declared objective/desired effect, decision (`accept_for_proposal`, `reject`, `request_more_evidence`), rationale, and unresolved concerns. Human review records judgment; it cannot alter measurements or turn missing evidence into a measured pass. |
| `proposal_refs` | Proposal ID/version, exact source snapshot, target IDs and operation parameters, intended effect, tolerated trade-offs, required gates, and reference to reviewed evidence. A proposal is not authorization. |
| `execution_refs` | When executed: authorization and transaction IDs, actual changed target/tensor set, before/after state digests, regression/resource results, rollback result if applicable, exporter result, exact artifact hashes, reload validation, and model-card artifact reference. Empty until execution; never pre-populated as an expected success. |
| `limitations` / `supersedes` | Explicit non-claims, unsupported modes, known confounds, provenance limits, and links to earlier records superseded by new measurements. |

### 3.4 Measurement and uncertainty rules

- Every metric declares name, unit, favorable direction, evaluator/version, input split/regime, aggregation, sample count, baseline, post-intervention value, and delta. Metric directions and acceptance thresholds are established before comparing candidate results.
- Preserve per-example outcomes when feasible or sufficient statistics plus a documented derivation. Do not report population-level uncertainty from a tiny deterministic fixture. For real evaluation, select a justified paired uncertainty procedure, report interval/method and sample size, and distinguish sampling uncertainty from model/design uncertainty.
- Keep structural evidence, functional-role claims, intervention outcomes, user-desired objectives, and authorization as separate concepts. User labels can define the goal but cannot rewrite observed results.
- Comparison runs must be bound to matching model snapshot, evaluator, dataset/split, generation settings, and applicable software/device context. If a binding differs, mark the comparison incomparable or require a new baseline.
- Combined removals and other multi-target changes are separately executed and recorded. Interaction metrics compare the directly measured joint outcome with a declared additive reference only as a diagnostic; they never substitute for the joint experiment.

## 4. Evidence and promotion lifecycle

Lifecycle entries are append-only events. The displayed current state is a computed projection of those events and evidence references, not a mutable field that can erase history. A target may have several claims and interventions at different states simultaneously.

### 4.1 Target/claim states

| State | Meaning | May it authorize or execute a modification? |
|---|---|---|
| `candidate` | Proposed by names, config, graph heuristics, user navigation, or another weak clue. | No. |
| `structurally_supported` | Exact target resolves on the bound snapshot; paths, shapes/bindings, and any claimed concrete execution references are validated for declared scope. | No; structure is not functional role or removal impact. |
| `function_hypothesis` | A versioned role/function claim is explicit, with supporting/contradicting evidence and scope. It may remain uncertain. | No. |
| `intervention_assessed` | Required scoped baseline and isolated individual/joint intervention measurements completed, with exact target set, completeness, and risks recorded. | No. |
| `replayed` | Independent replay meets the declared equality/tolerance contract and identity bindings. | No; replay is evidence, not permission. |
| `reviewed_for_proposal` | A human reviewed this exact record and objective and chose to proceed, reject, or request more evidence. | No. |
| `proposal_ready` | A precise operation and expected trade-offs reference the reviewed evidence and satisfy the proposal's stated evidence policy. | Not by itself. |
| `modification_eligible` | The existing mapping/capability promotion gate, regression/resource requirements, model identity, and proposal-specific evidence requirements validate for this exact action and snapshot. | Still not authorization. The existing explicit user authorization, armed firewall, and active transaction are required. |
| `applied` | An authorized transaction completed, and actual changed tensors/targets and resulting state are recorded. | Execution has occurred; export remains pending. |
| `export_validated` | The exporter produced a distinct artifact; checksums/manifests, load/reload, tensor coverage, and model-card requirements passed. | This is the completed modification deliverable for that artifact. |

`unknown`, `partial`, `failed`, `contradicted`, `unsupported`, `rejected`, and `stale` are explicit non-promoting outcomes. New evidence may create a new record and advance its state; it must not retroactively rewrite a prior outcome. A role claim can remain `unknown` while a different, sufficiently evidenced exact operation is assessed; eligibility is per action and policy, not a universal claim that the whole model is understood.

### 4.2 Non-bypass invariants

1. No state before `modification_eligible` grants permission; even that state is only a qualified capability, not user authorization.
2. The existing runtime mapping promotion gate, mutation firewall, transaction/rollback, regression/resource checks, and validated exporter remain authoritative. This design does not replace or weaken them.
3. A boolean `removal_supported`/`quality_preserved` result may be stored as an adapter summary, but cannot alone stand in for the declared measurements and completeness needed by a proposal. Legacy reports require an explicit versioned adapter and retain their lower evidence status.
4. Evidence for one model snapshot, target, objective, or operation cannot silently qualify another. Changed identity, target set, evaluator, or material evaluation regime requires revalidation or a new assessment.
5. Unknown evidence blocks automated claims and automated target selection only where required by the declared policy; it does not disable unrelated modification/export paths or force whole-model discovery to be complete.
6. A successful discovery/test pipeline must lead to an export-capable, independently validated modification path. Research-only output is not acceptance for this project.

## 5. Implementation and acceptance sequence

1. Implement the deterministic fixture and oracle tests, including individual and combined ablations and negative safety paths.
2. Publish a JSON Schema and canonicalization/version rules for the UTER; the initial schema/validator exists, while append-only persistence and migration tests remain pending and must not overwrite current inventory history.
3. Adapt current inventory, graph, and probe outputs into UTER references. Retain old report readers during migration; prevent structural mapping checks and boolean unknown-factor probes from claiming the richer `intervention_assessed` state.
4. Add action-scoped proposal validation and evidence display, with human review recorded against an exact record digest.
5. Run an end-to-end authorized fixture modification through transaction/rollback, validated Safetensors-compatible export, reload verification, and model card. This export continuity check is required in the same increment as evidence integration.
6. Only then qualify discovery on real supported models and an independently annotated held-out architecture/model corpus. Report coverage, precision/recall, unsafe false positives, unknown rate, intervention fidelity, regime coverage, uncertainty, recovery behavior, and failure/truncation denominators.
7. Expand coverage and robustness iteratively. Do not claim arbitrary-architecture reliability from the deterministic fixture or a small catalog. Keep the modification/export workstream active in parallel and measure it independently from the research workstream.

## 6. Explicit non-claims

The fixture validates code contracts and known mathematical outcomes; it does not validate arbitrary role inference. Structural IDs bind objects to snapshots but do not make semantic identities universal across model revisions. An observed intervention supports a conclusion only for its model snapshot, target, operation, dataset, evaluator, and runtime. A risk warning does not itself decide user intent. A reviewed proposal or promoted capability does not replace explicit authorization. A successful test suite is not proof of general model safety. A completed evidence record does not itself modify or export a model—the project must continue to deliver that capability through its authorized modification and validated-export pipeline.
