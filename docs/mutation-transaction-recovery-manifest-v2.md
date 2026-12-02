# Mutation Transaction Checkpoint and Journal v2 — Draft

**Status:** Draft schema/design only. No startup recovery scanner, journal writer, owner liveness check, artifact sidecar, or runtime manifest-v2 migration is implemented by this document.
**Baseline:** `origin/main` at `ce4ab2a`.
**Scope:** Add enough durable ownership and ordered journal evidence to classify an interrupted transaction safely, reconcile published exports, and preserve the existing explicit mutation authorization and validated-export gates.

## 1. Why v2 is needed

The v1 checkpoint manifest contains a stage, a status, an optional model revision, and a pre-mutation fingerprint. `state.pt` contains the pre-mutation state. The manifest is atomically replaced, but the parent directory is not fsync'd. There is no transaction ID in the manifest, no owner identity, no post-state durability, and no startup recovery implementation.

The current process keeps transaction flags and published-artifact registrations in memory. A child exit discards them. In particular, `published_artifacts` is serialized only by `commit()` or `rollback()`. A crash after an export is atomically published but before the terminal manifest is written can leave an export with no durable transaction reference.

V2 separates three concerns:

1. **Manifest:** a replaceable, validated projection of the latest durable transaction state.
2. **Journal:** an append-only sequence of state-transition and artifact-publication events; authoritative if its head and the manifest differ after a crash.
3. **Export sidecar:** a transaction ID written with every published artifact so startup can find orphaned outputs.

JSON Schema files:

- [`schemas/mutation-checkpoint-manifest-v2.schema.json`](schemas/mutation-checkpoint-manifest-v2.schema.json)
- [`schemas/mutation-journal-event-v2.schema.json`](schemas/mutation-journal-event-v2.schema.json)

These schemas validate record shape only. They cannot prove fsync occurred, events are correctly ordered, a fingerprint is truthful, or an artifact is safe to load.

## 2. Manifest shape changes

The v2 manifest adds:

- `transaction_id`: immutable 128-bit random transaction identifier.
- `owner`: stable `owner_id`, privacy-preserving `host_id`, boot ID, PID, process-start token, start time, and optional heartbeat time. PID alone is never enough because it can be reused. A heartbeat is diagnostic, not sole proof of liveness.
- `model`: before/after/restored fingerprints, fingerprint algorithm, model revision, and source identity where known. The source path itself is not required in the manifest.
- `checkpoint`: relative path, serialization format, SHA-256, and byte length for `state.pt`.
- `journal_head`: fixed journal filename/format, hash algorithm, last contiguous sequence number, and final event digest.
- `published_artifacts`: durable intent/published/validated/quarantined records with paths relative to an allowlisted export root, artifact IDs, kinds, and content hashes when available.
- `recovery`: an explicit `pending`, `abandoned_clean`, `abandoned_conflict`, or `abandoned_unverified` classification with time and reason.

The complete field constraints are in the manifest schema. Paths must be relative to a configured root; reject absolute paths, traversal, symlinks, and any resolved path outside the root. Do not store credentials, raw prompts, model weights in the manifest, or unbounded exception text.

## 3. Journal event model

Each newline-terminated JSON record in `journal.jsonl` includes the transaction ID, a 1-based contiguous sequence, event ID/type, UTC time, owner ID, optional from/to status, bounded payload, previous-event SHA-256, and event SHA-256.

The journal is authoritative. On startup:

- Verify every complete record against its schema, transaction ID, sequence, canonical event hash, and previous-event hash.
- Verify the manifest's `journal_head` agrees with the last complete journal record.
- If a final line is torn, malformed, missing, or hash-mismatched, mark the transaction `recovery_required`; preserve all bytes and do not infer the missing event.
- If the journal is ahead of the manifest because the process died between durable append and manifest replacement, rebuild the manifest projection from the validated journal and record the reconciliation.
- If the manifest claims an event that is absent from the journal, or the sequence has a gap, fail closed as `recovery_required`.

The event digest detects accidental corruption/reordering. It is not a signature and does not authenticate against an attacker able to rewrite the journal and recompute its hashes.

## 4. Required write/fsync ordering

A successful `fsync` on the data file alone is not a claim that its containing directory entry survived power loss. Runtime implementation must use one writer/lock and follow this order:

### Creating a checkpoint

1. Create a unique private staging directory under `mutation_checkpoints/` with restrictive permissions.
2. Write `state.pt`; flush and `fsync` the file; calculate SHA-256 and byte length; `fsync` the staging directory.
3. Create `journal.jsonl` and append sequence 1 (`armed`); flush and `fsync` the journal file; `fsync` the staging directory.
4. Write the initial manifest to a same-directory temporary file; flush and `fsync` it; atomically replace `checkpoint.json`; `fsync` the staging directory.
5. Atomically rename the complete staging directory to its final transaction directory; `fsync` the `mutation_checkpoints/` parent directory.
6. Only then permit a mutation stage to start.

A hidden staging directory left before step 5 is never an armed transaction. On startup, move it intact to an `incomplete/` quarantine directory after obtaining the workspace lock; do not load its `state.pt` as a valid recovery checkpoint.

### Recording each state transition

1. Serialize one canonical UTF-8 JSON event plus `\n`.
2. Under the transaction's single-writer lock, write the complete record using append semantics; flush and `fsync` `journal.jsonl`. On first creation, fsync its parent directory too.
3. Update the manifest projection through a same-directory temporary file: flush, `fsync`, `os.replace`, then `fsync` the parent directory.
4. Do not report the transition durable before both required syncs complete. If journal fsync succeeds but manifest update fails, the journal wins and startup repairs the projection. If journal append/fsync fails, do not proceed to the next side effect.

The protocol must account for platform-specific directory fsync support. If a platform cannot provide the documented durability contract, record that limitation and fail closed for workflows requiring crash recovery; do not describe the platform's guarantee as equivalent.

## 5. Status and recovery classification

Suggested durable states are `armed`, `mutation_started`, `mutation_finished`, `commit_requested`, `committed`, `rollback_requested`, `rolled_back`, `recovery_required`, `abandoned_clean`, `abandoned_conflict`, and `abandoned_unverified`.

Never resume or auto-commit an interrupted mutation. The current pipeline retains the changed weights only in process memory; it does not persist a post-mutation model state from which a new process could safely roll forward. On restart, the original source model should still match `before_fingerprint`; this proves only that no durable weight change survived. It does **not** prove the old process rolled back or that no output artifact was published.

After taking an exclusive workspace lock, classify nonterminal checkpoints as follows:

- **Live owner:** same host and boot ID, matching PID and process-start token → leave untouched; never recover a live transaction.
- **Dead owner and loaded model matches `before_fingerprint`:** `abandoned_clean`; preserve the checkpoint for audit, then quarantine uncommitted artifacts using their transaction sidecars.
- **Model fingerprint differs:** `abandoned_conflict`; block mutation/export and require explicit operator action.
- **Model cannot be loaded, identity is unavailable, owner cannot be checked, or journal is damaged:** `abandoned_unverified` / `recovery_required`; preserve all material and block.
- **Terminal `committed` or `rolled_back`:** no recovery; retention policy may archive later after integrity verification.

`abandoned_clean` must never be reported as `rolled_back`: no live model was restored by the prior process. Recovery classifies durable state; it never grants mutation permission, promotes a capability, or validates the scientific quality of an export.

## 6. Artifact publication protocol

An artifact must be discoverable even if the process dies immediately after publication:

1. Write and fsync an `artifact_intent` event naming the transaction ID and a root-relative destination before publication.
2. Publish to a unique staging path, validate it, and calculate the artifact digest.
3. Include a small `.mutation-txn.json` sidecar containing the transaction ID, artifact ID, kind, relative path, and digest. It must not contain secrets or model weights.
4. Atomically publish the directory; fsync the parent directory.
5. Append and fsync `artifact_published`, then `artifact_validated` only after all validation gates pass.
6. Commit only after all expected artifacts are represented durably and their validation results are successful.

Startup scans only configured export roots and only follows paths that resolve within those roots. Any artifact whose transaction is nonterminal or absent is quarantined, never loaded or presented as a successful export. Quarantine is idempotent and preserves original bytes and metadata for review.

## 7. Commit and rollback ordering

### Commit

Compute and validate the final fingerprint while active. Persist `commit_requested`; persist terminal `committed` only after artifact validation and all required gates. The in-memory `active=False` / `committed=True` flags change only after the durable terminal event and manifest projection succeed. If a write fails before that point, the transaction remains eligible for in-process rollback.

### Rollback

Persist `rollback_requested`; restore the original model and verify `restored_fingerprint == before_fingerprint`; quarantine or remove registered unpublished artifacts idempotently; persist `rolled_back`; only then clear `active` and set `rolled_back=True`. If any step fails, retain an active/recovery-required state and return a structured failure; never claim a completed rollback.

These ordering rules address the manifest-write failure windows in the current implementation but do not solve power-loss guarantees unless the file and directory sync protocol above is implemented.

## 8. Owner identity and locking

Owner fields are for liveness and audit, not authorization:

- `host_id`: a stable hash of a local host identifier, not a raw hostname.
- `boot_id`: unique per OS boot; required so a reused PID after reboot is not mistaken for the original owner.
- `pid` and `process_start_token`: together distinguish the current process from a reused PID. Platform adapters must define the token. If it cannot be checked reliably, owner status is unknown and startup does not auto-quarantine.
- `owner_id`: random per transaction and referenced by journal events.

An exclusive lock protects both mutation and startup recovery within one workspace. Network filesystems with weak advisory-lock or rename semantics are not qualified by this draft. Timestamps and heartbeats alone cannot establish that a process is dead.

## 9. Required fault-injection tests before implementation is called complete

- Kill after every checkpoint creation step; distinguish an unpublished staging directory from a complete armed transaction.
- Kill after journal fsync but before manifest replace; reconstruct the manifest from the journal.
- Kill after each mutation, artifact intent/publication, commit, and rollback transition.
- Corrupt/truncate a journal line, alter a sequence, break the hash chain, or make the manifest head disagree; remain `recovery_required` and preserve bytes.
- Reuse a PID with a different process-start token; do not classify the new process as the transaction owner.
- Keep a live owner; prove the startup scanner leaves it untouched.
- Verify matching, mismatching, unavailable, and unloadable model fingerprints produce the exact classifications above.
- Kill after output rename but before registration/commit; find the output via its sidecar and quarantine it.
- Verify a committed, fully validated artifact is not quarantined; an uncommitted artifact is never loadable/advertised as success.
- Run recovery twice; the second run is idempotent and does not destroy evidence.
- On each failure, verify explicit authorization, promoted mapping, regression/resource, rollback, and safe-export gates remain unchanged and mandatory.

## 10. Migration and scope limits

V1 checkpoints remain readable as legacy evidence. A migration tool may parse a v1 manifest and compute a current checkpoint-file digest, but it cannot invent owner identity, a missing journal, a post-state fingerprint, or artifact references. V1 `armed` checkpoints therefore migrate only to `abandoned_unverified` unless a separately reviewed operator reconciliation proves more.

This proposal does not implement a database, a resumption mechanism, an automated rollback into a new process, a signed journal, or a new mutation permission path. The first implementation increment should be limited to schema validation, fsync/ordering primitives, and fail-closed startup classification; auto-recovery should remain disabled until the crash matrix passes on every supported filesystem/runtime.
