# Telemetry spool bounded-reader test templates

**Status:** Draft templates; not executed after the 2026-12-27 sandbox reset.
**Source:** `src/autobliteratus/observability/telemetry_spool.py:_read_events`
**Targets:** guarded `stat()` failures at lines 350, 360, and 378; outer `OSError` handling at lines 412–413.

These templates use deterministic fault injection. A blanket `Path.stat` patch is incorrect because `Path.is_file()` calls `stat()` before the guarded reader branches. The helper below raises only when the caller is the intended source line.

```python
import traceback
from pathlib import Path


def _fail_stat_at_line(monkeypatch, source_line, *, target_name=None):
    original_stat = Path.stat
    hits = {"count": 0}

    def patched(path, *args, **kwargs):
        caller = traceback.extract_stack()[-2]
        if caller.lineno == source_line and (
            target_name is None or path.name == target_name
        ):
            hits["count"] += 1
            raise OSError(f"synthetic stat failure at line {source_line}")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", patched)
    return hits
```

The repository already provides `_valid_event`, `_run_spool`, `_phase`, and `_read_events` tests. Reuse those helpers and fixed UUIDs; do not use timing, real permission changes, or concurrent races.

## 1. Record-limit follow-up stat failure

Target lines 348–356. Set `_MAX_SPOOL_RECORDS = 1`, write two valid records, and inject the failure only at reader line 350:

```python
def test_record_limit_stat_failure_marks_unread_records(tmp_path, monkeypatch):
    run_id = "11111111-1111-4111-8111-111111111111"
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / "records.jsonl").write_bytes(
        _event_line(_valid_event(run_id, attempt=1))
        + _event_line(_valid_event(run_id, attempt=2))
    )
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_RECORDS", 1)
    hits = _fail_stat_at_line(monkeypatch, 350)

    events, malformed = spool_module._read_events(spool, run_id)

    assert hits["count"] == 1
    assert len(events) == 1
    assert malformed == 1
```

This proves that the accepted prefix survives and the unread remainder is counted when the reader cannot inspect it.

## 2. Aggregate-byte-limit follow-up stat failure

Target lines 357–366. Make the byte budget equal to the exact size of two complete lines. After both lines are consumed, the next loop computes `remaining == 0`; inject at line 360:

```python
def test_aggregate_byte_limit_stat_failure_fails_closed(tmp_path, monkeypatch):
    run_id = "22222222-2222-4222-8222-222222222222"
    spool = tmp_path / "spool"
    spool.mkdir()
    payload = _event_line(_valid_event(run_id)) * 2
    (spool / "first.jsonl").write_bytes(payload)
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_BYTES", len(payload))
    hits = _fail_stat_at_line(monkeypatch, 360)

    events, malformed = spool_module._read_events(spool, run_id)

    assert hits["count"] >= 1
    assert malformed >= 1
```

Do not assert a platform-specific `stat()` call count; assert the fail-closed result and the targeted hit.

## 3. Oversized-record drain stat failure

Target lines 372–384. Use a small valid prefix followed by an oversized unterminated record. Admission must pass before the drain branch is reached, so return a bounded synthetic size only for the guarded admission stat and inject the failure at line 378:

```python
def test_oversized_record_drain_stat_failure_stops_recovery(tmp_path, monkeypatch):
    run_id = "33333333-3333-4333-8333-333333333333"
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setattr(spool_module, "_MAX_EVENT_BYTES", 32)
    prefix = _event_line(_valid_event(run_id))
    (spool / "worker.jsonl").write_bytes(prefix + b"X" * 4096 + b"\n")
    monkeypatch.setattr(spool_module, "_MAX_SPOOL_BYTES", 33)
    original_stat = Path.stat
    hits = {"count": 0}

    def patched(path, *args, **kwargs):
        caller = traceback.extract_stack()[-2]
        if path.name == "worker.jsonl" and caller.lineno == 342:
            real = original_stat(path, *args, **kwargs)
            return type("Stat", (), {"st_size": 33, "st_mode": real.st_mode})()
        if path.name == "worker.jsonl" and caller.lineno == 378:
            hits["count"] += 1
            raise OSError("synthetic stat failure at line 378")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", patched)

    events, malformed = spool_module._read_events(spool, run_id)

    assert hits["count"] >= 1
    assert malformed >= 1
```

If the implementation changes its bounded-read size, derive the budget from the actual configured limits rather than hard-coding a call count.

## 4. Candidate `open()` OSError

Target lines 412–413. Create `a-bad.jsonl` and `b-good.jsonl`, patch only `Path.open` for the bad path, and assert that the good file is still accepted and malformed count increases by one.

```python
def test_reader_open_oserror_counts_file_and_recovers_later_file(tmp_path, monkeypatch):
    bad = spool / "a-bad.jsonl"
    good = spool / "b-good.jsonl"
    bad.write_bytes(b"not-used\n")
    good.write_bytes(_event_line(_valid_event(run_id)))
    original_open = Path.open

    def fail_bad_open(path, *args, **kwargs):
        if path == bad:
            raise OSError("synthetic open failure")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_bad_open)
    events, malformed = spool_module._read_events(spool, run_id)
    assert len(events) == 1
    assert malformed == 1
```

Use the actual fixture setup for `run_id` and `spool`; the snippet is a test body template, not a standalone file.

## 5. Admission `stat()` OSError

Target lines 341–345 and 412–413. Inject at reader line 342 only for `a-race.jsonl`; this avoids intercepting `is_file()` and `is_symlink()`:

```python
def test_reader_admission_stat_oserror_recovers_other_files(tmp_path, monkeypatch):
    (spool / "a-race.jsonl").write_bytes(b"ignored\n")
    (spool / "b-valid.jsonl").write_bytes(_event_line(_valid_event(run_id)))
    hits = _fail_stat_at_line(monkeypatch, 342, target_name="a-race.jsonl")

    events, malformed = spool_module._read_events(spool, run_id)

    assert hits["count"] == 1
    assert len(events) == 1
    assert malformed == 1
```

## Verification

After implementation, run the focused spool tests and Ruff, then inspect a fresh coverage JSON for lines 350–392 and 412–413. The 2026-12-27 environment reset removed `pytest`, so no post-reset test pass is claimed here. Do not add production `# pragma: no cover` exclusions.
