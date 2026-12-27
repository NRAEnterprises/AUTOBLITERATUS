# Windows `msvcrt` writer-locking implementation plan

**Release line:** `v3.0.5` / `3.0.5`
**Source:** `src/autobliteratus/observability/telemetry_store.py`, `database_writer_lock()`
**Scope:** deterministic coverage of the Windows platform-conditional branch; no production behavior change is proposed by this plan.

## Current branch

The Windows path is selected by `os.name == "nt"`. It imports `msvcrt`, seeks to the beginning of the lock file, and attempts non-blocking one-byte locking with `msvcrt.locking(..., LK_NBLCK, 1)`. A contention-like `OSError` retries until the monotonic deadline or raises the existing timeout error. Cleanup seeks back to offset zero and calls `LK_UNLCK`. Same-thread reentrancy is handled before platform-specific acquisition and must remain covered independently.

Do not monkeypatch `os.name` globally. That changes unrelated standard-library behavior and can make a nominal Windows test exercise a mixed Linux/Windows runtime. Prefer a Windows CI job for the actual branch and use a narrow fake `msvcrt` wrapper for call-order and retry assertions.

## Implementation sequence

1. Add a Windows-only test module or a clearly marked section in the existing telemetry-store tests. Gate the tests with:

   ```python
   pytestmark = pytest.mark.skipif(
       os.name != "nt", reason="Windows msvcrt branch"
   )
   ```

   Linux skips are honest evidence, not coverage claims.

2. Extract the platform boundary only if needed for testability. The preferred minimal seam is an injectable module-level `msvcrt` reference or a helper that receives the lock operations. Do not refactor lock semantics, timeout values, or reentrancy behavior merely to increase coverage.

3. Provide a fake wrapper exposing symbolic `LK_NBLCK` and `LK_UNLCK` constants plus `locking(fd, mode, size)`. Record file descriptor, mode, and size on every call. The fake should be deterministic and should raise a plain `OSError` for configured transient contention.

4. Add a successful acquire/release test. Assert that acquisition seeks to offset zero, calls `LK_NBLCK` with one byte, yields to the context body, and cleanup seeks to offset zero and calls `LK_UNLCK` with one byte. Assert that the lock-file descriptor is closed after exit.

5. Add a transient-contention retry test. Configure the fake to raise `OSError` for a fixed number of non-blocking attempts and then succeed. Patch the sleep function and monotonic clock through the narrow module seam; advance a deterministic clock rather than waiting in real time. Assert the attempt count, retry ordering, and eventual body execution.

6. Add a timeout test. Configure every non-blocking acquisition to raise `OSError`, advance the fake monotonic clock beyond the deadline, and assert the existing timeout exception/message. Assert no body execution and that the opened descriptor is closed.

7. Add body-exception cleanup coverage. Acquire successfully, raise a sentinel exception inside the context, and assert that unlock and close still occur before the exception propagates. This specifically protects the Windows cleanup branch.

8. Add same-thread reentrant coverage under the Windows marker. Nest the context twice, assert that the inner entry does not issue another `LK_NBLCK`, and assert that the final outer exit performs the single unlock. Keep this separate from cross-thread contention semantics.

9. Run the Windows tests on `windows-latest` in CI. The job should install the normal development and observability extras, run the focused Windows tests, then run the ordinary suite appropriate for that runner. Keep the Linux suite as the default and retain skip reasons there.

## Assertions and boundaries

- Assert call order and symbolic lock modes, not implementation-private sleep durations.
- Do not use real file-permission failures, thread races, wall-clock sleeps, or a globally patched `os.name`.
- Do not add `# pragma: no cover` to production locking code.
- Do not claim Windows branch coverage from Linux skips or from a fake that never enters the real conditional.
- Preserve the existing reentrant registry, timeout contract, and cleanup behavior.
- Treat any Windows-only result as platform-specific evidence; it does not establish universal backend or production-readiness claims.

## Validation and acceptance

Run, on Windows:

```text
python -m pytest -q tests/test_telemetry_store.py <focused-windows-test-module>
python scripts/bump_version.py --check
python -m ruff check src tests
```

Acceptance requires: successful acquire/release, retry, timeout, body-exception cleanup, and reentrant tests all pass on `windows-latest`; the Linux run remains green with an explicit Windows skip; no unrelated production behavior changes; `git diff --check` passes; and the exact results are recorded in the dated build-progress file. This plan alone does not authorize a version increment or claim completion of the Phase B 265-statement gate.
