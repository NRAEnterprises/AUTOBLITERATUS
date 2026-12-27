from __future__ import annotations

import os
import sys

import pytest

from autobliteratus.observability import telemetry_store

pytestmark = pytest.mark.skipif(
    os.name != "nt", reason="Windows msvcrt branch"
)


class FakeMsvcrt:
    LK_NBLCK = "LK_NBLCK"
    LK_UNLCK = "LK_UNLCK"

    def __init__(self, failures: int = 0):
        self.failures = failures
        self.calls: list[tuple[int, str, int]] = []

    def locking(self, fd: int, mode: str, size: int) -> None:
        self.calls.append((fd, mode, size))
        if mode == self.LK_NBLCK and self.failures:
            self.failures -= 1
            raise OSError("synthetic Windows lock contention")


def _install_fake_msvcrt(monkeypatch, fake: FakeMsvcrt) -> None:
    monkeypatch.setitem(sys.modules, "msvcrt", fake)


def test_windows_lock_acquires_and_releases_one_byte(tmp_path, monkeypatch):
    fake = FakeMsvcrt()
    _install_fake_msvcrt(monkeypatch, fake)
    body = []

    with telemetry_store.database_writer_lock(tmp_path / "telemetry.duckdb", timeout_seconds=1):
        body.append("entered")

    assert body == ["entered"]
    assert [call[1:] for call in fake.calls] == [
        (fake.LK_NBLCK, 1),
        (fake.LK_UNLCK, 1),
    ]
    assert fake.calls[0][0] == fake.calls[1][0]


def test_windows_lock_retries_transient_contention_deterministically(tmp_path, monkeypatch):
    fake = FakeMsvcrt(failures=2)
    _install_fake_msvcrt(monkeypatch, fake)
    clock = iter((0.0, 0.1, 0.2))
    sleeps: list[float] = []
    monkeypatch.setattr(telemetry_store.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(telemetry_store.time, "sleep", sleeps.append)

    with telemetry_store.database_writer_lock(tmp_path / "telemetry.duckdb", timeout_seconds=1):
        pass

    assert [call[1] for call in fake.calls] == [
        fake.LK_NBLCK,
        fake.LK_NBLCK,
        fake.LK_NBLCK,
        fake.LK_UNLCK,
    ]
    assert sleeps == [0.05, 0.05]


def test_windows_lock_times_out_and_closes_descriptor(tmp_path, monkeypatch):
    fake = FakeMsvcrt(failures=100)
    _install_fake_msvcrt(monkeypatch, fake)
    clock = iter((0.0, 2.0))
    sleeps: list[float] = []
    closed: list[int] = []
    original_close = telemetry_store.os.close
    monkeypatch.setattr(telemetry_store.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(telemetry_store.time, "sleep", sleeps.append)
    monkeypatch.setattr(
        telemetry_store.os,
        "close",
        lambda fd: (closed.append(fd), original_close(fd))[1],
    )

    with (
        pytest.raises(TimeoutError, match="telemetry database writer lock"),
        telemetry_store.database_writer_lock(tmp_path / "telemetry.duckdb", timeout_seconds=1),
    ):
        pytest.fail("timed-out lock entered its body")

    assert [call[1] for call in fake.calls] == [fake.LK_NBLCK]
    assert sleeps == []
    assert closed


def test_windows_lock_unlocks_when_body_raises(tmp_path, monkeypatch):
    fake = FakeMsvcrt()
    _install_fake_msvcrt(monkeypatch, fake)

    with (
        pytest.raises(RuntimeError, match="body failure"),
        telemetry_store.database_writer_lock(tmp_path / "telemetry.duckdb"),
    ):
        raise RuntimeError("body failure")

    assert [call[1] for call in fake.calls] == [fake.LK_NBLCK, fake.LK_UNLCK]


def test_windows_lock_is_reentrant_for_same_thread(tmp_path, monkeypatch):
    fake = FakeMsvcrt()
    _install_fake_msvcrt(monkeypatch, fake)

    with telemetry_store.database_writer_lock(tmp_path / "telemetry.duckdb"):
        with telemetry_store.database_writer_lock(tmp_path / "telemetry.duckdb"):
            assert [call[1] for call in fake.calls] == [fake.LK_NBLCK]
        assert [call[1] for call in fake.calls] == [fake.LK_NBLCK]

    assert [call[1] for call in fake.calls] == [fake.LK_NBLCK, fake.LK_UNLCK]
