from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_push.py"


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _commit(cwd: Path, filename: str, content: str, message: str) -> str:
    (cwd / filename).write_text(content, encoding="utf-8")
    _git(cwd, "add", filename)
    _git(cwd, "commit", "-m", message)
    return _git(cwd, "rev-parse", "HEAD")


def _repository(tmp_path: Path) -> tuple[Path, Path, str, str]:
    remote = tmp_path / "origin.git"
    work = tmp_path / "work"
    _git(tmp_path, "init", "--bare", "--initial-branch=main", str(remote))
    work.mkdir()
    _git(work, "init", "--initial-branch=main")
    _git(work, "config", "user.name", "Push Verification Test")
    _git(work, "config", "user.email", "push-verification@example.invalid")
    main_sha = _commit(work, "main.txt", "base\n", "base")
    _git(work, "remote", "add", "origin", str(remote))
    _git(work, "push", "-u", "origin", "main")
    _git(work, "checkout", "-b", "build/topic-check")
    topic_sha = _commit(work, "topic.txt", "topic\n", "topic")
    _git(work, "push", "-u", "origin", "build/topic-check")
    return work, remote, main_sha, topic_sha


def _run_verifier(
    work: Path, *args: str, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=work,
        check=False,
        capture_output=True,
        text=True,
        env=merged_env,
    )


def test_topic_head_matches_remote_and_main_is_reported_independently(tmp_path: Path):
    work, _, main_sha, topic_sha = _repository(tmp_path)
    result = _run_verifier(
        work,
        "--branch",
        "build/topic-check",
        "--expected-head",
        topic_sha,
    )

    assert result.returncode == 0, result.stderr
    assert f"local HEAD: {topic_sha}" in result.stdout
    assert f"origin/main SHA (recorded separately): {main_sha}" in result.stdout
    assert "divergence (main-only, branch-only): 0, 1" in result.stdout
    assert "PASS: local HEAD matches" in result.stdout
    assert "WARNING:" not in result.stdout


def test_main_advance_warns_without_failing_topic_ref_verification(tmp_path: Path):
    work, remote, _, topic_sha = _repository(tmp_path)
    main_work = tmp_path / "main-advance"
    _git(tmp_path, "clone", str(remote), str(main_work))
    _git(main_work, "config", "user.name", "Push Verification Test")
    _git(main_work, "config", "user.email", "push-verification@example.invalid")
    _commit(main_work, "main.txt", "advanced\n", "advance main")
    _git(main_work, "push", "origin", "main")

    result = _run_verifier(work, "--branch", "build/topic-check", "--expected-head", topic_sha)

    assert result.returncode == 0, result.stderr
    assert "divergence (main-only, branch-only): 1, 1" in result.stdout
    assert "WARNING: origin/main has 1 commit(s) beyond the branch's merge base" in result.stdout
    assert "before the next build target" in result.stdout


def test_remote_topic_advance_fails_local_head_equality(tmp_path: Path):
    work, remote, _, _ = _repository(tmp_path)
    other_work = tmp_path / "topic-advance"
    _git(
        tmp_path,
        "clone",
        "--branch",
        "build/topic-check",
        str(remote),
        str(other_work),
    )
    _git(other_work, "config", "user.name", "Push Verification Test")
    _git(other_work, "config", "user.email", "push-verification@example.invalid")
    _commit(other_work, "topic-advanced.txt", "newer\n", "advance topic")
    _git(other_work, "push", "origin", "build/topic-check")

    result = _run_verifier(work, "--branch", "build/topic-check")

    assert result.returncode == 1
    assert "do not match" in result.stderr


def test_dirty_worktree_is_rejected(tmp_path: Path):
    work, _, _, _ = _repository(tmp_path)
    (work / "untracked.txt").write_text("dirty\n", encoding="utf-8")

    result = _run_verifier(work)

    assert result.returncode == 1
    assert "worktree is not clean" in result.stderr


def test_ci_expected_head_must_match_local_head(tmp_path: Path):
    work, _, _, _ = _repository(tmp_path)

    result = _run_verifier(work, "--expected-head", "0" * 40)

    assert result.returncode == 1
    assert "expected push-event commit" in result.stderr


def test_main_branch_head_is_compared_to_main_not_a_topic_ref(tmp_path: Path):
    work, _, main_sha, _ = _repository(tmp_path)
    _git(work, "checkout", "main")

    result = _run_verifier(work, "--branch", "main", "--expected-head", main_sha)

    assert result.returncode == 0, result.stderr
    assert f"local HEAD: {main_sha}" in result.stdout
    assert "divergence (main-only, branch-only): 0, 0" in result.stdout
    assert "PASS: local HEAD matches the remote 'main' branch" in result.stdout
