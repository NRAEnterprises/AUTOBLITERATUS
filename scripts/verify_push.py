#!/usr/bin/env python3
"""Verify a pushed branch tip without equating it to origin/main."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys


class VerificationError(Exception):
    """Raised when repository refs cannot be verified safely."""


def _git(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode:
        command = " ".join(args[:2])
        raise VerificationError(f"git {command} failed.")
    return result.stdout.strip()


def _sha(ref: str) -> str:
    value = _git("rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value):
        raise VerificationError(f"Unable to resolve commit ref {ref}.")
    return value


def _remote_tip(remote: str, full_ref: str) -> str:
    result = subprocess.run(
        ["git", "ls-remote", "--heads", remote, full_ref],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise VerificationError("Unable to read the remote branch ref.")
    matches = []
    for line in result.stdout.splitlines():
        fields = line.split("\t", maxsplit=1)
        if len(fields) == 2 and fields[1] == full_ref:
            matches.append(fields[0])
    if len(matches) != 1:
        raise VerificationError(f"Remote branch {full_ref} is missing or ambiguous.")
    return matches[0]


def verify(branch: str | None, remote: str, main_branch: str, expected_head: str | None) -> int:
    current_branch = _git("branch", "--show-current")
    if not branch:
        branch = current_branch
    if not branch:
        raise VerificationError("Detached HEAD: supply --branch and check out that branch.")
    if current_branch and current_branch != branch:
        raise VerificationError(
            f"Current branch {current_branch!r} does not match requested branch {branch!r}."
        )
    if not current_branch and expected_head is None:
        raise VerificationError(
            "Detached HEAD requires both --branch and --expected-head."
        )
    if _git("check-ref-format", "--branch", branch, check=False) == "":
        raise VerificationError("The requested branch name is invalid.")
    if _git("check-ref-format", "--branch", main_branch, check=False) == "":
        raise VerificationError("The configured main-branch name is invalid.")
    if expected_head and not re.fullmatch(
        r"(?:[0-9a-f]{40}|[0-9a-f]{64})", expected_head
    ):
        raise VerificationError("--expected-head must be a full Git object ID.")
    if not _git("remote", "get-url", remote, check=False):
        raise VerificationError(f"Git remote {remote!r} is not configured.")
    if _git("status", "--porcelain", "--untracked-files=normal"):
        raise VerificationError("The worktree is not clean.")

    local_head = _sha("HEAD")
    if expected_head and local_head != expected_head:
        raise VerificationError("Local HEAD does not match the expected push-event commit.")

    main_ref = f"refs/remotes/{remote}/{main_branch}"
    branch_ref = f"refs/remotes/{remote}/{branch}"
    refspecs = [f"+refs/heads/{main_branch}:{main_ref}"]
    if branch != main_branch:
        refspecs.append(f"+refs/heads/{branch}:{branch_ref}")
    fetch = subprocess.run(
        ["git", "fetch", "--quiet", "--no-tags", remote, *refspecs],
        check=False,
        capture_output=True,
        text=True,
    )
    if fetch.returncode:
        raise VerificationError(
            "Could not fetch the requested branch and main refs from the configured remote."
        )

    tracking_tip = _sha(branch_ref)
    remote_ref = f"refs/heads/{branch}"
    remote_tip = _remote_tip(remote, remote_ref)
    main_tip = _sha(main_ref)
    try:
        merge_base = _git("merge-base", main_ref, "HEAD")
    except VerificationError as exc:
        raise VerificationError("The branch and main have no common ancestor.") from exc
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", merge_base):
        raise VerificationError("Unable to determine the branch/main merge base.")
    divergence = _git("rev-list", "--left-right", "--count", f"{main_ref}...HEAD")
    try:
        main_only, branch_only = (int(value) for value in divergence.split())
    except (ValueError, TypeError) as exc:
        raise VerificationError("Unable to calculate branch/main divergence.") from exc

    print(f"branch: {branch}")
    print(f"local HEAD: {local_head}")
    print(f"{remote}/{branch} tracking tip: {tracking_tip}")
    print(f"remote {remote} branch tip: {remote_tip}")
    print(f"{remote}/{main_branch} SHA (recorded separately): {main_tip}")
    print(f"branch/main merge base: {merge_base}")
    print(f"divergence (main-only, branch-only): {main_only}, {branch_only}")

    if local_head != tracking_tip or local_head != remote_tip:
        raise VerificationError(
            "Local HEAD, remote-tracking branch tip, and remote branch tip do not match."
        )

    print(
        f"PASS: local HEAD matches the remote {branch!r} branch; "
        f"{remote}/{main_branch} was checked independently."
    )
    if main_only:
        warning = (
            f"{remote}/{main_branch} has {main_only} commit(s) beyond the branch's "
            "merge base; record and reconcile this before the next build target."
        )
        print(f"WARNING: {warning}")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(f"::warning::{warning}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", help="branch to verify (defaults to checked-out branch)")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin)")
    parser.add_argument("--main-branch", default="main", help="main branch name (default: main)")
    parser.add_argument("--expected-head", help="expected event/commit SHA, if supplied by CI")
    args = parser.parse_args()
    try:
        return verify(args.branch, args.remote, args.main_branch, args.expected_head)
    except VerificationError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
