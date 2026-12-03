"""The 0.5.N release version rule, shared by the package and the release script.

Standard library only. scripts/release_version.py loads this file by path (so a
bare checkout without the package's dependencies can still stamp a release) and
taosmd/__init__.py imports it to report the right version from a git checkout.

The version is 0.5.N where N is the number of first-parent commits after the
anchor tag v0.5.0.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEFAULT_ANCHOR = "v0.5.0"
DEFAULT_REV = "HEAD"


class ReleaseVersionError(Exception):
    """Raised when the version cannot be computed or stamped."""


# Variables that point git at a repository other than the one in *repo_dir*
# (set, for example, while running inside a git hook).
_REPO_LOCATION_VARS = (
    "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE",
)


def _run(repo_dir, *args, timeout=None):
    """Run a git command in *repo_dir* and return the CompletedProcess."""
    env = {k: v for k, v in os.environ.items() if k not in _REPO_LOCATION_VARS}
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def _resolve_repo_root(repo_dir, timeout=None):
    """Resolve *repo_dir* to its git toplevel, if it is inside a work tree."""
    repo_dir = Path(repo_dir)
    result = _run(repo_dir, "rev-parse", "--show-toplevel", timeout=timeout)
    if result.returncode != 0 or not result.stdout.strip():
        raise ReleaseVersionError(f"not a git repository: {repo_dir}")
    return Path(result.stdout.strip())


def compute_version(repo_dir, anchor=DEFAULT_ANCHOR, rev=DEFAULT_REV, timeout=None):
    """Return the 0.5.N version for *rev* relative to *anchor* in *repo_dir*."""
    repo_dir = _resolve_repo_root(repo_dir, timeout=timeout)

    # Anchor tag must exist.
    if _run(repo_dir, "rev-parse", "--verify", "--quiet", anchor, timeout=timeout).returncode != 0:
        raise ReleaseVersionError(
            f"anchor tag {anchor!r} not found in {repo_dir}"
        )

    # rev must be a descendant of the anchor.
    if _run(repo_dir, "merge-base", "--is-ancestor", anchor, rev, timeout=timeout).returncode != 0:
        raise ReleaseVersionError(
            f"rev {rev!r} is not a descendant of anchor {anchor!r}"
        )

    count = int(
        _run(
            repo_dir,
            "rev-list",
            "--count",
            "--first-parent",
            f"{anchor}..{rev}",
            timeout=timeout,
        ).stdout.strip()
    )
    if count == 0:
        raise ReleaseVersionError(
            f"rev {rev!r} is the anchor itself ({anchor}); that commit is "
            "0.5.0 itself and is released by hand"
        )
    return f"0.5.{count}"


def version_for_checkout(repo_dir, timeout=2.0):
    """The release version of a git checkout rooted exactly at *repo_dir*.

    Returns None whenever it cannot say: no git, not a checkout root, a
    shallow clone, no anchor tag, git failing, or git taking longer than
    *timeout* seconds in total. Never raises.
    """
    import time

    try:
        repo_dir = Path(repo_dir).resolve()
        if not (repo_dir / ".git").exists():
            return None
        deadline = time.monotonic() + timeout

        def left():
            return max(deadline - time.monotonic(), 0.05)

        top = _resolve_repo_root(repo_dir, timeout=left())
        # An unpacked archive sitting inside some other repository must not
        # report that repository's history.
        if top.resolve() != repo_dir:
            return None
        shallow = _run(repo_dir, "rev-parse", "--is-shallow-repository", timeout=left())
        if shallow.returncode != 0 or shallow.stdout.strip() != "false":
            return None
        return compute_version(repo_dir, timeout=left())
    except Exception:
        return None
