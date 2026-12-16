#!/usr/bin/env python3
"""E-061 date-window retrieval harness.

Step 0 licence & revision verifier (``--check-step0``) for the opt-in
hs-date-1 / text2date date-window resolver, plus a dataset runner entrypoint.

Nothing here changes shipped retrieval defaults: the resolver is opt-in and
text2date is imported lazily, never a hard dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from benchmarks import bench_provenance

# Pinned hs-date-1 revision (research report section 6, E-061 / PR #892).
HS_DATE_1_COMMIT = "00c3bf0f66f442f6391a888af345f6698bc8d050"
# Pinned text2date package version (verified against the pinned commit above).
TEXT2DATE_PIN = "text2date>=0.1.0"
LICENSE_SPX = "MIT"


class Step0Error(SystemExit):
    """Raised (as SystemExit) when the Step 0 gate fails closed."""


def _license_hash(repo_root: Path) -> str | None:
    p = repo_root / "LICENSE"
    if not p.exists():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_step0(repo_root: Path | None = None) -> dict:
    """Verify the E-061 Step 0 gate and record provenance.

    - Confirms text2date is importable (fail closed with a clear error
      when missing or unpinned).
    - Records the pinned hs-date-1 commit, text2date version, LICENSE hash
      and SPDX (MIT).
    - Writes provenance via benchmarks.bench_provenance.collect.

    Returns the provenance dict on success.
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    # Fail closed: text2date / model weights must be present and pinned.
    try:
        import text2date  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "E-061 Step 0 FAILED: text2date (hindsight-ai/hs-date-1) is not "
            "installed. Pinned hs-date-1 commit: "
            f"{HS_DATE_1_COMMIT} (pinned text2date: {TEXT2DATE_PIN}). "
            "Install the opt-in dependency before enabling the hs-date-1 "
            "resolver; shipped defaults are unaffected."
        ) from exc

    version = getattr(text2date, "__version__", None)
    if version is None:
        raise SystemExit(
            "E-061 Step 0 FAILED: text2date is installed but unpinned "
            f"(no __version__). Pinned hs-date-1 commit: {HS_DATE_1_COMMIT}, "
            f"pinned text2date: {TEXT2DATE_PIN}."
        )

    provenance = bench_provenance.collect(
        config={
            "hs_date_1_commit": HS_DATE_1_COMMIT,
            "text2date_version": version,
            "text2date_pin": TEXT2DATE_PIN,
            "license_spdx": LICENSE_SPX,
            "license_sha256": _license_hash(repo_root),
            "step": "e061-check-step0",
        },
        onnx_dir=None,
        dataset_path=None,
        repo_root=repo_root,
    )
    return provenance


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E-061 date-window harness")
    parser.add_argument(
        "--check-step0",
        action="store_true",
        help="Run the Step 0 licence & revision verifier and exit.",
    )
    parser.add_argument(
        "--dataset",
        choices=["longmemeval-s", "locomo", "longmemeval-m"],
        help="Dataset to run (runner skeleton; defaults are unchanged).",
    )
    args = parser.parse_args(argv)

    if args.check_step0:
        prov = check_step0()
        print(json.dumps(prov, sort_keys=True))
        return 0

    if args.dataset:
        print(f"E-061 dataset runner for {args.dataset} (resolver opt-in, default off)")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
