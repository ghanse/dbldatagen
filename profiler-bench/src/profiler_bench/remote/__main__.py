"""`python -m profiler_bench.remote` — explicit remote volume cleanup."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from profiler_bench.remote.run import cleanup_remote_artifacts
from profiler_bench.runner.policy import DEFAULT_POLICY, load_policy


def main(argv: list[str] | None = None) -> int:
    """Dispatches the explicit cleanup command (never runs automatically)."""
    parser = argparse.ArgumentParser(prog="python -m profiler_bench.remote")
    sub = parser.add_subparsers(dest="command", required=True)
    cleanup = sub.add_parser("cleanup", help="Delete remote wheels/results older than N days.")
    cleanup.add_argument("--older-than-days", type=int, required=True, help="Age threshold in days (required).")
    cleanup.add_argument("--policy", type=Path, default=DEFAULT_POLICY, help="Policy JSON with remote settings.")
    cleanup.add_argument("--yes", action="store_true", help="Required confirmation flag.")
    args = parser.parse_args(argv)
    if args.command == "cleanup":
        if not args.yes:
            raise SystemExit("refusing to cleanup without --yes")
        result = cleanup_remote_artifacts(older_than_days=args.older_than_days, policy=load_policy(args.policy))
        print(json.dumps(result, sort_keys=True))
        return 0
    raise SystemExit(f"unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
