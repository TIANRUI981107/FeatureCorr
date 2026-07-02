"""Command-line interface for immutable experiment runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .run import RunError, create_run, resume_run
from .stages import FULL_RUN_STAGES, STAGE_FUNCTIONS, run_stage
from .verification import VerificationError, verify_run

STAGES = tuple(STAGE_FUNCTIONS)


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _context(args: argparse.Namespace):
    root = repository_root()
    config = load_config(args.config)
    data_dir = root / config.values["data"]["directory"]
    runs_dir = root / "runs"
    if args.resume:
        if not args.run_id:
            raise RunError("--resume requires --run-id")
        return config, resume_run(config, root, data_dir, runs_dir, args.run_id)
    return config, create_run(config, root, data_dir, runs_dir, args.run_id)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="featurecorr")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="create an immutable run without executing stages")
    init.add_argument("--config", default="configs/main_experiment.yaml")
    init.add_argument("--run-id")
    init.add_argument("--resume", action="store_false", default=False)

    run = sub.add_parser("run", help="create and execute an immutable full run")
    run.add_argument("--config", default="configs/main_experiment.yaml")
    run.add_argument("--run-id")
    run.add_argument("--resume", action="store_true")

    stage = sub.add_parser("stage", help="execute one stage in an immutable run")
    stage.add_argument("--config", default="configs/main_experiment.yaml")
    stage.add_argument("stage", choices=STAGES)
    stage.add_argument("--run-id", required=True)
    stage.add_argument("--resume", action="store_true", default=True)

    verify = sub.add_parser("verify", help="verify one immutable run")
    verify.add_argument("--config", default="configs/main_experiment.yaml")
    verify.add_argument("--run-id", required=True)
    verify.add_argument("--resume", action="store_true", default=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config, context = _context(args)
        root = repository_root()
        if args.command == "init":
            pass
        elif args.command == "run":
            for stage in FULL_RUN_STAGES:
                run_stage(root, context, config, stage)
            verify_run(root, context, config)
        elif args.command == "stage":
            run_stage(root, context, config, args.stage)
        elif args.command == "verify":
            verify_run(root, context, config)
    except (RunError, VerificationError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"run_id": context.root.name, "manifest": str(context.manifest_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
