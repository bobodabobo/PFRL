from __future__ import annotations

import argparse

from .analysis import analyze_run
from .runner import DEFAULT_JOB_THREADS, DEFAULT_WORKERS, run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run and analyze the main experiment.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Run CBS and RL experiment jobs.")
    run.add_argument("--config", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    run.add_argument("--job-threads", type=int, default=DEFAULT_JOB_THREADS)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--overwrite", action="store_true")
    analyze = subparsers.add_parser("analyze", help="Generate experiment tables and figures.")
    analyze.add_argument("--run-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        output = run_experiment(
            args.config,
            args.output,
            workers=args.workers,
            job_threads=args.job_threads,
            resume=args.resume,
            overwrite=args.overwrite,
        )
        print(output)
    else:
        print(analyze_run(args.run_dir))
