"""Shared command entry point for data preparation and task baselines."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
RUNNERS = {
    "validate": "src.data.validate",
    "analyze": "src.data.eda",
    "prepare": "src.data.prepare",
}
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="City Hotel H2: data preparation, baselines and clustering."
    )
    parser.add_argument(
        "--config", default="config.yaml", help="Configuration path relative to the project."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate", help="Check H2 source data and save validation evidence.")
    commands.add_parser("analyze", help="Produce EDA tables, plots and unusual-record review.")
    commands.add_parser("prepare", help="Create the grouped, stratified split manifest.")
    baseline = commands.add_parser("baseline", help="Run one task baseline.")
    baseline.add_argument(
        "--task", required=True, choices=("regression", "classification", "clustering")
    )
    cluster = commands.add_parser("cluster", help="Run, view or use the M2 clustering analysis.")
    cluster_actions = cluster.add_subparsers(dest="cluster_action", required=True)
    run = cluster_actions.add_parser("run", help="Search all three clustering algorithms; uses training only.")
    run.add_argument("--output", default="outputs/clustering_m2/final_20261209")
    run.add_argument("--artifacts", default="artifacts/clustering_m2/final_20261209")
    view = cluster_actions.add_parser("view", help="Display saved comparisons without retraining.")
    view.add_argument("--output", default="outputs/clustering_m2/final_20261209")
    predict = cluster_actions.add_parser("predict", help="Assign bookings using a saved pipeline; no retraining.")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--artifacts", default="artifacts/clustering_m2/final_20261209")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    from src.settings import load_config

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    try:
        config = load_config(config_path)
        if args.command == "cluster":
            module = import_module("src.clustering.complete")
            if args.cluster_action == "run":
                module.run(config, PROJECT_ROOT, PROJECT_ROOT / args.output, PROJECT_ROOT / args.artifacts)
            elif args.cluster_action == "view":
                module.view(PROJECT_ROOT / args.output)
            else:
                module.predict(PROJECT_ROOT / args.input, PROJECT_ROOT / args.output, PROJECT_ROOT / args.artifacts)
            return 0
        module_name = (
            f"src.{args.task}.baseline" if args.command == "baseline" else RUNNERS[args.command]
        )
        import_module(module_name).run(config, PROJECT_ROOT)
    except (NotImplementedError, OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
