from __future__ import annotations

import argparse

from msmarco_caldera_retrieval.config import ensure_runtime_dirs, load_config, snapshot_config
from msmarco_caldera_retrieval.data.pipeline import load_prepared_data
from msmarco_caldera_retrieval.evaluation import evaluate_all
from msmarco_caldera_retrieval.reporting import write_report
from msmarco_caldera_retrieval.utils.reproducibility import set_global_reproducibility


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval experiments")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_runtime_dirs(cfg)
    set_global_reproducibility(int(cfg["project"]["seed"]), bool(cfg["project"]["deterministic"]))

    bundle = load_prepared_data(cfg)
    evaluate_all(cfg, bundle)

    artifacts_dir = cfg["project"]["artifacts_dir"]
    snapshot_config(cfg, f"{artifacts_dir}/config.snapshot.json")
    write_report(f"{artifacts_dir}/results.json", f"{artifacts_dir}/report.md")


if __name__ == "__main__":
    main()
