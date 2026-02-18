from __future__ import annotations

import argparse

from msmarco_caldera_retrieval.config import ensure_runtime_dirs, load_config, snapshot_config
from msmarco_caldera_retrieval.data.pipeline import prepare_data
from msmarco_caldera_retrieval.utils.io_utils import write_json
from msmarco_caldera_retrieval.utils.reproducibility import set_global_reproducibility


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare/download dataset artifacts")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_runtime_dirs(cfg)
    set_global_reproducibility(int(cfg["project"]["seed"]), bool(cfg["project"]["deterministic"]))

    summary = prepare_data(cfg)

    artifacts_dir = cfg["project"]["artifacts_dir"]
    snapshot_config(cfg, f"{artifacts_dir}/config.snapshot.json")
    write_json(summary, f"{artifacts_dir}/data_summary.json")


if __name__ == "__main__":
    main()
