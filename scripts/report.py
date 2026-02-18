from __future__ import annotations

import argparse

from msmarco_caldera_retrieval.config import ensure_runtime_dirs, load_config
from msmarco_caldera_retrieval.reporting import write_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown report from results.json")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_runtime_dirs(cfg)

    artifacts_dir = cfg["project"]["artifacts_dir"]
    write_report(f"{artifacts_dir}/results.json", f"{artifacts_dir}/report.md")


if __name__ == "__main__":
    main()
