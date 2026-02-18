from __future__ import annotations

from pathlib import Path
from typing import Dict

from msmarco_caldera_retrieval.utils.io_utils import read_json


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def build_report_markdown(results: Dict) -> str:
    lines = []
    lines.append("# CALDERA Retrieval Report")
    lines.append("")
    lines.append(f"Config: `{results.get('config_path', 'unknown')}`")
    lines.append(f"Generated: `{results.get('generated_at_utc', 'unknown')}`")
    lines.append("")

    lines.append("## Dev Metrics (MS MARCO)")
    lines.append("")
    lines.append("| Experiment | MRR@10 | nDCG@10 | Recall@100 | ECE | Brier | p95 Latency (ms) | QPS | GPU Mem (MB) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    for exp, payload in results["experiments"].items():
        dev = payload["dev"]
        cal = payload["calibration"]
        eff = payload["efficiency"]
        lines.append(
            "| {exp} | {mrr} | {ndcg} | {recall} | {ece} | {brier} | {lat} | {qps} | {mem} |".format(
                exp=exp,
                mrr=_fmt(dev["MRR@10"]),
                ndcg=_fmt(dev["nDCG@10"]),
                recall=_fmt(dev["Recall@100"]),
                ece=_fmt(cal["ECE"]),
                brier=_fmt(cal["Brier"]),
                lat=_fmt(eff["p95_latency_ms"]),
                qps=_fmt(eff["qps"]),
                mem=_fmt(eff["gpu_memory_mb"]),
            )
        )

    lines.append("")
    lines.append("## OOD Metrics (Held-Out Dev Split)")
    lines.append("")
    lines.append("| Experiment | nDCG@10 | Recall@100 |")
    lines.append("|---|---:|---:|")

    for exp, payload in results["experiments"].items():
        ood = payload["ood"]
        lines.append(
            f"| {exp} | {_fmt(ood['nDCG@10'])} | {_fmt(ood['Recall@100'])} |"
        )

    lines.append("")
    lines.append("## Statistical Tests")
    lines.append("")
    if not results.get("statistical_tests"):
        lines.append("No statistical tests were produced.")
    else:
        lines.append("| Comparison | Observed Delta | p-value | 95% CI |")
        lines.append("|---|---:|---:|---:|")
        for name, stats in results["statistical_tests"].items():
            ci = stats["ci95"]
            lines.append(
                f"| {name} | {_fmt(stats['observed_delta'])} | {_fmt(stats['p_value'])} | [{_fmt(ci[0])}, {_fmt(ci[1])}] |"
            )

    return "\n".join(lines) + "\n"


def write_report(results_path: str | Path, report_path: str | Path) -> None:
    results = read_json(results_path)
    markdown = build_report_markdown(results)

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
