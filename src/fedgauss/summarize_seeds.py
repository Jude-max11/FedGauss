from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METRICS = [
    "test_acc",
    "test_macro_f1",
    "test_detection_rate",
    "test_false_alarm_rate",
    "mia_advantage",
    "mia_balanced_acc",
    "mia_auc",
    "mia_threshold",
    "bytes_per_round",
    "params_per_round",
    "federated_seconds",
    "mean_round_seconds",
    "peak_gpu_memory_mb",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate repeated experiment runs into mean +/- std tables.")
    parser.add_argument("--summary", default="results/summary.csv")
    parser.add_argument("--out", default="results/seed_summary.csv")
    args = parser.parse_args()

    summary = pd.read_csv(args.summary)
    if "seed" not in summary.columns:
        raise ValueError("The summary has no seed column. Re-run experiments with the updated runner.")

    keys = [
        c
        for c in [
            "dataset",
            "method",
            "epsilon_total",
            "malicious_ratio",
            "attack_type",
            "lora_rank",
            "dirichlet_alpha",
            "enable_attack",
        ]
        if c in summary.columns
    ]
    metrics = [c for c in METRICS if c in summary.columns]
    grouped = summary.groupby(keys, dropna=False)[metrics]
    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std(ddof=1).fillna(0.0).add_suffix("_std")
    count = grouped.size().rename("num_seeds")
    out = pd.concat([count, mean, std], axis=1).reset_index()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"Wrote seed summary: {args.out}")


if __name__ == "__main__":
    main()
