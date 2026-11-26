from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def _load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def summarize_results(results_dir: Path, output_csv: Path, rounds_csv: Path | None = None) -> None:
    rows: List[Dict] = []
    round_rows: List[Dict] = []
    client_rows: List[Dict] = []
    ledger_rows: List[Dict] = []
    class_rows: List[Dict] = []
    confusion_rows: List[Dict] = []
    mia_rows: List[Dict] = []

    for metrics_path in sorted(results_dir.glob("*/metrics.json")):
        run_dir = metrics_path.parent
        metrics = _load_json(metrics_path)
        metrics["run_name"] = run_dir.name
        rows.append(metrics)

        round_path = run_dir / "round_metrics.csv"
        if round_path.exists():
            df = pd.read_csv(round_path)
            df.insert(0, "run_name", run_dir.name)
            df.insert(1, "method", metrics.get("method", "unknown"))
            df.insert(2, "dataset", metrics.get("dataset", metrics.get("dataset_train_csv", "unknown")))
            round_rows.extend(df.to_dict(orient="records"))

        common = {
            "run_name": run_dir.name,
            "method": metrics.get("method", "unknown"),
            "dataset": metrics.get("dataset", metrics.get("dataset_train_csv", "unknown")),
            "seed": metrics.get("seed"),
        }
        for filename, target in (
            ("client_updates.csv", client_rows),
            ("privacy_ledger.csv", ledger_rows),
            ("classification_report.csv", class_rows),
            ("mia_samples.csv", mia_rows),
        ):
            artifact_path = run_dir / filename
            if not artifact_path.exists():
                continue
            try:
                artifact_df = pd.read_csv(artifact_path)
            except pd.errors.EmptyDataError:
                # Runs that release only private sums record no client rows.
                continue
            for key, value in reversed(list(common.items())):
                artifact_df.insert(0, key, value)
            target.extend(artifact_df.to_dict(orient="records"))

        confusion_path = run_dir / "confusion_matrix.csv"
        if confusion_path.exists():
            confusion_df = pd.read_csv(confusion_path, index_col=0)
            confusion_long = (
                confusion_df.rename_axis("true_class")
                .reset_index()
                .melt(
                    id_vars="true_class",
                    var_name="predicted_class",
                    value_name="count",
                )
            )
            for key, value in reversed(list(common.items())):
                confusion_long.insert(0, key, value)
            confusion_rows.extend(confusion_long.to_dict(orient="records"))

    if not rows:
        raise FileNotFoundError(f"No metrics.json files found under {results_dir}")

    out_df = pd.DataFrame(rows)
    preferred = [
        "run_name",
        "method",
        "dataset",
        "data_kind",
        "test_acc",
        "test_macro_f1",
        "test_detection_rate",
        "test_false_alarm_rate",
        "val_acc",
        "val_macro_f1",
        "mia_advantage",
        "mia_balanced_acc",
        "mia_auc",
        "mia_threshold",
        "mia_confidence_advantage",
        "mia_confidence_balanced_acc",
        "mia_confidence_auc",
        "mia_confidence_threshold",
        "seed",
        "bytes_per_round",
        "params_per_round",
        "bytes_total",
        "federated_seconds",
        "mean_round_seconds",
        "peak_gpu_memory_mb",
        "executed_rounds",
        "privacy_epsilon_budget",
        "privacy_delta_budget",
        "max_client_cumulative_epsilon",
        "max_client_cumulative_delta",
        "clients_with_budget_exhausted",
        "input_dim",
        "num_classes",
        "device",
    ]
    cols = [c for c in preferred if c in out_df.columns] + [c for c in out_df.columns if c not in preferred]
    out_df = out_df[cols]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    if rounds_csv is not None and round_rows:
        round_df = pd.DataFrame(round_rows)
        rounds_csv.parent.mkdir(parents=True, exist_ok=True)
        round_df.to_csv(rounds_csv, index=False)

    aggregate_outputs = [
        ("client_updates.csv", client_rows),
        ("privacy_ledgers.csv", ledger_rows),
        ("class_metrics.csv", class_rows),
        ("confusion_matrices.csv", confusion_rows),
        ("mia_samples.csv", mia_rows),
    ]
    for filename, records in aggregate_outputs:
        if records:
            pd.DataFrame(records).to_csv(output_csv.parent / filename, index=False)

    print(f"Wrote summary: {output_csv}")
    if rounds_csv is not None and round_rows:
        print(f"Wrote round curves: {rounds_csv}")
    for filename, records in aggregate_outputs:
        if records:
            print(f"Wrote artifact summary: {output_csv.parent / filename}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default="results/summary.csv")
    parser.add_argument("--rounds-output", default="results/rounds.csv")
    args = parser.parse_args()

    summarize_results(
        results_dir=Path(args.results_dir),
        output_csv=Path(args.output),
        rounds_csv=Path(args.rounds_output) if args.rounds_output else None,
    )


if __name__ == "__main__":
    main()
