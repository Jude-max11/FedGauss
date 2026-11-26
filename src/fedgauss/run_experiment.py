from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix

from .data import load_data
from .federated import run_federated
from .model import build_model
from .utils import ensure_dir, get_device, load_yaml, save_json, save_yaml, set_seed


METHOD_ALIASES = {
    "fedlora": "fedlora",
    "dp_fedlora": "dp_fedlora",
    "dp_fedavg": "dp_fedavg",
    "nbafl": "nbafl",
    "median_fedlora": "median_fedlora",
    "trimmed_mean_fedlora": "trimmed_mean_fedlora",
    "krum_fedlora": "krum_fedlora",
    "fltrust_fedlora": "fltrust_fedlora",
    "fedgauss_subspace_dp": "fedgauss_subspace_dp",
    "fedgauss_subspace_dp_perclient": "fedgauss_subspace_dp_perclient",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", default=None, choices=sorted(METHOD_ALIASES.keys()))
    parser.add_argument("--name", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.seed is not None:
        cfg["run"]["seed"] = int(args.seed)
    method = args.method or cfg["federated"]["method"]
    method = METHOD_ALIASES[method]
    if args.name:
        cfg["run"]["name"] = args.name
    else:
        cfg["run"]["name"] = f"{cfg['run']['name']}_{method}"

    set_seed(int(cfg["run"]["seed"]))
    device = get_device(cfg["run"].get("device", "auto"))
    out_dir = ensure_dir(Path(cfg["run"].get("output_dir", "results")) / cfg["run"]["name"])

    data = load_data(cfg, int(cfg["run"]["seed"]), int(cfg["federated"].get("min_client_samples", 20)))
    model = build_model(
        data.input_dim,
        data.num_classes,
        cfg["model"],
        input_shape=data.input_shape,
    )
    trained_model, metrics, round_metrics, artifacts = run_federated(
        model,
        data,
        cfg,
        device,
        method,
    )

    metrics = {
        "method": method,
        "run_name": cfg["run"]["name"],
        "seed": int(cfg["run"]["seed"]),
        "dataset": cfg["data"].get(
            "dataset",
            cfg["data"].get("train_csv", "synthetic"),
        ),
        "dataset_train_csv": cfg["data"].get("train_csv", ""),
        "dataset_test_csv": cfg["data"].get("test_csv", ""),
        "data_kind": data.data_kind,
        "pretrain_fraction": cfg["data"].get("pretrain_fraction", 0.0),
        "pretrained_checkpoint": cfg["model"].get("pretrained_checkpoint", ""),
        "label_col": cfg["data"].get("label_col", ""),
        "num_clients": cfg["data"].get("num_clients", None),
        "dirichlet_alpha": cfg["data"].get("dirichlet_alpha", None),
        "rounds": cfg["federated"].get("rounds", None),
        "clients_per_round": cfg["federated"].get("clients_per_round", None),
        "lora_rank": cfg["model"].get("lora_rank", None),
        "epsilon_total": cfg["privacy"].get("epsilon_total", None),
        "epsilon_min": cfg["privacy"].get("epsilon_min", None),
        "epsilon_max": cfg["privacy"].get("epsilon_max", None),
        "fixed_epsilon": cfg["privacy"].get("fixed_epsilon", None),
        "enable_attack": cfg["robustness"].get("enable_attack", False),
        "malicious_ratio": cfg["robustness"].get("malicious_ratio", 0.0),
        "attack_scale": cfg["robustness"].get("attack_scale", 0.0),
        "attack_type": cfg["robustness"].get("attack_type", "subspace_shift"),
        "input_dim": data.input_dim,
        "num_classes": data.num_classes,
        "device": str(device),
        **metrics,
    }
    save_json(metrics, out_dir / "metrics.json")
    save_yaml(cfg, out_dir / "config_resolved.yaml")
    pd.DataFrame(round_metrics).to_csv(out_dir / "round_metrics.csv", index=False)
    pd.DataFrame(artifacts["client_metrics"]).to_csv(
        out_dir / "client_updates.csv",
        index=False,
    )
    pd.DataFrame(artifacts["privacy_ledger"]).to_csv(
        out_dir / "privacy_ledger.csv",
        index=False,
    )

    test_probs = np.asarray(artifacts["test_probs"])
    test_y = np.asarray(artifacts["test_y"])
    test_pred = test_probs.argmax(axis=1)
    prediction_data = {
        "sample_id": np.arange(len(test_y)),
        "true_label": test_y,
        "true_class": [data.class_names[int(label)] for label in test_y],
        "predicted_label": test_pred,
        "predicted_class": [data.class_names[int(label)] for label in test_pred],
        "confidence": test_probs.max(axis=1),
    }
    if bool(cfg["evaluation"].get("save_probability_columns", True)):
        for class_idx, class_name in enumerate(data.class_names):
            prediction_data[f"prob_class_{class_idx}_{class_name}"] = test_probs[:, class_idx]
    pd.DataFrame(prediction_data).to_csv(
        out_dir / "test_predictions.csv",
        index=False,
    )

    report = classification_report(
        test_y,
        test_pred,
        labels=list(range(data.num_classes)),
        target_names=data.class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).transpose().rename_axis("class").reset_index().to_csv(
        out_dir / "classification_report.csv",
        index=False,
    )
    matrix = confusion_matrix(
        test_y,
        test_pred,
        labels=list(range(data.num_classes)),
    )
    pd.DataFrame(
        matrix,
        index=[f"true_{name}" for name in data.class_names],
        columns=[f"pred_{name}" for name in data.class_names],
    ).to_csv(out_dir / "confusion_matrix.csv")

    mia_rows = []
    mia_sample_limit = int(
        cfg["evaluation"].get("mia_artifact_max_samples_per_group", 1000)
    )
    for attack_score, score_artifacts in artifacts.get("mia", {}).items():
        for split in ("calibration", "evaluation"):
            scores = np.asarray(score_artifacts[f"{split}_scores"])
            labels = np.asarray(score_artifacts[f"{split}_labels"])
            for membership_label in (0, 1):
                group_indices = np.flatnonzero(labels == membership_label)
                selected = (
                    group_indices[:mia_sample_limit]
                    if mia_sample_limit > 0
                    else group_indices
                )
                mia_rows.extend(
                    {
                        "attack_score": attack_score,
                        "split": split,
                        "sample_id": int(sample_id),
                        "membership_label": membership_label,
                        "score": float(scores[sample_id]),
                        "full_group_size": int(len(group_indices)),
                        "artifact_sampled": bool(len(selected) < len(group_indices)),
                    }
                    for sample_id in selected
                )
    if mia_rows:
        pd.DataFrame(mia_rows).to_csv(out_dir / "mia_samples.csv", index=False)

    adapter_state = {
        key: value.detach().cpu()
        for key, value in trained_model.adapter_deltas().items()
    }
    torch.save(
        {
            "adapter_state": adapter_state,
            "run_name": cfg["run"]["name"],
            "method": method,
            "class_names": data.class_names,
            "pretrained_checkpoint": cfg["model"].get("pretrained_checkpoint", ""),
        },
        out_dir / "final_adapter.pt",
    )
    if bool(cfg["evaluation"].get("save_full_model", False)):
        torch.save(
            {
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in trained_model.state_dict().items()
                },
                "run_name": cfg["run"]["name"],
                "method": method,
                "class_names": data.class_names,
            },
            out_dir / "final_model.pt",
        )

    artifact_files = [
        "metrics.json",
        "config_resolved.yaml",
        "round_metrics.csv",
        "client_updates.csv",
        "privacy_ledger.csv",
        "test_predictions.csv",
        "classification_report.csv",
        "confusion_matrix.csv",
        "final_adapter.pt",
    ]
    if mia_rows:
        artifact_files.append("mia_samples.csv")
    if bool(cfg["evaluation"].get("save_full_model", False)):
        artifact_files.append("final_model.pt")
    save_json(
        {
            "run_name": cfg["run"]["name"],
            "files": artifact_files,
            "class_names": data.class_names,
            "test_samples": int(len(test_y)),
            "client_update_rows": int(len(artifacts["client_metrics"])),
            "mia_artifact_max_samples_per_group": mia_sample_limit,
            "mia_artifact_rows": int(len(mia_rows)),
        },
        out_dir / "artifacts_manifest.json",
    )

    summary_path = Path(cfg["run"].get("output_dir", "results")) / "all_results.csv"
    summary_row = pd.DataFrame([metrics])
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        old = old[old["run_name"] != cfg["run"]["name"]] if "run_name" in old.columns else old
        summary = pd.concat([old, summary_row], ignore_index=True, sort=False)
    else:
        summary = summary_row
    summary.to_csv(summary_path, index=False)

    print("Run complete")
    print(f"artifacts_dir: {out_dir}")
    for k, v in metrics.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
