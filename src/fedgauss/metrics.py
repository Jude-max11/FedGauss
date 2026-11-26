from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset


@torch.no_grad()
def predict_proba(model: torch.nn.Module, dataset: Dataset, device: torch.device, batch_size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs = []
    labels = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for x, y in loader:
        x = x.to(device)
        p = torch.softmax(model(x), dim=1).cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    return np.concatenate(probs, axis=0), np.concatenate(labels, axis=0)


def classification_metrics(probs: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    pred = probs.argmax(axis=1)
    metrics = {
        "acc": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
    }
    if probs.shape[1] == 2:
        positives = y == 1
        negatives = y == 0
        metrics["detection_rate"] = float(
            ((pred == 1) & positives).sum() / max(positives.sum(), 1)
        )
        metrics["false_alarm_rate"] = float(
            ((pred == 1) & negatives).sum() / max(negatives.sum(), 1)
        )
    return metrics


def _membership_stats(scores: np.ndarray, labels: np.ndarray, threshold: float) -> Tuple[float, float]:
    pred = (scores >= threshold).astype(np.int64)
    tp = ((pred == 1) & (labels == 1)).sum()
    fp = ((pred == 1) & (labels == 0)).sum()
    tn = ((pred == 0) & (labels == 0)).sum()
    fn = ((pred == 0) & (labels == 1)).sum()
    tpr = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    return float(tpr - fpr), float(0.5 * (tpr + tn / max(tn + fp, 1)))


def _threshold_membership_metrics(
    member_scores: np.ndarray,
    nonmember_scores: np.ndarray,
    calibration_fraction: float = 0.5,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Tune a threshold on one split and report it on a held-out split."""
    rng = np.random.default_rng(0)
    member_order = rng.permutation(len(member_scores))
    nonmember_order = rng.permutation(len(nonmember_scores))
    member_cut = max(1, min(len(member_scores) - 1, int(len(member_scores) * calibration_fraction)))
    nonmember_cut = max(1, min(len(nonmember_scores) - 1, int(len(nonmember_scores) * calibration_fraction)))
    cal_member = member_scores[member_order[:member_cut]]
    eval_member = member_scores[member_order[member_cut:]]
    cal_nonmember = nonmember_scores[nonmember_order[:nonmember_cut]]
    eval_nonmember = nonmember_scores[nonmember_order[nonmember_cut:]]

    cal_scores = np.concatenate([cal_member, cal_nonmember])
    cal_labels = np.concatenate([np.ones_like(cal_member), np.zeros_like(cal_nonmember)])
    thresholds = np.unique(np.quantile(cal_scores, np.linspace(0, 1, 101)))
    best_adv = -np.inf
    best_threshold = float(thresholds[0])
    for th in thresholds:
        adv, _bal = _membership_stats(cal_scores, cal_labels, float(th))
        if adv > best_adv:
            best_adv = adv
            best_threshold = float(th)

    eval_scores = np.concatenate([eval_member, eval_nonmember])
    eval_labels = np.concatenate([np.ones_like(eval_member), np.zeros_like(eval_nonmember)])
    advantage, balanced_acc = _membership_stats(eval_scores, eval_labels, best_threshold)
    auc = roc_auc_score(eval_labels, eval_scores) if len(np.unique(eval_labels)) == 2 else 0.5
    return (
        {
            "advantage": advantage,
            "balanced_acc": balanced_acc,
            "auc": float(auc),
            "threshold": best_threshold,
        },
        {
            "calibration_scores": cal_scores,
            "calibration_labels": cal_labels.astype(np.int64),
            "evaluation_scores": eval_scores,
            "evaluation_labels": eval_labels.astype(np.int64),
        },
    )


def membership_inference_metrics(
    member_probs: np.ndarray,
    member_y: np.ndarray,
    nonmember_probs: np.ndarray,
    nonmember_y: np.ndarray,
) -> Dict[str, float]:
    metrics, _artifacts = membership_inference_analysis(
        member_probs,
        member_y,
        nonmember_probs,
        nonmember_y,
    )
    return metrics


def membership_inference_analysis(
    member_probs: np.ndarray,
    member_y: np.ndarray,
    nonmember_probs: np.ndarray,
    nonmember_y: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate threshold MIAs using confidence and negative per-sample loss.

    The loss-based attack is the primary metric because it uses the target label
    and is stronger than a maximum-confidence-only attack for classification.
    Thresholds are selected on a fixed calibration split and reported on a
    disjoint evaluation split to avoid optimistic threshold fitting.
    """
    member_conf = member_probs.max(axis=1)
    nonmember_conf = nonmember_probs.max(axis=1)
    conf, conf_artifacts = _threshold_membership_metrics(member_conf, nonmember_conf)

    member_loss = -np.log(np.clip(member_probs[np.arange(len(member_y)), member_y], 1e-12, 1.0))
    nonmember_loss = -np.log(np.clip(nonmember_probs[np.arange(len(nonmember_y)), nonmember_y], 1e-12, 1.0))
    loss, loss_artifacts = _threshold_membership_metrics(-member_loss, -nonmember_loss)

    return (
        {
            # Retain the original field names for the primary loss-based MIA.
            "mia_advantage": loss["advantage"],
            "mia_balanced_acc": loss["balanced_acc"],
            "mia_auc": loss["auc"],
            "mia_threshold": loss["threshold"],
            "mia_confidence_advantage": conf["advantage"],
            "mia_confidence_balanced_acc": conf["balanced_acc"],
            "mia_confidence_auc": conf["auc"],
            "mia_confidence_threshold": conf["threshold"],
        },
        {
            "loss": loss_artifacts,
            "confidence": conf_artifacts,
        },
    )
