"""White-box gradient-norm membership-inference audit for released adapters.

For a finished run directory (config_resolved.yaml + final_adapter.pt), rebuild
the released model, compute per-sample loss-gradient norms over the LoRA factors
and the classifier head for members (federated training pool) and non-members
(disjoint test split), and run the same calibration/evaluation threshold attack
as the black-box audit (50/50 split, 101 quantile thresholds, fixed seed).

Usage: python scripts/whitebox_mia.py results/<run_name> [--batch 256]
Writes results/<run_name>/whitebox_mia.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fedgauss.data import load_data  # noqa: E402
from fedgauss.model import build_model  # noqa: E402
from fedgauss.utils import set_seed  # noqa: E402


def threshold_attack(member: np.ndarray, nonmember: np.ndarray, seed: int = 0,
                     calibration_fraction: float = 0.5) -> dict:
    rng = np.random.default_rng(seed)
    m = rng.permutation(len(member)); n = rng.permutation(len(nonmember))
    mc = max(1, int(len(member) * calibration_fraction)); nc = max(1, int(len(nonmember) * calibration_fraction))
    cal = np.concatenate([member[m[:mc]], nonmember[n[:nc]]])
    cal_y = np.concatenate([np.ones(mc), np.zeros(nc)])
    ev = np.concatenate([member[m[mc:]], nonmember[n[nc:]]])
    ev_y = np.concatenate([np.ones(len(member) - mc), np.zeros(len(nonmember) - nc)])
    best, best_th = -np.inf, float(np.min(cal))
    for th in np.unique(np.quantile(cal, np.linspace(0, 1, 101))):
        tpr = float((cal[cal_y == 1] >= th).mean()); fpr = float((cal[cal_y == 0] >= th).mean())
        adv = tpr - fpr
        if adv > best:
            best, best_th = adv, float(th)
    tpr = float((ev[ev_y == 1] >= best_th).mean()); fpr = float((ev[ev_y == 0] >= best_th).mean())
    return {
        "advantage": tpr - fpr,
        "balanced_acc": 0.5 * (tpr + 1 - fpr),
        "auc": float(roc_auc_score(ev_y, ev)) if len(np.unique(ev_y)) == 2 else 0.5,
        "threshold": best_th,
        "n_member_eval": int(len(member) - mc),
        "n_nonmember_eval": int(len(nonmember) - nc),
    }


def grad_norms(model, dataset, cap=20000, seed=0) -> np.ndarray:
    params = [p for p in model.parameters() if p.requires_grad]
    rng = np.random.default_rng(seed)
    idx = np.arange(len(dataset))
    if len(idx) > cap:
        idx = rng.choice(idx, size=cap, replace=False)
    norms = []
    model.eval()
    for i in idx:
        x, y = dataset[i]
        x = x.unsqueeze(0); y = torch.tensor([y])
        model.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        norms.append(float(np.sqrt(sum((p.grad ** 2).sum().item() for p in params if p.grad is not None))))
    return np.asarray(norms)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load((args.run_dir / "config_resolved.yaml").read_text())
    seed = int(cfg["run"]["seed"])
    set_seed(seed)
    bundle = load_data(cfg, seed, int(cfg["federated"].get("min_client_samples", 20)))
    model = build_model(bundle.input_dim, bundle.num_classes, cfg["model"])
    payload = torch.load(args.run_dir / "final_adapter.pt", map_location="cpu", weights_only=False)
    adapter = payload["adapter_state"]
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            layer.set_from_effective_delta(adapter[f"layers.{i}"].float())
        if "head.weight" in adapter:
            model.head.weight.copy_(adapter["head.weight"].float())
        if "head.bias" in adapter:
            model.head.bias.copy_(adapter["head.bias"].float())
    member = grad_norms(model, bundle.train)
    nonmember = grad_norms(model, bundle.test)
    # Standard hypothesis: members have SMALLER gradient norms. Run both
    # orientations and report the standard one as primary, the flipped one
    # for completeness (no cherry-picking: both are always reported).
    primary = threshold_attack(-member, -nonmember)
    flipped = threshold_attack(member, nonmember)
    out = {"run": args.run_dir.name,
           "attack": "per-sample gradient norm (white-box, trainable params)",
           "orientation": "member-smaller-is-member (standard)",
           "member_mean": float(member.mean()), "nonmember_mean": float(nonmember.mean()),
           **primary, "flipped_advantage": flipped["advantage"], "flipped_auc": flipped["auc"]}
    (args.run_dir / "whitebox_mia.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
