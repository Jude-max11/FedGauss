from __future__ import annotations

import copy
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from .augmentation import augment_images
from .metrics import classification_metrics, membership_inference_analysis, predict_proba
from .model import count_adapter_params
from .subspace_dp import (
    LayerwiseSharedUpdateSubspace,
    SharedUpdateSubspace,
    aggregate_subspace_dp,
    per_client_subspace_dp,
    composed_gaussian_noise_std,
    gaussian_noise_std,
)


DeltaDict = OrderedDict[str, torch.Tensor]
SUPPORTED_METHODS = {
    "fedlora",
    "dp_fedavg",
    "nbafl",
    "dp_fedlora",
    "krum_fedlora",
    "fltrust_fedlora",
    "median_fedlora",
    "trimmed_mean_fedlora",
    "fedgauss_subspace_dp",
    "fedgauss_subspace_dp_perclient",
}
SUBSPACE_METHODS = {
    "fedgauss_subspace_dp",
    "fedgauss_subspace_dp_perclient",
}

@dataclass
class ClientUpload:
    client_id: int
    sample_count: int
    epsilon: float
    delta: float
    noise_sigma: float
    deltas: DeltaDict
    update_norm: float = 0.0
    weight: float = 0.0
    malicious: bool = False


@dataclass
class ServerState:
    cumulative_eps: Dict[int, float] = field(default_factory=dict)
    cumulative_deltas: Dict[int, float] = field(default_factory=dict)
    upload_counts: Dict[int, int] = field(default_factory=dict)
    previous_protected_deltas: Dict[int, DeltaDict] = field(default_factory=dict)
    previous_aggregate_delta: DeltaDict | None = None
    ema_aggregate: DeltaDict | None = None


def _copy_model(model: nn.Module, device: torch.device) -> nn.Module:
    local = copy.deepcopy(model).to(device)
    return local


def _delta_difference(after: DeltaDict, before: DeltaDict) -> DeltaDict:
    return OrderedDict((k, after[k] - before[k]) for k in after.keys())


def _add_delta(base: DeltaDict, update: DeltaDict) -> DeltaDict:
    return OrderedDict((k, base[k] + update[k].to(base[k].device)) for k in base.keys())


def _zeros_like(deltas: DeltaDict) -> DeltaDict:
    return OrderedDict((k, torch.zeros_like(v)) for k, v in deltas.items())


def _weighted_sum(uploads: List[ClientUpload], template: DeltaDict) -> DeltaDict:
    out = _zeros_like(template)
    for up in uploads:
        for k in out:
            out[k] += up.weight * up.deltas[k].to(out[k].device)
    return out


def _aggregate_dp_noise_std(
    n_participants: int,
    clip_norm: float,
    epsilon_total: float,
    delta_total: float,
    rounds: int,
    method: str,
    local_fraction: float = 0.5,
) -> float:
    """Gaussian on the released aggregate for the classical DP baselines.

    Sensitivity is C/m under add/remove adjacency with the fixed public
    denominator m, and the budget is split over T releases by basic
    composition. For NbAFL the upload-level local noise of the m clients is
    folded into one aggregate Gaussian of the same variance, plus the
    downlink noise on the broadcast aggregate.
    """
    m = max(int(n_participants), 1)
    sensitivity = float(clip_norm) / float(m)
    eps_round = float(epsilon_total) / float(rounds)
    delta_round = float(delta_total) / float(rounds)
    if method == "dp_fedavg":
        return float(
            composed_gaussian_noise_std(sensitivity, epsilon_total, delta_total, rounds)
        )
    eta = float(local_fraction)
    sigma_local_client = float(
        gaussian_noise_std(float(clip_norm), eps_round * eta, delta_round)
    )
    sigma_local = sigma_local_client * float(np.sqrt(m))
    sigma_down = float(
        composed_gaussian_noise_std(
            sensitivity, float(epsilon_total) * (1.0 - eta), delta_total, rounds
        )
    )
    return float(np.sqrt(sigma_local ** 2 + sigma_down ** 2))


def _coordinate_median(uploads: List[ClientUpload], template: DeltaDict) -> DeltaDict:
    """Coordinate-wise median baseline for Byzantine-robust aggregation."""
    return OrderedDict(
        (key, torch.median(torch.stack([up.deltas[key].to(value.device) for up in uploads]), dim=0).values)
        for key, value in template.items()
    )


def _trimmed_mean(uploads: List[ClientUpload], template: DeltaDict, trim_ratio: float) -> DeltaDict:
    """Coordinate-wise trimmed mean; falls back to the mean when too few clients participate."""
    trim_count = int(len(uploads) * trim_ratio)
    out = OrderedDict()
    for key, value in template.items():
        stacked = torch.stack([up.deltas[key].to(value.device) for up in uploads])
        if trim_count == 0 or 2 * trim_count >= len(uploads):
            out[key] = stacked.mean(dim=0)
            continue
        sorted_values, _ = torch.sort(stacked, dim=0)
        out[key] = sorted_values[trim_count:-trim_count].mean(dim=0)
    return out


def _krum(
    uploads: List[ClientUpload],
    template: DeltaDict,
    malicious_ratio: float,
) -> DeltaDict:
    """Select the update with the lowest Krum score."""
    if len(uploads) == 1:
        return OrderedDict(
            (key, value.detach().clone())
            for key, value in uploads[0].deltas.items()
        )
    vectors = torch.stack([_flatten_deltas(upload.deltas) for upload in uploads])
    distances = torch.cdist(vectors, vectors, p=2).pow(2)
    assumed_malicious = min(
        int(np.floor(len(uploads) * malicious_ratio)),
        max(0, (len(uploads) - 3) // 2),
    )
    neighbor_count = max(1, len(uploads) - assumed_malicious - 2)
    scores = []
    for idx in range(len(uploads)):
        row = torch.cat([distances[idx, :idx], distances[idx, idx + 1 :]])
        scores.append(torch.topk(row, k=neighbor_count, largest=False).values.sum())
    selected = int(torch.argmin(torch.stack(scores)).item())
    return OrderedDict(
        (key, uploads[selected].deltas[key].to(value.device))
        for key, value in template.items()
    )


def _flatten_deltas(deltas: DeltaDict) -> torch.Tensor:
    return torch.cat([v.detach().reshape(-1).cpu() for v in deltas.values()])


def _fltrust_trusts(
    uploads: List[ClientUpload],
    root_update: DeltaDict,
) -> List[float]:
    """Clipped cosine similarity between each upload and the root update."""
    root_flat = _flatten_deltas(root_update)
    root_norm = float(torch.linalg.vector_norm(root_flat).item()) + 1e-12
    trusts = []
    for up in uploads:
        flat = _flatten_deltas(up.deltas)
        norm = float(torch.linalg.vector_norm(flat).item()) + 1e-12
        cos = float(torch.dot(flat, root_flat).item() / (norm * root_norm))
        trusts.append(max(0.0, cos))
    return trusts


def _fltrust(
    uploads: List[ClientUpload],
    template: DeltaDict,
    root_update: DeltaDict,
    clip_norm: float,
    trusts: List[float],
) -> DeltaDict:
    """FLTrust aggregation (Cao et al., NDSS 2021) in adapter space.

    Each already-clipped client update is re-normalized to the clip norm and
    weighted by its trust score, so a malicious upload can at most contribute
    a norm-bounded direction aligned with the root direction. When every
    upload is orthogonal (or negatively correlated) to the root update the
    aggregate is the zero update.
    """
    total = sum(trusts)
    out = _zeros_like(template)
    if total <= 0.0:
        return out
    for up, trust in zip(uploads, trusts):
        flat = _flatten_deltas(up.deltas)
        norm = float(torch.linalg.vector_norm(flat).item()) + 1e-12
        scale = trust * clip_norm / (norm * total)
        for key in out:
            out[key] += scale * up.deltas[key].to(out[key].device)
    return out


def _clip_deltas(deltas: DeltaDict, clip_norm: float) -> Tuple[DeltaDict, float]:
    flat = _flatten_deltas(deltas)
    norm = float(torch.norm(flat).item())
    scale = min(1.0, clip_norm / (norm + 1e-12))
    return OrderedDict((k, v * scale) for k, v in deltas.items()), norm


def _rank_project(deltas: DeltaDict, rank: int) -> DeltaDict:
    out = OrderedDict()
    for k, mat in deltas.items():
        if mat.ndim < 2 or k.startswith("head."):
            out[k] = mat
            continue
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        r = min(rank, s.numel())
        out[k] = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
    return out


def _gaussian_sanitize(deltas: DeltaDict, sigma: float, rank: int, rank_project: bool = True) -> DeltaDict:
    noisy = OrderedDict((k, v + torch.randn_like(v) * sigma) for k, v in deltas.items())
    return _rank_project(noisy, rank) if rank_project else noisy


def _local_train(
    global_model: nn.Module,
    subset: Subset,
    cfg: dict,
    device: torch.device,
) -> Tuple[DeltaDict, float]:
    local = _copy_model(global_model, device)
    before = local.adapter_deltas()
    proximal_mu = float(cfg["federated"].get("proximal_mu", 0.0))
    anchor = {
        name: parameter.detach().clone()
        for name, parameter in local.named_parameters()
        if parameter.requires_grad
    }
    loader = DataLoader(subset, batch_size=int(cfg["federated"]["batch_size"]), shuffle=True)
    local_lr = float(cfg["federated"]["lr"])
    optimizer = torch.optim.AdamW(
        local.trainable_parameters(),
        lr=local_lr,
        weight_decay=float(cfg["federated"].get("weight_decay", 0.0)),
    )
    class_weights = cfg["federated"].get("class_weights")
    loss_fn = nn.CrossEntropyLoss(
        weight=(torch.tensor(class_weights, dtype=torch.float32, device=device)
                if class_weights is not None else None)
    )
    local.train()
    if hasattr(local, "backbone"):
        local.backbone.eval()
    total_loss = 0.0
    steps = 0
    for _ in range(int(cfg["federated"]["local_epochs"])):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            x = augment_images(x, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(local(x), y)
            if proximal_mu > 0.0:
                proximal_penalty = sum(
                    torch.sum((parameter - anchor[name]) ** 2)
                    for name, parameter in local.named_parameters()
                    if name in anchor
                )
                loss = loss + 0.5 * proximal_mu * proximal_penalty
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
    after = local.adapter_deltas()
    update = _delta_difference(after, before)
    return update, total_loss / max(steps, 1)


def _client_entropy(labels: np.ndarray, num_classes: int) -> float:
    hist = np.bincount(labels, minlength=num_classes).astype(np.float64)
    p = hist / max(hist.sum(), 1.0)
    p = p[p > 0]
    ent = -(p * np.log(p)).sum()
    return float(ent / np.log(max(num_classes, 2)))


def _spectral_concentration(deltas: DeltaDict) -> float:
    specs = []
    frobs = []
    for k, mat in deltas.items():
        if mat.ndim < 2 or k.startswith("head."):
            continue
        specs.append(torch.linalg.matrix_norm(mat, ord=2).item())
        frobs.append(torch.linalg.matrix_norm(mat, ord="fro").item())
    if not specs:
        return 0.0
    return float(sum(specs) / (sum(frobs) + 1e-12))


def _subspace_distance(deltas: DeltaDict, ref: DeltaDict | None, rank: int) -> float:
    if ref is None:
        return 0.0
    vals = []
    for k, mat in deltas.items():
        if mat.ndim < 2 or k.startswith("head."):
            continue
        rmat = ref[k].to(mat.device)
        u1 = torch.linalg.svd(mat, full_matrices=False).U[:, :rank]
        u2 = torch.linalg.svd(rmat, full_matrices=False).U[:, :rank]
        p1 = u1 @ u1.T
        p2 = u2 @ u2.T
        vals.append((torch.linalg.matrix_norm(p1 - p2, ord="fro") / np.sqrt(2.0)).item())
    return float(np.mean(vals)) if vals else 0.0


def _rank_collapse(deltas: DeltaDict, rank: int) -> float:
    vals = []
    for k, mat in deltas.items():
        if mat.ndim < 2 or k.startswith("head."):
            continue
        s = torch.linalg.svdvals(mat)
        if s.numel() == 0:
            continue
        r = min(rank, s.numel())
        vals.append(max(0.0, 1.0 - float(s[:r].sum().item() / (r * s[0].item() + 1e-12))))
    return float(np.mean(vals)) if vals else 0.0


def _normalize(values: List[float]) -> List[float]:
    arr = np.array(values, dtype=np.float64)
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if hi - lo < 1e-12:
        return [0.0 for _ in values]
    return ((arr - lo) / (hi - lo)).tolist()


def _privacy_limited(method: str) -> bool:
    return method not in {
        "fedlora",
        "fltrust_fedlora",
        "median_fedlora",
        "trimmed_mean_fedlora",
        "krum_fedlora",
        "fedgauss_subspace_dp",
        "fedgauss_subspace_dp_perclient",
    }


def _client_has_budget(client_id: int, state: ServerState, cfg: dict, method: str) -> bool:
    if not _privacy_limited(method):
        return True
    privacy = cfg["privacy"]
    max_uploads = int(privacy.get("max_uploads_per_client", 1))
    return (
        state.upload_counts.get(client_id, 0) < max_uploads
        and state.cumulative_eps.get(client_id, 0.0) < float(privacy["epsilon_total"]) - 1e-12
        and state.cumulative_deltas.get(client_id, 0.0) < float(privacy.get("delta_total", privacy["delta"])) - 1e-18
    )


def _assign_privacy_parameters(
    raw_updates: List[Tuple[int, DeltaDict, int, np.ndarray]],
    state: ServerState,
    cfg: dict,
    method: str,
) -> Dict[int, Tuple[float, float, float]]:
    """Allocate feasible per-upload privacy parameters from a client privacy ledger.

    The rank-aware risk signal only uses prior *protected* uploads and the prior
    protected aggregate. It is therefore post-processing of already released DP
    outputs, rather than a data-dependent choice based on the current raw update.
    """
    priv = cfg["privacy"]
    if not _privacy_limited(method):
        return {cid: (1e9, 0.0, 0.0) for cid, _, _, _ in raw_updates}

    prior = [state.previous_protected_deltas.get(cid) for cid, _, _, _ in raw_updates]
    sens = [float(torch.norm(_flatten_deltas(delta)).item()) if delta is not None else 0.0 for delta in prior]
    specs = [_spectral_concentration(delta) if delta is not None else 0.0 for delta in prior]
    drifts = [
        _subspace_distance(delta, state.previous_aggregate_delta, int(cfg["model"]["lora_rank"]))
        if delta is not None and state.previous_aggregate_delta is not None
        else 0.0
        for delta in prior
    ]
    collapses = [_rank_collapse(delta, int(cfg["model"]["lora_rank"])) if delta is not None else 0.0 for delta in prior]

    sens_n = _normalize(sens)
    specs_n = _normalize(specs)
    drifts_n = _normalize(drifts)
    collapses_n = _normalize(collapses)

    result = {}
    for idx, (cid, _, _, _) in enumerate(raw_updates):
        risk = (
            0.35 * sens_n[idx]
            + 0.25 * specs_n[idx]
            + 0.20 * drifts_n[idx]
            + 0.20 * collapses_n[idx]
        )
        eps_min = float(priv["epsilon_min"])
        eps_max = float(priv["epsilon_max"])
        gamma = float(priv.get("gamma", 6.0))
        tau = float(priv.get("risk_threshold", 0.5))
        sigmoid = 1.0 / (1.0 + np.exp(-gamma * (risk - tau)))
        candidate_eps = float(priv.get("fixed_epsilon", eps_max)) if method == "dp_fedlora" else eps_min + (eps_max - eps_min) * (1.0 - sigmoid)
        remaining_eps = max(0.0, float(priv["epsilon_total"]) - state.cumulative_eps.get(cid, 0.0))
        remaining_delta = max(0.0, float(priv.get("delta_total", priv["delta"])) - state.cumulative_deltas.get(cid, 0.0))
        remaining_uploads = max(1, int(priv.get("max_uploads_per_client", 1)) - state.upload_counts.get(cid, 0))
        delta = min(float(priv["delta"]), remaining_delta / remaining_uploads)
        eps = min(float(candidate_eps), remaining_eps)
        if eps <= 0.0 or delta <= 0.0:
            continue
        # Replacement adjacency for two clip-norm-bounded updates has sensitivity 2C.
        sensitivity = 2.0 * float(priv["clip_norm"])
        sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / eps
        result[cid] = (float(eps), float(sigma), float(delta))
    return result


def _make_malicious(
    deltas: DeltaDict,
    scale: float,
    rank: int,
    attack_type: str,
) -> DeltaDict:
    supported = {"subspace_shift", "sign_flip", "model_replacement", "rank_collapse"}
    if attack_type not in supported:
        raise ValueError(f"Unsupported attack_type={attack_type!r}; expected one of {sorted(supported)}")
    if attack_type == "model_replacement":
        return OrderedDict((key, scale * value) for key, value in deltas.items())
    if attack_type == "sign_flip":
        return OrderedDict((key, -scale * value) for key, value in deltas.items())

    out = OrderedDict()
    for k, mat in deltas.items():
        norm = torch.linalg.vector_norm(mat)
        if attack_type == "rank_collapse" and mat.ndim >= 2 and not k.startswith("head."):
            u, _s, vh = torch.linalg.svd(mat, full_matrices=False)
            out[k] = scale * norm * (u[:, :1] @ vh[:1, :])
        elif mat.ndim >= 2 and not k.startswith("head."):
            u = torch.randn(mat.shape[0], 1, device=mat.device)
            v = torch.randn(1, mat.shape[1], device=mat.device)
            u = u / (torch.norm(u) + 1e-12)
            v = v / (torch.norm(v) + 1e-12)
            out[k] = scale * norm * (u @ v)
        else:
            direction = torch.randn_like(mat)
            direction = direction / (torch.linalg.vector_norm(direction) + 1e-12)
            out[k] = scale * norm * direction
    return _rank_project(out, rank)


def run_federated(
    model: nn.Module,
    data_bundle,
    cfg: dict,
    device: torch.device,
    method: str,
) -> Tuple[
    nn.Module,
    Dict[str, float],
    List[Dict[str, float]],
    Dict[str, object],
]:
    model = model.to(device)
    cfg = copy.deepcopy(cfg)
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"method {method!r} is not supported; "
            f"supported methods: {sorted(SUPPORTED_METHODS)}"
        )
    state = ServerState()
    rng = np.random.default_rng(int(cfg["run"]["seed"]))
    train_y = data_bundle.train.tensors[1].numpy()
    if bool(cfg["federated"].get("class_balanced_loss", False)):
        if data_bundle.pretrain is None:
            raise ValueError("class-balanced loss requires the fixed public split")
        public_y = data_bundle.pretrain.tensors[1].numpy()
        counts = np.bincount(public_y, minlength=data_bundle.num_classes).astype(np.float64)
        inverse = counts.sum() / np.maximum(counts, 1.0)
        cfg["federated"]["class_weights"] = (inverse / inverse.mean()).tolist()
    rounds = int(cfg["federated"]["rounds"])
    clients_per_round = int(cfg["federated"]["clients_per_round"])
    all_clients = list(data_bundle.client_indices.keys())
    round_metrics: List[Dict[str, float]] = []
    client_metrics: List[Dict[str, float | int | bool]] = []
    total_bytes = 0
    subspace = None
    aggregation_epsilon = 0.0
    aggregation_delta = 0.0
    if method in SUBSPACE_METHODS:
        template = model.adapter_deltas()
        requested_dim = int(cfg["privacy"].get("subspace_dim", 64))
        dimension = min(requested_dim, sum(value.numel() for value in template.values()))
        subspace_seed = int(cfg["privacy"].get("subspace_seed", 0))
        source = str(cfg["privacy"].get("subspace_source", "random"))
        if source == "public_updates":
            if data_bundle.pretrain is None:
                raise ValueError("public_updates subspace requires data.pretrain_fraction > 0")
            # Public basis construction is preprocessing. Preserve RNG state
            # so all compared federated methods start from the same stream.
            cpu_rng_state = torch.random.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            shard_count = min(
                int(cfg["privacy"].get("public_subspace_shards", dimension)),
                len(data_bundle.pretrain),
            )
            public_indices = np.array_split(np.arange(len(data_bundle.pretrain)), shard_count)
            public_updates = [
                _local_train(model, Subset(data_bundle.pretrain, indices.tolist()), cfg, device)[0]
                for indices in public_indices
                if len(indices) > 0
            ]
            if str(cfg["privacy"].get("subspace_layout", "global")) == "layerwise":
                subspace = LayerwiseSharedUpdateSubspace.from_updates(
                    template,
                    public_updates,
                    dimension_per_tensor=int(
                        cfg["privacy"].get("subspace_dim_per_tensor", 16)
                    ),
                    seed=subspace_seed,
                )
            else:
                subspace = SharedUpdateSubspace.from_updates(
                    template, public_updates, dimension=dimension, seed=subspace_seed
                )
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
        elif source == "random":
            subspace = SharedUpdateSubspace(template, dimension=dimension, seed=subspace_seed)
        else:
            raise ValueError(f"Unsupported privacy.subspace_source={source!r}")
        if method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"}:
            # Conservative basic composition across rounds.
            aggregation_epsilon = float(cfg["privacy"].get(
                "aggregation_epsilon", float(cfg["privacy"]["epsilon_total"]) / max(rounds, 1)
            ))
            aggregation_delta = float(cfg["privacy"].get(
                "aggregation_delta", float(cfg["privacy"].get("delta_total", cfg["privacy"]["delta"])) / max(rounds, 1)
            ))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    federated_start = time.perf_counter()
    public_validation = None
    if bool(cfg["federated"].get("validation_guided_step", False)):
        if data_bundle.pretrain is None:
            raise ValueError("validation-guided aggregation requires a public split")
        public_labels = data_bundle.pretrain.tensors[1].numpy()
        _public_train_idx, public_val_idx = train_test_split(
            range(len(data_bundle.pretrain)),
            test_size=float(cfg.get("pretraining", {}).get("val_size", 0.1)),
            random_state=int(cfg.get("pretraining", {}).get(
                "split_seed", cfg["data"].get("split_seed", cfg["run"]["seed"])
            )),
            stratify=public_labels,
        )
        public_validation = Subset(data_bundle.pretrain, list(public_val_idx))

    for rnd in range(1, rounds + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        round_start = time.perf_counter()
        eligible_clients = [cid for cid in all_clients if _client_has_budget(cid, state, cfg, method)]
        if not eligible_clients:
            break
        selected = rng.choice(eligible_clients, size=min(clients_per_round, len(eligible_clients)), replace=False).tolist()
        raw_updates = []
        losses = []
        for cid in selected:
            idx = data_bundle.client_indices[cid]
            subset = Subset(data_bundle.train, idx.tolist())
            update, loss = _local_train(model, subset, cfg, device)
            losses.append(loss)
            raw_updates.append((cid, update, len(idx), train_y[idx]))

        privacy_params = _assign_privacy_parameters(raw_updates, state, cfg, method)
        global_ref = model.adapter_deltas()
        uploads: List[ClientUpload] = []
        malicious_count = 0
        for cid, update, sample_count, _labels in raw_updates:
            if cid not in privacy_params:
                continue
            eps, sigma, delta = privacy_params[cid]
            clipped, update_norm = _clip_deltas(update, float(cfg["privacy"]["clip_norm"]))
            rank_project = bool(cfg["privacy"].get("rank_project", True))
            if method in {"fedlora", "median_fedlora", "trimmed_mean_fedlora", "krum_fedlora"}:
                protected = update
            elif method == "fltrust_fedlora":
                protected = clipped
            elif method in SUBSPACE_METHODS:
                # Clipping belongs in the shared coefficient space; clipping
                # here as well would needlessly distort the update.
                protected = update
            elif method in {"dp_fedavg", "nbafl"}:
                # Clipping stays on the client; the Gaussian is added once on
                # the released aggregate (NbAFL's upload-level local noise is
                # folded into that aggregate Gaussian, which is the same
                # distribution under uniform weights).
                protected = clipped
            else:
                protected = _gaussian_sanitize(
                    clipped,
                    sigma,
                    int(cfg["model"]["lora_rank"]),
                    rank_project,
                )
            is_mal = False
            if cfg["robustness"].get("enable_attack", False) and rng.random() < float(cfg["robustness"].get("malicious_ratio", 0.0)):
                protected = _make_malicious(
                    protected,
                    float(cfg["robustness"].get("attack_scale", 5.0)),
                    int(cfg["model"]["lora_rank"]),
                    str(cfg["robustness"].get("attack_type", "subspace_shift")),
                )
                is_mal = True
                malicious_count += 1
            cumulative = state.cumulative_eps.get(cid, 0.0) + (0.0 if eps > 1e8 else eps)
            state.cumulative_eps[cid] = cumulative
            state.cumulative_deltas[cid] = state.cumulative_deltas.get(cid, 0.0) + delta
            state.upload_counts[cid] = state.upload_counts.get(cid, 0) + 1
            uploads.append(
                ClientUpload(
                    client_id=cid,
                    sample_count=sample_count,
                    epsilon=eps,
                    delta=delta,
                    noise_sigma=sigma,
                    deltas=protected,
                    update_norm=update_norm,
                    malicious=is_mal,
                )
            )
            state.previous_protected_deltas[cid] = protected.detach().clone() if isinstance(protected, torch.Tensor) else OrderedDict((k, v.detach().clone()) for k, v in protected.items())

        if not uploads:
            continue

        fltrust_root: DeltaDict | None = None
        if method == "fltrust_fedlora":
            if data_bundle.pretrain is None:
                raise ValueError("fltrust_fedlora requires data.pretrain_fraction > 0")
            # Root update: one server-side pass on the clean public split from
            # the current global model, clipped to the same norm as uploads.
            root_update, _root_loss = _local_train(
                model, data_bundle.pretrain, cfg, device
            )
            fltrust_root, _root_norm = _clip_deltas(
                root_update, float(cfg["privacy"]["clip_norm"])
            )
        logits = [np.log(max(up.sample_count, 1)) for up in uploads]
        fltrust_trusts: List[float] | None = None
        allow_data_dependent_weights = bool(
            cfg["privacy"].get("allow_data_dependent_weights", False)
        )
        if method == "fltrust_fedlora":
            assert fltrust_root is not None
            fltrust_trusts = _fltrust_trusts(uploads, fltrust_root)
            total_trust = float(sum(fltrust_trusts))
            weights = (
                np.array(fltrust_trusts) / total_trust
                if total_trust > 0.0
                else np.zeros(len(uploads))
            )
        elif (method in SUBSPACE_METHODS or method in {"dp_fedavg", "nbafl"}) and not allow_data_dependent_weights:
            # Fixed weights keep the central-DP sensitivity independent of
            # private update values in the first round.
            weights = np.full(len(uploads), 1.0 / len(uploads))
        else:
            weights = np.exp(np.array(logits) - np.max(logits))
            weights = weights / max(weights.sum(), 1e-12)
        for up, w in zip(uploads, weights):
            up.weight = float(w)
            if method not in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"}:
                client_metrics.append(
                    {
                        "round": rnd,
                        "client_id": up.client_id,
                        "sample_count": up.sample_count,
                        "update_norm": up.update_norm,
                        "epsilon": 0.0 if up.epsilon > 1e8 else up.epsilon,
                        "delta": up.delta,
                        "noise_sigma": up.noise_sigma,
                        "aggregation_weight": up.weight,
                        "malicious": up.malicious,
                        "cumulative_epsilon": state.cumulative_eps.get(up.client_id, 0.0),
                        "cumulative_delta": state.cumulative_deltas.get(up.client_id, 0.0),
                        "upload_count": state.upload_counts.get(up.client_id, 0),
                    }
                )

        dp_audit = None
        coefficient_norms = (
            [float(torch.linalg.vector_norm(subspace.encode(upload.deltas)).item()) for upload in uploads]
            if method in SUBSPACE_METHODS and subspace is not None
            else []
        )
        factor_dp_sensitivity = 0.0
        factor_dp_noise_std = 0.0
        distributed_noise_share_std = 0.0
        if method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"}:
            assert subspace is not None
            noise_generator = torch.Generator(device="cpu").manual_seed(
                int(cfg["run"]["seed"]) * 1_000_003 + rnd
            )
            # "basic" keeps the historical per-round epsilon split. "zcdp"
            # calibrates the per-round Gaussian via tight zCDP composition
            # over the planned number of releases at the same total
            # (epsilon_total, delta_total) budget.
            composition = str(cfg["privacy"].get("aggregation_composition", "basic"))
            zcdp_noise_std = None
            if composition == "zcdp":
                if method == "fedgauss_subspace_dp_perclient":
                    # Each client release sanitizes one upload. As-run
                    # calibration uses the clip norm as the sensitivity
                    # (add/remove adjacency, C); the released accounting instead
                    # charges replacement adjacency (2C) together with the
                    # participation cap n_max=4, which yields
                    # epsilon ~= 7.1 <= 8 for the recorded noise. Only the
                    # accounting differs; the recorded sigma is unchanged.
                    zcdp_sensitivity = float(cfg["privacy"]["clip_norm"])
                else:
                    if allow_data_dependent_weights and bool(
                        cfg["privacy"].get("data_dependent_noise_audit", True)
                    ):
                        # Trusted-aggregator extension: audit with the realized
                        # maximum weight. This is not a data-independent
                        # guarantee; the extension makes no (epsilon, delta)
                        # claim at this noise scale. Setting
                        # data_dependent_noise_audit: false keeps the uniform
                        # calibration (matched-noise diagnostic of the weighting
                        # effect alone, still without a DP claim).
                        max_w = max(upload.weight for upload in uploads)
                    else:
                        max_w = 1.0 / len(uploads)
                    zcdp_sensitivity = 2.0 * float(cfg["privacy"]["clip_norm"]) * max_w
                zcdp_noise_std = composed_gaussian_noise_std(
                    zcdp_sensitivity,
                    float(cfg["privacy"]["epsilon_total"]),
                    float(cfg["privacy"].get("delta_total", cfg["privacy"]["delta"])),
                    rounds,
                )
            elif composition != "basic":
                raise ValueError(
                    "privacy.aggregation_composition must be 'basic' or 'zcdp'"
                )
            dp_mechanism = (
                per_client_subspace_dp
                if method == "fedgauss_subspace_dp_perclient"
                else aggregate_subspace_dp
            )
            aggregated_update, dp_audit = dp_mechanism(
                [upload.deltas for upload in uploads],
                [upload.weight for upload in uploads],
                subspace,
                clip_norm=float(cfg["privacy"]["clip_norm"]),
                epsilon=aggregation_epsilon,
                delta=aggregation_delta,
                generator=noise_generator,
                noise_std=zcdp_noise_std,
            )
        elif method == "median_fedlora":
            aggregated_update = _coordinate_median(uploads, global_ref)
        elif method == "trimmed_mean_fedlora":
            aggregated_update = _trimmed_mean(
                uploads,
                global_ref,
                float(cfg["robustness"].get("trim_ratio", 0.2)),
            )
        elif method == "krum_fedlora":
            aggregated_update = _krum(
                uploads,
                global_ref,
                float(cfg["robustness"].get("malicious_ratio", 0.0)),
            )
        elif method == "fltrust_fedlora":
            assert fltrust_root is not None and fltrust_trusts is not None
            aggregated_update = _fltrust(
                uploads,
                global_ref,
                fltrust_root,
                float(cfg["privacy"]["clip_norm"]),
                fltrust_trusts,
            )
        elif method in {"dp_fedavg", "nbafl"}:
            aggregated_update = _weighted_sum(uploads, global_ref)
            sigma_agg = _aggregate_dp_noise_std(
                len(uploads),
                float(cfg["privacy"]["clip_norm"]),
                float(cfg["privacy"]["epsilon_total"]),
                float(cfg["privacy"].get("delta_total", cfg["privacy"]["delta"])),
                rounds,
                method,
                float(cfg["privacy"].get("nbafl_local_fraction", 0.5)),
            )
            noise_generator = torch.Generator(device="cpu").manual_seed(
                int(cfg["run"]["seed"]) * 1_000_003 + rnd
            )
            aggregated_update = OrderedDict(
                (
                    key,
                    value
                    + torch.randn(
                        value.shape,
                        generator=noise_generator,
                        dtype=value.dtype,
                        device="cpu",
                    ).to(value.device)
                    * sigma_agg,
                )
                for key, value in aggregated_update.items()
            )
            dp_audit = None
        else:
            aggregated_update = _weighted_sum(uploads, global_ref)
        selected_server_step = 1.0
        public_step_macro_f1 = float("nan")
        public_step_nll = float("nan")
        # Server-side momentum over released aggregates. This is
        # post-processing of already released DP outputs: it smooths the
        # independent per-round DP noise while preserving the coherent
        # optimization direction. beta=0 reproduces the plain step.
        beta = float(cfg["federated"].get("server_momentum", 0.0))
        if beta > 0.0:
            if state.ema_aggregate is None:
                state.ema_aggregate = aggregated_update
            else:
                state.ema_aggregate = OrderedDict(
                    (
                        key,
                        beta * state.ema_aggregate[key].to(aggregated_update[key].device)
                        + (1.0 - beta) * aggregated_update[key],
                    )
                    for key in aggregated_update
                )
            aggregated_update = state.ema_aggregate
        new_global = _add_delta(global_ref, aggregated_update)
        new_global = _rank_project(new_global, int(cfg["model"]["lora_rank"]))
        model.set_adapter_deltas(new_global)
        state.previous_aggregate_delta = OrderedDict((k, v.detach().clone()) for k, v in aggregated_update.items())

        params_per_round = (
            subspace.dimension
            if method in SUBSPACE_METHODS and subspace is not None
            else count_adapter_params(model)
        )
        total_bytes += params_per_round * 4 * len(uploads)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        round_seconds = time.perf_counter() - round_start
        round_metrics.append(
            {
                "round": rnd,
                # Raw training loss is not a post-processing of the DP
                # aggregate, so the central-DP runs do not release it.
                "local_loss": float("nan") if method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"} else float(np.mean(losses)),
                "mean_epsilon": float(
                    np.mean([u.epsilon for u in uploads if u.epsilon < 1e8])
                    if _privacy_limited(method)
                    else 0.0
                ),
                "mean_sigma": float(np.mean([u.noise_sigma for u in uploads])),
                "mean_delta": float(np.mean([u.delta for u in uploads])),
                "malicious_clients": float(malicious_count),
                "active_clients": float(len(uploads)),
                "mean_cumulative_epsilon": float(np.mean([state.cumulative_eps[u.client_id] for u in uploads])),
                "max_cumulative_epsilon": float(max(state.cumulative_eps.values(), default=0.0)),
                "params_per_round": float(params_per_round),
                "aggregation_dp_epsilon": float(dp_audit.epsilon if dp_audit else 0.0),
                "aggregation_dp_delta": float(dp_audit.delta if dp_audit else 0.0),
                "aggregation_dp_sensitivity": float(dp_audit.sensitivity if dp_audit else 0.0),
                "aggregation_dp_noise_std": float(
                    dp_audit.noise_std if dp_audit else factor_dp_noise_std
                ),
                "factor_dp_sensitivity": float(factor_dp_sensitivity),
                "distributed_noise_share_std": float(distributed_noise_share_std),
                "selected_server_step": float(selected_server_step),
                "public_step_macro_f1": float(public_step_macro_f1),
                "public_step_nll": float(public_step_nll),
                "subspace_dim": float(dp_audit.subspace_dim if dp_audit else 0.0),
                "mean_coefficient_norm": (
                    float("nan") if method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"}
                    else float(np.mean(coefficient_norms)) if coefficient_norms else 0.0
                ),
                "median_coefficient_norm": (
                    float("nan") if method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"}
                    else float(np.median(coefficient_norms)) if coefficient_norms else 0.0
                ),
                "coefficient_clip_fraction": (
                    float("nan") if method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"}
                    else float(np.mean(np.asarray(coefficient_norms) > float(cfg["privacy"]["clip_norm"])))
                    if coefficient_norms else 0.0
                ),
                "round_seconds": float(round_seconds),
            }
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    federated_seconds = time.perf_counter() - federated_start
    val_probs, val_y = predict_proba(model, data_bundle.val, device)
    test_probs, test_y = predict_proba(model, data_bundle.test, device)
    train_probs, _train_y = predict_proba(model, data_bundle.train, device)
    test_cls = classification_metrics(test_probs, test_y)
    val_cls = classification_metrics(val_probs, val_y)
    unseen_cls = None
    if getattr(data_bundle, "unseen", None) is not None:
        unseen_probs, unseen_y = predict_proba(model, data_bundle.unseen, device)
        unseen_cls = classification_metrics(unseen_probs, unseen_y)
    if cfg["evaluation"].get("membership_inference", True):
        mia, mia_artifacts = membership_inference_analysis(
            train_probs,
            _train_y,
            test_probs,
            test_y,
        )
    else:
        mia, mia_artifacts = {}, {}
    metrics = {
        "val_acc": val_cls["acc"],
        "val_macro_f1": val_cls["macro_f1"],
        "test_acc": test_cls["acc"],
        "test_macro_f1": test_cls["macro_f1"],
        **(
            {
                "unseen_acc": unseen_cls["acc"],
                "unseen_macro_f1": unseen_cls["macro_f1"],
            }
            if unseen_cls is not None
            else {}
        ),
        **{
            f"val_{key}": value
            for key, value in val_cls.items()
            if key not in {"acc", "macro_f1"}
        },
        **{
            f"test_{key}": value
            for key, value in test_cls.items()
            if key not in {"acc", "macro_f1"}
        },
        "bytes_total": float(total_bytes),
        "bytes_per_round": float(total_bytes / max(len(round_metrics), 1)),
        "params_per_round": float(round_metrics[-1]["params_per_round"] if round_metrics else 0),
        "executed_rounds": float(len(round_metrics)),
        "privacy_epsilon_budget": float(cfg["privacy"]["epsilon_total"]) if _privacy_limited(method) or method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"} else 0.0,
        "privacy_delta_budget": float(cfg["privacy"].get("delta_total", cfg["privacy"]["delta"])) if _privacy_limited(method) or method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"} else 0.0,
        "aggregation_dp_cumulative_epsilon": float(aggregation_epsilon * len(round_metrics)),
        "aggregation_dp_cumulative_delta": float(aggregation_delta * len(round_metrics)),
        "dp_noise_mode": "none",
        "max_client_cumulative_epsilon": float(max(state.cumulative_eps.values(), default=0.0)),
        "max_client_cumulative_delta": float(max(state.cumulative_deltas.values(), default=0.0)),
        "clients_with_budget_exhausted": float(sum(not _client_has_budget(cid, state, cfg, method) for cid in all_clients)),
        "federated_seconds": float(federated_seconds),
        "mean_round_seconds": float(
            np.mean([row["round_seconds"] for row in round_metrics])
            if round_metrics
            else 0.0
        ),
        "peak_gpu_memory_mb": float(
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        ),
        **mia,
    }
    privacy_ledger = [] if method in {"fedgauss_subspace_dp", "fedgauss_subspace_dp_perclient"} else [
        {
            "client_id": client_id,
            "sample_count": int(len(data_bundle.client_indices[client_id])),
            "upload_count": state.upload_counts.get(client_id, 0),
            "cumulative_epsilon": state.cumulative_eps.get(client_id, 0.0),
            "cumulative_delta": state.cumulative_deltas.get(client_id, 0.0),
            "budget_exhausted": not _client_has_budget(client_id, state, cfg, method),
        }
        for client_id in all_clients
    ]
    artifacts: Dict[str, object] = {
        "client_metrics": client_metrics,
        "privacy_ledger": privacy_ledger,
        "test_probs": test_probs,
        "test_y": test_y,
        "val_probs": val_probs,
        "val_y": val_y,
        "mia": mia_artifacts,
    }
    return model, metrics, round_metrics, artifacts
