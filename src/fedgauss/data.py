from __future__ import annotations

import pickle
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import TensorDataset


@dataclass
class DataBundle:
    pretrain: TensorDataset | None
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    client_indices: Dict[int, np.ndarray]
    input_dim: int
    input_shape: Tuple[int, ...]
    num_classes: int
    class_names: List[str]
    data_kind: str
    unseen: TensorDataset | None = None


def _read_csv(path: str | Path, max_rows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, nrows=max_rows)


def _encode_labels(
    y_train_raw: np.ndarray,
    y_test_raw: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray | None, List[str]]:
    train_text = np.asarray([str(value).strip() for value in y_train_raw])
    test_text = (
        np.asarray([str(value).strip() for value in y_test_raw])
        if y_test_raw is not None
        else None
    )
    all_labels = set(train_text.tolist())
    if test_text is not None:
        all_labels.update(test_text.tolist())

    uppercase = {label.upper(): label for label in all_labels}
    if set(uppercase) == {"BENIGN", "ATTACK"}:
        mapping = {uppercase["BENIGN"]: 0, uppercase["ATTACK"]: 1}
        train_encoded = np.asarray([mapping[value] for value in train_text], dtype=np.int64)
        test_encoded = (
            np.asarray([mapping[value] for value in test_text], dtype=np.int64)
            if test_text is not None
            else None
        )
        return train_encoded, test_encoded, ["BENIGN", "ATTACK"]

    encoder = LabelEncoder()
    train_encoded = encoder.fit_transform(train_text)
    test_encoded = encoder.transform(test_text) if test_text is not None else None
    return train_encoded, test_encoded, list(encoder.classes_)


def _prepare_frame(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    label_col: str,
    drop_columns: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    if label_col not in train_df.columns:
        raise ValueError(f"label_col={label_col!r} not found in train CSV columns")

    if test_df is not None and label_col not in test_df.columns:
        raise ValueError(f"label_col={label_col!r} not found in test CSV columns")

    drop_existing = [c for c in drop_columns if c in train_df.columns]
    train_df = train_df.drop(columns=drop_existing)
    if test_df is not None:
        test_df = test_df.drop(columns=[c for c in drop_columns if c in test_df.columns])

    y_train_raw = train_df[label_col].astype(str).values
    x_train_df = train_df.drop(columns=[label_col])

    if test_df is None:
        x_all_df = x_train_df
        y_all_raw = y_train_raw
        x_all_df = pd.get_dummies(x_all_df, dummy_na=True)
        x_all_df = x_all_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y_all, _unused, class_names = _encode_labels(y_all_raw)
        return x_all_df.values.astype(np.float32), y_all, None, None, class_names

    y_test_raw = test_df[label_col].astype(str).values
    x_test_df = test_df.drop(columns=[label_col])
    if list(x_train_df.columns) != list(x_test_df.columns):
        raise ValueError("Train and test feature columns do not match.")

    all_numeric = all(
        pd.api.types.is_numeric_dtype(x_train_df[column])
        and pd.api.types.is_numeric_dtype(x_test_df[column])
        for column in x_train_df.columns
    )
    if all_numeric:
        x_train = x_train_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        x_test = x_test_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    else:
        combined = pd.concat([x_train_df, x_test_df], axis=0, ignore_index=True)
        combined = pd.get_dummies(combined, dummy_na=True)
        combined = combined.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        x_train = combined.iloc[: len(x_train_df)].values.astype(np.float32)
        x_test = combined.iloc[len(x_train_df) :].values.astype(np.float32)

    y_train, y_test, class_names = _encode_labels(y_train_raw, y_test_raw)
    return x_train, y_train, x_test, y_test, class_names


def _make_synthetic(cfg: dict, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    x, y = make_classification(
        n_samples=int(cfg.get("n_samples", 3000)),
        n_features=int(cfg.get("n_features", 30)),
        n_informative=max(4, int(cfg.get("n_features", 30)) // 2),
        n_redundant=4,
        n_classes=int(cfg.get("n_classes", 4)),
        random_state=seed,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        x.astype(np.float32),
        y.astype(np.int64),
        test_size=float(cfg.get("test_size", 0.2)),
        random_state=seed,
        stratify=y,
    )
    class_names = [str(i) for i in sorted(np.unique(y))]
    return x_train, y_train, x_test, y_test, class_names


def _read_idx(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid IDX file: {path}")
    magic, count = struct.unpack(">II", raw[:8])
    if magic == 2049:
        return np.frombuffer(raw, dtype=np.uint8, offset=8, count=count).copy()
    if magic == 2051:
        if len(raw) < 16:
            raise ValueError(f"Invalid IDX image file: {path}")
        rows, cols = struct.unpack(">II", raw[8:16])
        values = np.frombuffer(
            raw,
            dtype=np.uint8,
            offset=16,
            count=count * rows * cols,
        )
        return values.reshape(count, 1, rows, cols).copy()
    raise ValueError(f"Unsupported IDX magic={magic} in {path}")


def _load_mnist(root: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    x_train = _read_idx(root / "train-images.idx3-ubyte")
    y_train = _read_idx(root / "train-labels.idx1-ubyte")
    x_test = _read_idx(root / "t10k-images.idx3-ubyte")
    y_test = _read_idx(root / "t10k-labels.idx1-ubyte")
    return x_train, y_train, x_test, y_test, [str(i) for i in range(10)]


def _read_pickle(path: Path) -> dict:
    with open(path, "rb") as handle:
        return pickle.load(handle, encoding="bytes")


def _load_cifar10(root: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    train_batches = [_read_pickle(root / f"data_batch_{idx}") for idx in range(1, 6)]
    train_data = np.concatenate([batch[b"data"] for batch in train_batches], axis=0)
    train_labels = np.concatenate(
        [np.asarray(batch[b"labels"], dtype=np.int64) for batch in train_batches],
        axis=0,
    )
    test_batch = _read_pickle(root / "test_batch")
    meta = _read_pickle(root / "batches.meta")
    class_names = [name.decode("utf-8") for name in meta[b"label_names"]]
    return (
        train_data.reshape(-1, 3, 32, 32),
        train_labels,
        test_batch[b"data"].reshape(-1, 3, 32, 32),
        np.asarray(test_batch[b"labels"], dtype=np.int64),
        class_names,
    )


def _load_cifar100(root: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    train_batch = _read_pickle(root / "train")
    test_batch = _read_pickle(root / "test")
    meta = _read_pickle(root / "meta")
    class_names = [name.decode("utf-8") for name in meta[b"fine_label_names"]]
    return (
        train_batch[b"data"].reshape(-1, 3, 32, 32),
        np.asarray(train_batch[b"fine_labels"], dtype=np.int64),
        test_batch[b"data"].reshape(-1, 3, 32, 32),
        np.asarray(test_batch[b"fine_labels"], dtype=np.int64),
        class_names,
    )


def _stratified_limit(
    x: np.ndarray,
    y: np.ndarray,
    max_rows: int | None,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    if max_rows is None or max_rows >= len(y):
        return x, y
    selected, _unused = train_test_split(
        np.arange(len(y)),
        train_size=int(max_rows),
        random_state=seed,
        stratify=y,
    )
    return x[selected], y[selected]


def _load_image_data(
    cfg: dict,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    dataset = str(cfg["dataset"]).lower()
    root = Path(cfg["root"])
    if dataset == "mnist":
        loaded = _load_mnist(root)
    elif dataset == "cifar10":
        loaded = _load_cifar10(root)
    elif dataset == "cifar100":
        loaded = _load_cifar100(root)
    else:
        raise ValueError(f"Unsupported image dataset: {dataset}")

    x_train, y_train, x_test, y_test, class_names = loaded
    x_train, y_train = _stratified_limit(
        x_train,
        y_train,
        cfg.get("max_train_rows"),
        seed,
    )
    x_test, y_test = _stratified_limit(
        x_test,
        y_test,
        cfg.get("max_test_rows"),
        seed + 1,
    )
    return x_train, y_train, x_test, y_test, class_names


def _partition_label_skew(
    y: np.ndarray,
    num_clients: int,
    alpha: float,
    min_client_samples: int,
    seed: int,
) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    client_indices = {i: [] for i in range(num_clients)}
    classes = np.unique(y)
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        props = rng.dirichlet(np.full(num_clients, alpha))
        cuts = (np.cumsum(props) * len(cls_idx)).astype(int)[:-1]
        splits = np.split(cls_idx, cuts)
        for i, split in enumerate(splits):
            client_indices[i].extend(split.tolist())

    all_idx = np.arange(len(y))
    for i in range(num_clients):
        if len(client_indices[i]) < min_client_samples:
            extra = rng.choice(all_idx, size=min_client_samples - len(client_indices[i]), replace=True)
            client_indices[i].extend(extra.tolist())
        rng.shuffle(client_indices[i])
    return {i: np.array(v, dtype=np.int64) for i, v in client_indices.items()}


def _partition_equal_size_label_skew(
    y: np.ndarray,
    num_clients: int,
    alpha: float,
    min_client_samples: int,
    seed: int,
) -> Dict[int, np.ndarray]:
    """Dirichlet label skew with disjoint, near-equal client capacities."""
    if len(y) // num_clients < min_client_samples:
        raise ValueError("Too many equal-size clients for federated.min_client_samples")
    rng = np.random.default_rng(seed)
    capacities = np.full(num_clients, len(y) // num_clients, dtype=np.int64)
    capacities[: len(y) % num_clients] += 1
    remaining = capacities.copy()
    client_indices = {client_id: [] for client_id in range(num_clients)}
    classes = np.unique(y)
    preferences = {
        cls: rng.dirichlet(np.full(num_clients, alpha)) for cls in classes
    }
    for cls in classes:
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        for sample_idx in cls_idx:
            available = remaining > 0
            probs = preferences[cls] * available
            if probs.sum() <= 0:
                probs = available.astype(np.float64)
            probs /= probs.sum()
            client_id = int(rng.choice(num_clients, p=probs))
            client_indices[client_id].append(int(sample_idx))
            remaining[client_id] -= 1
    if np.any(remaining != 0):
        raise RuntimeError("Equal-size partition did not fill all client capacities")
    for values in client_indices.values():
        rng.shuffle(values)
    return {
        client_id: np.asarray(values, dtype=np.int64)
        for client_id, values in client_indices.items()
    }


def load_data(cfg: dict, seed: int, min_client_samples: int) -> DataBundle:
    data_cfg = cfg["data"]
    split_seed = int(data_cfg.get("split_seed", seed))
    data_kind = str(data_cfg.get("type", "tabular")).lower()
    if data_kind == "image":
        x_train, y_train, x_test, y_test, class_names = _load_image_data(data_cfg, split_seed)
    elif data_cfg.get("synthetic", False):
        x_train, y_train, x_test, y_test, class_names = _make_synthetic(data_cfg, split_seed)
    else:
        train_path = Path(data_cfg["train_csv"])
        test_path = Path(data_cfg["test_csv"]) if data_cfg.get("test_csv") else None
        # Read the complete label distribution first. The post-encoding
        # _stratified_limit below applies deterministic class-preserving caps.
        # Using pandas nrows here can silently select a single class when a CSV
        # is ordered by label (as is the case for some UNSW-NB15 exports).
        train_df = _read_csv(train_path)
        test_df = _read_csv(test_path) if test_path else None
        x_train, y_train, x_test, y_test, class_names = _prepare_frame(
            train_df,
            test_df,
            data_cfg["label_col"],
            data_cfg.get("drop_columns", []),
        )
        # Leave-one-attack-type-out (used only when the key is present): the
        # encoder is fitted on the full frame first, so the one-hot space (and
        # therefore the pretrained backbone) is identical to the main protocol;
        # only the rows are then filtered.
        hold = data_cfg.get("holdout_attack_type")
        if hold:
            tr_types = _read_csv(train_path)["attack_cat"].astype(str).values
            te_types = _read_csv(test_path)["attack_cat"].astype(str).values
            if len(tr_types) != len(y_train) or len(te_types) != len(y_test):
                raise ValueError("holdout_attack_type needs 1:1 row alignment with the CSV")
            keep_tr = tr_types != str(hold)
            x_train, y_train = x_train[keep_tr], y_train[keep_tr]
            pos = te_types == str(hold)
            npos = int(pos.sum())
            neg_idx = np.flatnonzero((~pos) & (y_test == 0))
            rng = np.random.default_rng(split_seed)
            pick = rng.choice(neg_idx, size=min(npos, len(neg_idx)), replace=False)
            sel = pos.copy()
            sel[pick] = True
            x_test, y_test = x_test[sel], y_test[sel]
        if x_test is None:
            x_train, x_test, y_train, y_test = train_test_split(
                x_train,
                y_train,
                test_size=float(data_cfg.get("test_size", 0.2)),
                random_state=split_seed,
                stratify=y_train,
            )

    x_train, y_train = _stratified_limit(
        x_train, y_train, data_cfg.get("max_train_rows"), split_seed
    )
    x_test, y_test = _stratified_limit(
        x_test, y_test, data_cfg.get("max_test_rows"), split_seed + 1
    )

    pretrain_fraction = float(data_cfg.get("pretrain_fraction", 0.0))
    x_pretrain = None
    y_pretrain = None
    if pretrain_fraction > 0.0:
        if not 0.0 < pretrain_fraction < 1.0:
            raise ValueError("data.pretrain_fraction must be between 0 and 1.")
        x_train, x_pretrain, y_train, y_pretrain = train_test_split(
            x_train,
            y_train,
            test_size=pretrain_fraction,
            random_state=split_seed + 101,
            stratify=y_train,
        )

    x_train, x_val, y_train, y_val = train_test_split(
        x_train,
        y_train,
        test_size=float(data_cfg.get("val_size", 0.1)),
        random_state=split_seed,
        stratify=y_train,
    )

    if data_kind == "image":
        x_train = x_train.astype(np.float32) / 255.0
        x_val = x_val.astype(np.float32) / 255.0
        x_test = x_test.astype(np.float32) / 255.0
        if x_pretrain is not None:
            x_pretrain = x_pretrain.astype(np.float32) / 255.0
        stats_source = x_pretrain if x_pretrain is not None else x_train
        channel_mean = stats_source.mean(axis=(0, 2, 3), keepdims=True)
        channel_std = stats_source.std(axis=(0, 2, 3), keepdims=True)
        channel_std = np.maximum(channel_std, 1e-6)
        x_train = ((x_train - channel_mean) / channel_std).astype(np.float32)
        x_val = ((x_val - channel_mean) / channel_std).astype(np.float32)
        x_test = ((x_test - channel_mean) / channel_std).astype(np.float32)
        if x_pretrain is not None:
            x_pretrain = ((x_pretrain - channel_mean) / channel_std).astype(np.float32)
    else:
        scaler = StandardScaler()
        scaler.fit(x_pretrain if x_pretrain is not None else x_train)
        x_train = scaler.transform(x_train).astype(np.float32)
        x_val = scaler.transform(x_val).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        if x_pretrain is not None:
            x_pretrain = scaler.transform(x_pretrain).astype(np.float32)

    partition_fn = (
        _partition_equal_size_label_skew
        if bool(data_cfg.get("equal_client_sizes", False))
        else _partition_label_skew
    )
    client_indices = partition_fn(
        y_train,
        int(data_cfg["num_clients"]),
        float(data_cfg.get("dirichlet_alpha", 0.5)),
        min_client_samples,
        seed,
    )

    def ds(x: np.ndarray, y: np.ndarray) -> TensorDataset:
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)))

    # Held-out sites: clients that never participate in federated training.
    # Their local data is used only for the unseen-site evaluation, so that the
    # reported number measures generalisation to sites outside the federation.
    unseen_ds = None
    unseen_sites = int(data_cfg.get("unseen_sites", 0))
    if unseen_sites > 0:
        if isinstance(client_indices, dict):
            keys = sorted(client_indices)
            mode = str(data_cfg.get("unseen_select", "tail"))
            if mode == "attack_skew":
                # Held-out sites are those with the highest attack ratio, so the
                # held-out site is distributionally shifted, not just unseen.
                ratio = {k: float(y_train[client_indices[k]].mean()) for k in keys}
                keys = sorted(keys, key=lambda k: ratio[k], reverse=True)
            held_keys = keys[-unseen_sites:] if mode == "tail" else keys[:unseen_sites]
            kept_keys = [k for k in keys if k not in held_keys]
            held_idx = np.concatenate([client_indices[k] for k in held_keys]) if held_keys else np.array([], dtype=int)
            kept = {k: client_indices[k] for k in kept_keys}
            fed_idx = np.concatenate(list(kept.values()))
            client_indices = kept
        else:
            held = client_indices[-unseen_sites:]
            held_idx = np.concatenate(held) if held else np.array([], dtype=int)
            client_indices = client_indices[:-unseen_sites]
            fed_idx = np.concatenate(client_indices)
        unseen_ds = ds(x_train[held_idx], y_train[held_idx])
        # Keep the membership-inference train pool honest: only rows of federated
        # clients belong to the training set. Client indices are remapped onto the
        # reduced training tensor.
        remap = np.full(len(x_train), -1, dtype=np.int64)
        remap[fed_idx] = np.arange(len(fed_idx), dtype=np.int64)
        if isinstance(client_indices, dict):
            client_indices = {k: remap[v] for k, v in client_indices.items()}
        else:
            client_indices = [remap[v] for v in client_indices]
        x_train_fed, y_train_fed = x_train[fed_idx], y_train[fed_idx]
    else:
        x_train_fed, y_train_fed = x_train, y_train

    return DataBundle(
        pretrain=ds(x_pretrain, y_pretrain) if x_pretrain is not None and y_pretrain is not None else None,
        train=ds(x_train_fed, y_train_fed),
        val=ds(x_val, y_val),
        test=ds(x_test, y_test),
        client_indices=client_indices,
        input_dim=int(np.prod(x_train.shape[1:])),
        input_shape=tuple(int(value) for value in x_train.shape[1:]),
        num_classes=len(class_names),
        class_names=class_names,
        data_kind=data_kind,
        unseen=unseen_ds,
    )
