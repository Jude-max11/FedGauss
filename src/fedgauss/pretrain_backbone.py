from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset

from .augmentation import augment_images
from .data import load_data
from .metrics import classification_metrics, predict_proba
from .model import build_model
from .utils import ensure_dir, get_device, load_yaml, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pretrain a public backbone before federated LoRA adaptation."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg["run"]["seed"])
    set_seed(seed)
    device = get_device(cfg["run"].get("device", "auto"))
    data = load_data(
        cfg,
        seed,
        int(cfg["federated"].get("min_client_samples", 20)),
    )
    if data.pretrain is None:
        raise ValueError(
            "No public pretraining split is configured. Set data.pretrain_fraction > 0."
        )

    model = build_model(
        data.input_dim,
        data.num_classes,
        cfg["model"],
        input_shape=data.input_shape,
        load_pretrained=False,
    ).to(device)
    parameters = list(model.prepare_for_pretraining())
    pretrain_cfg = cfg.get("pretraining", {})
    if bool(pretrain_cfg.get("train_lora", False)):
        for layer in model.layers:
            layer.lora_a.requires_grad = True
            layer.lora_b.requires_grad = True
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    public_labels = data.pretrain.tensors[1].numpy()
    public_train_idx, public_val_idx = train_test_split(
        range(len(data.pretrain)),
        test_size=float(pretrain_cfg.get("val_size", 0.1)),
        random_state=int(pretrain_cfg.get("split_seed", cfg["data"].get("split_seed", seed))),
        stratify=public_labels,
    )
    public_train = Subset(data.pretrain, list(public_train_idx))
    public_val = Subset(data.pretrain, list(public_val_idx))
    loader = DataLoader(
        public_train,
        batch_size=int(pretrain_cfg.get("batch_size", 128)),
        shuffle=True,
        num_workers=int(pretrain_cfg.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(pretrain_cfg.get("lr", 1e-3)),
        weight_decay=float(pretrain_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(pretrain_cfg.get("epochs", 10))
    patience = int(pretrain_cfg.get("patience", epochs))
    class_weights = None
    if bool(pretrain_cfg.get("class_balanced_loss", False)):
        train_labels = public_labels[np.asarray(public_train_idx, dtype=np.int64)]
        counts = torch.bincount(
            torch.tensor(train_labels, dtype=torch.long), minlength=data.num_classes
        ).to(torch.float32)
        inverse = counts.sum() / torch.clamp(counts, min=1.0)
        class_weights = (inverse / inverse.mean()).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    history = []
    best_val = -1.0
    best_epoch = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            x = augment_images(x, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(y)
            total_examples += len(y)

        val_probs, val_y = predict_proba(model, public_val, device)
        val_metrics = classification_metrics(val_probs, val_y)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_examples, 1),
            "val_acc": val_metrics["acc"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(
            f"epoch={epoch} train_loss={row['train_loss']:.6f} "
            f"val_acc={row['val_acc']:.6f} val_macro_f1={row['val_macro_f1']:.6f}"
        )

        if row["val_macro_f1"] > best_val:
            best_val = row["val_macro_f1"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    checkpoint = Path(
        args.checkpoint
        or cfg["model"].get("pretrained_checkpoint", "")
        or f"checkpoints/{Path(args.config).stem}_backbone.pt"
    )
    ensure_dir(checkpoint.parent)
    torch.save(
        {
            "state_dict": best_state if best_state is not None else model.state_dict(),
            "config": args.config,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val,
            "input_shape": data.input_shape,
            "num_classes": data.num_classes,
        },
        checkpoint,
    )
    history_path = checkpoint.with_suffix(".csv")
    pd.DataFrame(history).to_csv(history_path, index=False)
    print(f"Saved checkpoint: {checkpoint}")
    print(f"Saved pretraining history: {history_path}")


if __name__ == "__main__":
    main()
