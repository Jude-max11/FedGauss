from __future__ import annotations

import torch
import torch.nn.functional as F


def augment_images(x: torch.Tensor, cfg: dict) -> torch.Tensor:
    if x.ndim != 4:
        return x
    augmentation = cfg.get("data", {}).get("augmentation", {})
    padding = int(augmentation.get("random_crop_padding", 0))
    horizontal_flip = bool(augmentation.get("horizontal_flip", False))

    if padding > 0:
        height, width = x.shape[-2:]
        padded = F.pad(x, (padding, padding, padding, padding), mode="reflect")
        offsets_y = torch.randint(0, 2 * padding + 1, (len(x),), device=x.device)
        offsets_x = torch.randint(0, 2 * padding + 1, (len(x),), device=x.device)
        x = torch.stack(
            [
                padded[idx, :, y : y + height, x_offset : x_offset + width]
                for idx, (y, x_offset) in enumerate(zip(offsets_y.tolist(), offsets_x.tolist()))
            ]
        )

    if horizontal_flip:
        flip_mask = torch.rand(len(x), device=x.device) < 0.5
        if flip_mask.any():
            x = x.clone()
            x[flip_mask] = torch.flip(x[flip_mask], dims=[3])
    return x
