"""Unit tests for the coefficient-space release and its calibration."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pytest
import torch

from fedgauss.subspace_dp import (
    SharedUpdateSubspace,
    aggregate_subspace_dp,
    composed_gaussian_noise_std,
    gaussian_noise_std,
    per_client_subspace_dp,
)


def _template() -> "OrderedDict[str, torch.Tensor]":
    generator = torch.Generator().manual_seed(0)
    return OrderedDict(
        [
            ("a", torch.randn(6, 4, generator=generator)),
            ("b", torch.randn(3, generator=generator)),
        ]
    )


def test_gaussian_noise_std_monotone() -> None:
    low = gaussian_noise_std(0.1, 2.0, 1e-5)
    high = gaussian_noise_std(0.1, 8.0, 1e-5)
    assert high < low
    assert gaussian_noise_std(0.2, 8.0, 1e-5) > high
    with pytest.raises(ValueError):
        gaussian_noise_std(0.1, 0.0, 1e-5)


def test_composed_noise_grows_with_releases() -> None:
    one = composed_gaussian_noise_std(0.1, 8.0, 1e-5, 1)
    four = composed_gaussian_noise_std(0.1, 8.0, 1e-5, 4)
    assert four == pytest.approx(2.0 * one, rel=1e-6)


def test_subspace_roundtrip_is_a_contraction() -> None:
    template = _template()
    subspace = SharedUpdateSubspace(template, dimension=8, seed=1)
    update = OrderedDict((key, torch.ones_like(value)) for key, value in template.items())
    coefficients = subspace.encode(update)
    assert coefficients.shape == (subspace.dimension,)
    restored = subspace.decode(coefficients)
    for key, value in restored.items():
        assert value.shape == template[key].shape
    norm_in = float(torch.sqrt(sum(value.pow(2).sum() for value in update.values())))
    norm_out = float(torch.sqrt(sum(value.pow(2).sum() for value in restored.values())))
    assert norm_out <= norm_in + 1e-5


def test_aggregate_sensitivity_uses_replacement_adjacency() -> None:
    template = _template()
    subspace = SharedUpdateSubspace(template, dimension=8, seed=2)
    updates = [OrderedDict((k, torch.ones_like(v)) for k, v in template.items()) for _ in range(3)]
    _, audit = aggregate_subspace_dp(
        updates,
        [1 / 3, 1 / 3, 1 / 3],
        subspace,
        clip_norm=0.05,
        epsilon=1.0,
        delta=1e-5,
        noise_std=0.0,
    )
    assert audit.sensitivity == pytest.approx(2 * 0.05 / 3)
    assert audit.subspace_dim == 8
    assert audit.participating_clients == 3


def test_per_client_sensitivity_matches_one_release() -> None:
    template = _template()
    subspace = SharedUpdateSubspace(template, dimension=8, seed=3)
    updates = [OrderedDict((k, torch.ones_like(v)) for k, v in template.items()) for _ in range(2)]
    _, audit = per_client_subspace_dp(
        updates,
        [0.5, 0.5],
        subspace,
        clip_norm=0.05,
        epsilon=1.0,
        delta=1e-5,
        noise_std=0.0,
    )
    assert audit.sensitivity == pytest.approx(0.05)
