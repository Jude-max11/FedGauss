from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import torch


DeltaDict = OrderedDict[str, torch.Tensor]


def gaussian_noise_std(sensitivity: float, epsilon: float, delta: float) -> float:
    """zCDP-calibrated Gaussian standard deviation for (epsilon, delta)-DP."""
    if sensitivity < 0 or epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("invalid Gaussian mechanism parameters")
    log_inv_delta = float(np.log(1.0 / delta))
    sqrt_rho = float(np.sqrt(log_inv_delta + epsilon) - np.sqrt(log_inv_delta))
    rho = sqrt_rho * sqrt_rho
    return float(sensitivity) / float(np.sqrt(2.0 * rho))


def composed_gaussian_noise_std(
    sensitivity: float,
    epsilon_total: float,
    delta_total: float,
    releases: int,
) -> float:
    """Equal per-release noise under joint zCDP composition."""
    if releases <= 0:
        raise ValueError("releases must be positive")
    log_inv_delta = float(np.log(1.0 / delta_total))
    sqrt_rho_total = float(
        np.sqrt(log_inv_delta + epsilon_total) - np.sqrt(log_inv_delta)
    )
    rho_per_release = (sqrt_rho_total * sqrt_rho_total) / int(releases)
    return float(sensitivity) / float(np.sqrt(2.0 * rho_per_release))


@dataclass(frozen=True)
class SubspaceDPAudit:
    ambient_dim: int
    subspace_dim: int
    participating_clients: int
    clip_norm: float
    max_weight: float
    sensitivity: float
    noise_std: float
    epsilon: float
    delta: float


class SharedUpdateSubspace:
    """A public, data-independent orthonormal subspace for model updates.

    The basis is generated solely from the model shape and a public seed.  It
    therefore consumes no privacy budget and is identical for every client.
    This dense implementation targets small-scale experiments; a structured
    projection can replace it later without changing the DP API.
    """

    def __init__(self, template: Mapping[str, torch.Tensor], dimension: int, seed: int = 0):
        self.keys = tuple(template.keys())
        self.shapes = tuple(template[key].shape for key in self.keys)
        self.numels = tuple(template[key].numel() for key in self.keys)
        self.dtypes = tuple(template[key].dtype for key in self.keys)
        self.devices = tuple(template[key].device for key in self.keys)
        self.ambient_dim = int(sum(self.numels))
        if dimension <= 0 or dimension > self.ambient_dim:
            raise ValueError(f"dimension must be in [1, {self.ambient_dim}], got {dimension}")
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        gaussian = torch.randn(self.ambient_dim, int(dimension), generator=generator, dtype=torch.float64)
        self.basis = torch.linalg.qr(gaussian, mode="reduced").Q.to(torch.float32)

    @classmethod
    def from_updates(
        cls,
        template: Mapping[str, torch.Tensor],
        updates: Sequence[Mapping[str, torch.Tensor]],
        dimension: int,
        seed: int = 0,
    ) -> "SharedUpdateSubspace":
        """Build a shared basis from updates computed only on public data.

        Leading right-singular vectors capture the public update span. Random
        orthogonal completion keeps the requested dimension when fewer public
        shards than dimensions are available.
        """
        if not updates:
            raise ValueError("at least one public update is required")
        result = cls(template, dimension=dimension, seed=seed)
        vectors = torch.stack([result._flatten(update) for update in updates])
        # Do not center update vectors: their shared mean direction is the
        # public proxy's principal optimization direction. Centering removes
        # precisely that direction and retains only between-shard variation.
        _u, singular_values, vh = torch.linalg.svd(vectors, full_matrices=False)
        numerical_rank = int((singular_values > 1e-10).sum().item())
        learned_dim = min(dimension, numerical_rank)
        if learned_dim == 0:
            return result
        learned = vh[:learned_dim].T.float()
        if learned_dim == dimension:
            result.basis = learned
            return result
        random_completion = result.basis - learned @ (learned.T @ result.basis)
        completion = torch.linalg.qr(random_completion, mode="reduced").Q[:, : dimension - learned_dim]
        result.basis = torch.cat([learned, completion], dim=1)
        return result

    @property
    def dimension(self) -> int:
        return int(self.basis.shape[1])

    def _flatten(self, update: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if tuple(update.keys()) != self.keys:
            raise ValueError("update keys/order do not match the shared-subspace template")
        return torch.cat([update[key].detach().reshape(-1).cpu().float() for key in self.keys])

    def encode(self, update: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.basis.T @ self._flatten(update)

    def decode(self, coefficients: torch.Tensor) -> DeltaDict:
        if coefficients.numel() != self.dimension:
            raise ValueError(f"expected {self.dimension} coefficients, got {coefficients.numel()}")
        flat = self.basis @ coefficients.detach().reshape(-1).cpu().float()
        out: DeltaDict = OrderedDict()
        offset = 0
        for key, shape, numel, dtype, device in zip(
            self.keys, self.shapes, self.numels, self.dtypes, self.devices
        ):
            out[key] = flat[offset : offset + numel].reshape(shape).to(device=device, dtype=dtype)
            offset += numel
        return out


class LayerwiseSharedUpdateSubspace:
    """Direct sum of independently learned public subspaces per tensor.

    A global SVD can spend nearly all dimensions on the largest hidden layer.
    Layerwise allocation guarantees capacity for LoRA layers and the classifier
    head, which avoids the single-class collapse seen with a global basis.
    """

    def __init__(
        self,
        template: Mapping[str, torch.Tensor],
        bases: Mapping[str, torch.Tensor],
    ):
        self.keys = tuple(template.keys())
        self.shapes = tuple(template[key].shape for key in self.keys)
        self.dtypes = tuple(template[key].dtype for key in self.keys)
        self.devices = tuple(template[key].device for key in self.keys)
        self.bases = OrderedDict((key, bases[key].detach().cpu().float()) for key in self.keys)
        self.ambient_dim = int(sum(template[key].numel() for key in self.keys))

    @classmethod
    def from_updates(
        cls,
        template: Mapping[str, torch.Tensor],
        updates: Sequence[Mapping[str, torch.Tensor]],
        dimension_per_tensor: int,
        seed: int = 0,
    ) -> "LayerwiseSharedUpdateSubspace":
        if not updates:
            raise ValueError("at least one public update is required")
        if dimension_per_tensor <= 0:
            raise ValueError("dimension_per_tensor must be positive")
        bases: DeltaDict = OrderedDict()
        for index, (key, value) in enumerate(template.items()):
            ambient = value.numel()
            dimension = min(int(dimension_per_tensor), ambient)
            vectors = torch.stack(
                [update[key].detach().reshape(-1).cpu().float() for update in updates]
            )
            _u, singular_values, vh = torch.linalg.svd(vectors, full_matrices=False)
            numerical_rank = int((singular_values > 1e-10).sum().item())
            learned_dim = min(dimension, numerical_rank)
            learned = vh[:learned_dim].T.float()
            if learned_dim == dimension:
                bases[key] = learned
                continue
            generator = torch.Generator(device="cpu").manual_seed(int(seed) + 104729 * index)
            random = torch.randn(ambient, dimension, generator=generator, dtype=torch.float32)
            if learned_dim:
                random = random - learned @ (learned.T @ random)
            completion = torch.linalg.qr(random, mode="reduced").Q[:, : dimension - learned_dim]
            bases[key] = torch.cat([learned, completion], dim=1) if learned_dim else completion
        return cls(template, bases)

    @property
    def dimension(self) -> int:
        return int(sum(basis.shape[1] for basis in self.bases.values()))

    def encode(self, update: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if tuple(update.keys()) != self.keys:
            raise ValueError("update keys/order do not match the layerwise template")
        return torch.cat(
            [
                self.bases[key].T @ update[key].detach().reshape(-1).cpu().float()
                for key in self.keys
            ]
        )

    def decode(self, coefficients: torch.Tensor) -> DeltaDict:
        coefficients = coefficients.detach().reshape(-1).cpu().float()
        if coefficients.numel() != self.dimension:
            raise ValueError(f"expected {self.dimension} coefficients, got {coefficients.numel()}")
        out: DeltaDict = OrderedDict()
        offset = 0
        for key, shape, dtype, device in zip(self.keys, self.shapes, self.dtypes, self.devices):
            basis = self.bases[key]
            width = basis.shape[1]
            out[key] = (basis @ coefficients[offset : offset + width]).reshape(shape).to(
                device=device, dtype=dtype
            )
            offset += width
        return out


def aggregate_subspace_dp(
    updates: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    subspace: SharedUpdateSubspace,
    *,
    clip_norm: float,
    epsilon: float,
    delta: float,
    generator: torch.Generator | None = None,
    noise_std: float | None = None,
) -> tuple[DeltaDict, SubspaceDPAudit]:
    """Clip projected client updates, aggregate, and perturb exactly once.

    Replacement adjacency is used.  For normalized non-negative weights, the
    L2 sensitivity is ``2 * clip_norm * max(weights)``.  DP noise is added in
    the shared coefficient space after aggregation.  ``noise_std`` overrides
    the single-release calibration; callers use it to implement tight zCDP
    composition across rounds at the same total budget.
    """

    if not updates:
        raise ValueError("at least one client update is required")
    if len(updates) != len(weights):
        raise ValueError("updates and weights must have the same length")
    if clip_norm <= 0 or epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("clip_norm and epsilon must be positive and delta must be in (0, 1)")
    normalized = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(normalized)) or np.any(normalized < 0) or normalized.sum() <= 0:
        raise ValueError("weights must be finite, non-negative, and have positive sum")
    normalized /= normalized.sum()

    clipped = []
    for update in updates:
        coefficients = subspace.encode(update)
        scale = min(1.0, float(clip_norm) / (float(torch.linalg.vector_norm(coefficients)) + 1e-12))
        clipped.append(coefficients * scale)
    aggregate = sum(float(weight) * value for weight, value in zip(normalized, clipped))
    max_weight = float(normalized.max())
    sensitivity = 2.0 * float(clip_norm) * max_weight
    # A Gaussian mechanism with std=sensitivity/sqrt(2*rho) is rho-zCDP,
    # which implies (rho + 2*sqrt(rho*log(1/delta)), delta)-DP. Solving
    # this expression for rho avoids the epsilon<=1 limitation of the
    # frequently quoted classical Gaussian calibration.
    effective_noise_std = (
        float(noise_std) if noise_std is not None else gaussian_noise_std(sensitivity, epsilon, delta)
    )
    noise = torch.randn(aggregate.shape, generator=generator, dtype=aggregate.dtype) * effective_noise_std
    result = subspace.decode(aggregate + noise)
    audit = SubspaceDPAudit(
        ambient_dim=subspace.ambient_dim,
        subspace_dim=subspace.dimension,
        participating_clients=len(updates),
        clip_norm=float(clip_norm),
        max_weight=max_weight,
        sensitivity=sensitivity,
        noise_std=effective_noise_std,
        epsilon=float(epsilon),
        delta=float(delta),
    )
    return result, audit


def per_client_subspace_dp(
    updates: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    subspace: SharedUpdateSubspace,
    *,
    clip_norm: float,
    epsilon: float,
    delta: float,
    generator: torch.Generator | None = None,
    noise_std: float | None = None,
) -> tuple[DeltaDict, SubspaceDPAudit]:
    """Sanitize every client upload independently in coefficient space.

    Each client's clipped coefficient vector is released with its own
    Gaussian noise under replacement adjacency, so the sensitivity of one
    release is ``clip_norm`` (no max-weight factor). The sanitized decoded
    updates are then averaged with the supplied normalized weights. Unlike
    ``aggregate_subspace_dp``, this protects each upload against a curious
    server that observes every client release.
    """
    if not updates:
        raise ValueError("at least one client update is required")
    if len(updates) != len(weights):
        raise ValueError("updates and weights must have the same length")
    if clip_norm <= 0 or epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("clip_norm and epsilon must be positive and delta must be in (0, 1)")
    normalized = np.asarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(normalized)) or np.any(normalized < 0) or normalized.sum() <= 0:
        raise ValueError("weights must be finite, non-negative, and have positive sum")
    normalized /= normalized.sum()

    sensitivity = float(clip_norm)
    effective_noise_std = (
        float(noise_std) if noise_std is not None else gaussian_noise_std(sensitivity, epsilon, delta)
    )
    sanitized = []
    for update in updates:
        coefficients = subspace.encode(update)
        scale = min(1.0, float(clip_norm) / (float(torch.linalg.vector_norm(coefficients)) + 1e-12))
        clipped = coefficients * scale
        noise = torch.randn(clipped.shape, generator=generator, dtype=clipped.dtype) * effective_noise_std
        sanitized.append(subspace.decode(clipped + noise))
    aggregate = OrderedDict(
        (key, sum(float(weight) * value[key] for weight, value in zip(normalized, sanitized)))
        for key in sanitized[0]
    )
    audit = SubspaceDPAudit(
        ambient_dim=subspace.ambient_dim,
        subspace_dim=subspace.dimension,
        participating_clients=len(updates),
        clip_norm=float(clip_norm),
        max_weight=float(normalized.max()),
        sensitivity=sensitivity,
        noise_std=effective_noise_std,
        epsilon=float(epsilon),
        delta=float(delta),
    )
    return aggregate, audit


def aggregate_subspace(
    updates: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float],
    subspace: SharedUpdateSubspace,
    *,
    clip_norm: float | None = None,
) -> DeltaDict:
    """Non-private diagnostic aggregation in exactly the same shared basis."""
    if not updates or len(updates) != len(weights):
        raise ValueError("non-empty updates and matching weights are required")
    normalized = np.asarray(weights, dtype=np.float64)
    if np.any(normalized < 0) or not np.all(np.isfinite(normalized)) or normalized.sum() <= 0:
        raise ValueError("weights must be finite, non-negative, and have positive sum")
    normalized /= normalized.sum()
    coefficients = []
    for update in updates:
        value = subspace.encode(update)
        if clip_norm is not None:
            if clip_norm <= 0:
                raise ValueError("clip_norm must be positive")
            scale = min(1.0, float(clip_norm) / (float(torch.linalg.vector_norm(value)) + 1e-12))
            value = value * scale
        coefficients.append(value)
    aggregate = sum(float(weight) * value for weight, value in zip(normalized, coefficients))
    return subspace.decode(aggregate)
