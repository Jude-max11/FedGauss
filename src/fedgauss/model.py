from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List

import torch
from torch import nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float,
                 train_lora_a: bool = True, train_lora_b: bool = True, train_base: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / max(rank, 1)

        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=bool(train_base))
        self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=bool(train_base))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

        self.lora_a = nn.Parameter(torch.empty(rank, in_features))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=5 ** 0.5)
        self.lora_a.requires_grad = bool(train_lora_a)
        self.lora_b.requires_grad = bool(train_lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        lora = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return base + lora

    def effective_delta(self) -> torch.Tensor:
        return (self.lora_b @ self.lora_a) * self.scale

    @torch.no_grad()
    def set_from_effective_delta(self, delta: torch.Tensor) -> None:
        u, s, vh = torch.linalg.svd(delta / self.scale, full_matrices=False)
        r = min(self.rank, s.numel())
        root = torch.sqrt(torch.clamp(s[:r], min=0))
        b = u[:, :r] * root.unsqueeze(0)
        a = root.unsqueeze(1) * vh[:r, :]
        self.lora_b.zero_()
        self.lora_a.zero_()
        self.lora_b[:, :r].copy_(b)
        self.lora_a[:r, :].copy_(a)


class TabularLoRAMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: List[int],
        lora_rank: int,
        lora_alpha: float,
        dropout: float,
        train_head: bool = True,
        train_head_bias: bool = False,
        train_lora_a: bool = True,
        train_lora_b: bool = True,
        train_base: bool = False,
    ):
        super().__init__()
        dims = [input_dim] + list(hidden_dims)
        self.layers = nn.ModuleList(
            [LoRALinear(dims[i], dims[i + 1], lora_rank, lora_alpha, train_lora_a, train_lora_b, train_base)
             for i in range(len(dims) - 1)]
        )
        self.train_base = bool(train_base)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(dims[-1], num_classes)
        self.train_head = train_head
        if not train_head:
            for p in self.head.parameters():
                p.requires_grad = False
            self.head.bias.requires_grad = bool(train_head_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = self.dropout(F.relu(layer(x)))
        return self.head(x)

    def adapter_deltas(self) -> OrderedDict[str, torch.Tensor]:
        deltas = OrderedDict((f"layers.{i}", layer.effective_delta().detach().clone()) for i, layer in enumerate(self.layers))
        if getattr(self, "train_base", False):
            deltas["base.weight"] = torch.cat([layer.weight.detach().reshape(-1) for layer in self.layers])
            deltas["base.bias"] = torch.cat([layer.bias.detach().reshape(-1) for layer in self.layers])
        if self.head.weight.requires_grad:
            deltas["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            deltas["head.bias"] = self.head.bias.detach().clone()
        return deltas

    def factor_deltas(self) -> OrderedDict[str, torch.Tensor]:
        factors = OrderedDict()
        for i, layer in enumerate(self.layers):
            if layer.lora_a.requires_grad:
                factors[f"layers.{i}.lora_a"] = layer.lora_a.detach().clone()
            if layer.lora_b.requires_grad:
                factors[f"layers.{i}.lora_b"] = layer.lora_b.detach().clone()
        if self.head.weight.requires_grad:
            factors["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            factors["head.bias"] = self.head.bias.detach().clone()
        return factors

    @torch.no_grad()
    def set_factor_deltas(self, factors: Dict[str, torch.Tensor]) -> None:
        for i, layer in enumerate(self.layers):
            if f"layers.{i}.lora_a" in factors:
                layer.lora_a.copy_(factors[f"layers.{i}.lora_a"].to(layer.lora_a.device))
            if f"layers.{i}.lora_b" in factors:
                layer.lora_b.copy_(factors[f"layers.{i}.lora_b"].to(layer.lora_b.device))
        if "head.weight" in factors:
            self.head.weight.copy_(factors["head.weight"].to(self.head.weight.device))
        if "head.bias" in factors:
            self.head.bias.copy_(factors["head.bias"].to(self.head.bias.device))

    @torch.no_grad()
    def set_adapter_deltas(self, deltas: Dict[str, torch.Tensor]) -> None:
        if "base.weight" in deltas:
            offset = 0
            for layer in self.layers:
                n = layer.weight.numel()
                layer.weight.copy_(deltas["base.weight"][offset:offset + n].reshape(layer.weight.shape).to(layer.weight.device))
                offset += n
            offset = 0
            for layer in self.layers:
                n = layer.bias.numel()
                layer.bias.copy_(deltas["base.bias"][offset:offset + n].reshape(layer.bias.shape).to(layer.bias.device))
                offset += n
        for i, layer in enumerate(self.layers):
            key = f"layers.{i}"
            if key in deltas:
                layer.set_from_effective_delta(deltas[key].to(layer.lora_a.device))
        if self.train_head:
            if "head.weight" in deltas:
                self.head.weight.copy_(deltas["head.weight"].to(self.head.weight.device))
            if "head.bias" in deltas:
                self.head.bias.copy_(deltas["head.bias"].to(self.head.bias.device))

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        for name, p in self.named_parameters():
            if p.requires_grad and ("lora_" in name or name.startswith("head.") or ".weight" in name or ".bias" in name):
                yield p

    def prepare_for_pretraining(self) -> Iterable[nn.Parameter]:
        for parameter in self.parameters():
            parameter.requires_grad = False
        for layer in self.layers:
            layer.weight.requires_grad = True
            layer.bias.requires_grad = True
        for parameter in self.head.parameters():
            parameter.requires_grad = True
        return (parameter for parameter in self.parameters() if parameter.requires_grad)


class ImageLoRACNN(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        conv_channels: List[int],
        adaptive_pool: int,
        hidden_dims: List[int],
        lora_rank: int,
        lora_alpha: float,
        dropout: float,
        train_head: bool = True,
        train_head_bias: bool = False,
        train_lora_a: bool = True,
    ):
        super().__init__()
        blocks: List[nn.Module] = []
        in_channels = input_channels
        for out_channels in conv_channels:
            blocks.extend(
                [
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                ]
            )
            in_channels = out_channels
        blocks.append(nn.AdaptiveAvgPool2d((adaptive_pool, adaptive_pool)))
        self.backbone = nn.Sequential(*blocks)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        feature_dim = in_channels * adaptive_pool * adaptive_pool
        dims = [feature_dim] + list(hidden_dims)
        self.layers = nn.ModuleList(
            [
                LoRALinear(dims[idx], dims[idx + 1], lora_rank, lora_alpha, train_lora_a)
                for idx in range(len(dims) - 1)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(dims[-1], num_classes)
        self.train_head = train_head
        if not train_head:
            for parameter in self.head.parameters():
                parameter.requires_grad = False
            self.head.bias.requires_grad = bool(train_head_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        for layer in self.layers:
            x = self.dropout(F.relu(layer(x)))
        return self.head(x)

    def adapter_deltas(self) -> OrderedDict[str, torch.Tensor]:
        deltas = OrderedDict(
            (f"layers.{idx}", layer.effective_delta().detach().clone())
            for idx, layer in enumerate(self.layers)
        )
        if self.head.weight.requires_grad:
            deltas["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            deltas["head.bias"] = self.head.bias.detach().clone()
        return deltas

    def factor_deltas(self) -> OrderedDict[str, torch.Tensor]:
        factors = OrderedDict()
        for idx, layer in enumerate(self.layers):
            if layer.lora_a.requires_grad:
                factors[f"layers.{idx}.lora_a"] = layer.lora_a.detach().clone()
            if layer.lora_b.requires_grad:
                factors[f"layers.{idx}.lora_b"] = layer.lora_b.detach().clone()
        if self.head.weight.requires_grad:
            factors["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            factors["head.bias"] = self.head.bias.detach().clone()
        return factors

    @torch.no_grad()
    def set_factor_deltas(self, factors: Dict[str, torch.Tensor]) -> None:
        for idx, layer in enumerate(self.layers):
            if f"layers.{idx}.lora_a" in factors:
                layer.lora_a.copy_(factors[f"layers.{idx}.lora_a"].to(layer.lora_a.device))
            if f"layers.{idx}.lora_b" in factors:
                layer.lora_b.copy_(factors[f"layers.{idx}.lora_b"].to(layer.lora_b.device))
        if "head.weight" in factors:
            self.head.weight.copy_(factors["head.weight"].to(self.head.weight.device))
        if "head.bias" in factors:
            self.head.bias.copy_(factors["head.bias"].to(self.head.bias.device))

    @torch.no_grad()
    def set_adapter_deltas(self, deltas: Dict[str, torch.Tensor]) -> None:
        for idx, layer in enumerate(self.layers):
            key = f"layers.{idx}"
            if key in deltas:
                layer.set_from_effective_delta(deltas[key].to(layer.lora_a.device))
        if self.train_head:
            if "head.weight" in deltas:
                self.head.weight.copy_(deltas["head.weight"].to(self.head.weight.device))
            if "head.bias" in deltas:
                self.head.bias.copy_(deltas["head.bias"].to(self.head.bias.device))

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        for name, parameter in self.named_parameters():
            if parameter.requires_grad and ("lora_" in name or name.startswith("head.")):
                yield parameter

    def prepare_for_pretraining(self) -> Iterable[nn.Parameter]:
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True
        for layer in self.layers:
            layer.weight.requires_grad = True
            layer.bias.requires_grad = True
        for parameter in self.head.parameters():
            parameter.requires_grad = True
        return (parameter for parameter in self.parameters() if parameter.requires_grad)


class TabularLoRACNN(nn.Module):
    """Frozen 1-D convolutional feature extractor with a LoRA-adapted dense stack."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        conv_channels: List[int],
        adaptive_pool: int,
        hidden_dims: List[int],
        lora_rank: int,
        lora_alpha: float,
        dropout: float,
        train_head: bool = True,
        train_head_bias: bool = False,
        train_lora_a: bool = True,
        train_lora_b: bool = True,
    ):
        super().__init__()
        blocks: List[nn.Module] = []
        in_channels = 1
        for out_channels in conv_channels:
            blocks.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(kernel_size=2),
                ]
            )
            in_channels = out_channels
        blocks.append(nn.AdaptiveAvgPool1d(adaptive_pool))
        self.backbone = nn.Sequential(*blocks)
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        feature_dim = in_channels * adaptive_pool
        dims = [feature_dim] + list(hidden_dims)
        self.layers = nn.ModuleList(
            [
                LoRALinear(dims[idx], dims[idx + 1], lora_rank, lora_alpha, train_lora_a, train_lora_b)
                for idx in range(len(dims) - 1)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(dims[-1], num_classes)
        self.train_head = train_head
        if not train_head:
            for parameter in self.head.parameters():
                parameter.requires_grad = False
            self.head.bias.requires_grad = bool(train_head_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.backbone(x)
        x = torch.flatten(x, 1)
        for layer in self.layers:
            x = self.dropout(F.relu(layer(x)))
        return self.head(x)

    def adapter_deltas(self) -> OrderedDict[str, torch.Tensor]:
        deltas = OrderedDict(
            (f"layers.{idx}", layer.effective_delta().detach().clone())
            for idx, layer in enumerate(self.layers)
        )
        if self.head.weight.requires_grad:
            deltas["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            deltas["head.bias"] = self.head.bias.detach().clone()
        return deltas

    def factor_deltas(self) -> OrderedDict[str, torch.Tensor]:
        factors = OrderedDict()
        for idx, layer in enumerate(self.layers):
            if layer.lora_a.requires_grad:
                factors[f"layers.{idx}.lora_a"] = layer.lora_a.detach().clone()
            if layer.lora_b.requires_grad:
                factors[f"layers.{idx}.lora_b"] = layer.lora_b.detach().clone()
        if self.head.weight.requires_grad:
            factors["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            factors["head.bias"] = self.head.bias.detach().clone()
        return factors

    @torch.no_grad()
    def set_factor_deltas(self, factors: Dict[str, torch.Tensor]) -> None:
        for idx, layer in enumerate(self.layers):
            if f"layers.{idx}.lora_a" in factors:
                layer.lora_a.copy_(factors[f"layers.{idx}.lora_a"].to(layer.lora_a.device))
            if f"layers.{idx}.lora_b" in factors:
                layer.lora_b.copy_(factors[f"layers.{idx}.lora_b"].to(layer.lora_b.device))
        if "head.weight" in factors:
            self.head.weight.copy_(factors["head.weight"].to(self.head.weight.device))
        if "head.bias" in factors:
            self.head.bias.copy_(factors["head.bias"].to(self.head.bias.device))

    @torch.no_grad()
    def set_adapter_deltas(self, deltas: Dict[str, torch.Tensor]) -> None:
        for idx, layer in enumerate(self.layers):
            key = f"layers.{idx}"
            if key in deltas:
                layer.set_from_effective_delta(deltas[key].to(layer.lora_a.device))
        if self.train_head:
            if "head.weight" in deltas:
                self.head.weight.copy_(deltas["head.weight"].to(self.head.weight.device))
            if "head.bias" in deltas:
                self.head.bias.copy_(deltas["head.bias"].to(self.head.bias.device))

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        for name, parameter in self.named_parameters():
            if parameter.requires_grad and ("lora_" in name or name.startswith("head.")):
                yield parameter

    def prepare_for_pretraining(self) -> Iterable[nn.Parameter]:
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True
        for layer in self.layers:
            layer.weight.requires_grad = True
            layer.bias.requires_grad = True
        for parameter in self.head.parameters():
            parameter.requires_grad = True
        return (parameter for parameter in self.parameters() if parameter.requires_grad)


class TabularLoRALSTM(nn.Module):
    """Frozen LSTM feature encoder with a LoRA-adapted dense stack."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        lstm_hidden: int,
        lstm_layers: int,
        hidden_dims: List[int],
        lora_rank: int,
        lora_alpha: float,
        dropout: float,
        train_head: bool = True,
        train_head_bias: bool = False,
        train_lora_a: bool = True,
        train_lora_b: bool = True,
    ):
        super().__init__()
        self.backbone = nn.LSTM(
            input_size=1,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
        )
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        dims = [lstm_hidden] + list(hidden_dims)
        self.layers = nn.ModuleList(
            [
                LoRALinear(dims[idx], dims[idx + 1], lora_rank, lora_alpha, train_lora_a, train_lora_b)
                for idx in range(len(dims) - 1)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(dims[-1], num_classes)
        self.train_head = train_head
        if not train_head:
            for parameter in self.head.parameters():
                parameter.requires_grad = False
            self.head.bias.requires_grad = bool(train_head_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        _, (h_n, _) = self.backbone(x)
        x = h_n[-1]
        for layer in self.layers:
            x = self.dropout(F.relu(layer(x)))
        return self.head(x)

    def adapter_deltas(self) -> OrderedDict[str, torch.Tensor]:
        deltas = OrderedDict(
            (f"layers.{idx}", layer.effective_delta().detach().clone())
            for idx, layer in enumerate(self.layers)
        )
        if self.head.weight.requires_grad:
            deltas["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            deltas["head.bias"] = self.head.bias.detach().clone()
        return deltas

    def factor_deltas(self) -> OrderedDict[str, torch.Tensor]:
        factors = OrderedDict()
        for idx, layer in enumerate(self.layers):
            if layer.lora_a.requires_grad:
                factors[f"layers.{idx}.lora_a"] = layer.lora_a.detach().clone()
            if layer.lora_b.requires_grad:
                factors[f"layers.{idx}.lora_b"] = layer.lora_b.detach().clone()
        if self.head.weight.requires_grad:
            factors["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            factors["head.bias"] = self.head.bias.detach().clone()
        return factors

    @torch.no_grad()
    def set_factor_deltas(self, factors: Dict[str, torch.Tensor]) -> None:
        for idx, layer in enumerate(self.layers):
            if f"layers.{idx}.lora_a" in factors:
                layer.lora_a.copy_(factors[f"layers.{idx}.lora_a"].to(layer.lora_a.device))
            if f"layers.{idx}.lora_b" in factors:
                layer.lora_b.copy_(factors[f"layers.{idx}.lora_b"].to(layer.lora_b.device))
        if "head.weight" in factors:
            self.head.weight.copy_(factors["head.weight"].to(self.head.weight.device))
        if "head.bias" in factors:
            self.head.bias.copy_(factors["head.bias"].to(self.head.bias.device))

    @torch.no_grad()
    def set_adapter_deltas(self, deltas: Dict[str, torch.Tensor]) -> None:
        for idx, layer in enumerate(self.layers):
            key = f"layers.{idx}"
            if key in deltas:
                layer.set_from_effective_delta(deltas[key].to(layer.lora_a.device))
        if self.train_head:
            if "head.weight" in deltas:
                self.head.weight.copy_(deltas["head.weight"].to(self.head.weight.device))
            if "head.bias" in deltas:
                self.head.bias.copy_(deltas["head.bias"].to(self.head.bias.device))

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        for name, parameter in self.named_parameters():
            if parameter.requires_grad and ("lora_" in name or name.startswith("head.")):
                yield parameter

    def prepare_for_pretraining(self) -> Iterable[nn.Parameter]:
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True
        for layer in self.layers:
            layer.weight.requires_grad = True
            layer.bias.requires_grad = True
        for parameter in self.head.parameters():
            parameter.requires_grad = True
        return (parameter for parameter in self.parameters() if parameter.requires_grad)


class TabularLoRAHybrid(nn.Module):
    """Frozen CNN-BiLSTM feature encoder (Sadhwani et al., Sci. Rep. 2025 family)
    with a LoRA-adapted dense stack."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        conv_channels: List[int],
        adaptive_pool: int,
        lstm_hidden: int,
        hidden_dims: List[int],
        lora_rank: int,
        lora_alpha: float,
        dropout: float,
        train_head: bool = True,
        train_head_bias: bool = False,
        train_lora_a: bool = True,
        train_lora_b: bool = True,
    ):
        super().__init__()
        blocks: List[nn.Module] = []
        in_channels = 1
        for out_channels in conv_channels:
            blocks.extend(
                [
                    nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(kernel_size=2),
                ]
            )
            in_channels = out_channels
        blocks.append(nn.AdaptiveAvgPool1d(adaptive_pool))
        self.conv = nn.Sequential(*blocks)
        self.recurrent = nn.LSTM(
            input_size=in_channels,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        for parameter in self.conv.parameters():
            parameter.requires_grad = False
        for parameter in self.recurrent.parameters():
            parameter.requires_grad = False

        feature_dim = 2 * lstm_hidden
        dims = [feature_dim] + list(hidden_dims)
        self.layers = nn.ModuleList(
            [
                LoRALinear(dims[idx], dims[idx + 1], lora_rank, lora_alpha, train_lora_a, train_lora_b)
                for idx in range(len(dims) - 1)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(dims[-1], num_classes)
        self.train_head = train_head
        if not train_head:
            for parameter in self.head.parameters():
                parameter.requires_grad = False
            self.head.bias.requires_grad = bool(train_head_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        features = self.conv(x)                 # (B, C, L)
        sequence = features.permute(0, 2, 1)    # (B, L, C)
        _, (h_n, _) = self.recurrent(sequence)
        x = torch.cat([h_n[-2], h_n[-1]], dim=1)
        for layer in self.layers:
            x = self.dropout(F.relu(layer(x)))
        return self.head(x)

    def adapter_deltas(self) -> OrderedDict[str, torch.Tensor]:
        deltas = OrderedDict(
            (f"layers.{idx}", layer.effective_delta().detach().clone())
            for idx, layer in enumerate(self.layers)
        )
        if self.head.weight.requires_grad:
            deltas["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            deltas["head.bias"] = self.head.bias.detach().clone()
        return deltas

    def factor_deltas(self) -> OrderedDict[str, torch.Tensor]:
        factors = OrderedDict()
        for idx, layer in enumerate(self.layers):
            if layer.lora_a.requires_grad:
                factors[f"layers.{idx}.lora_a"] = layer.lora_a.detach().clone()
            if layer.lora_b.requires_grad:
                factors[f"layers.{idx}.lora_b"] = layer.lora_b.detach().clone()
        if self.head.weight.requires_grad:
            factors["head.weight"] = self.head.weight.detach().clone()
        if self.head.bias.requires_grad:
            factors["head.bias"] = self.head.bias.detach().clone()
        return factors

    @torch.no_grad()
    def set_factor_deltas(self, factors: Dict[str, torch.Tensor]) -> None:
        for idx, layer in enumerate(self.layers):
            if f"layers.{idx}.lora_a" in factors:
                layer.lora_a.copy_(factors[f"layers.{idx}.lora_a"].to(layer.lora_a.device))
            if f"layers.{idx}.lora_b" in factors:
                layer.lora_b.copy_(factors[f"layers.{idx}.lora_b"].to(layer.lora_b.device))
        if "head.weight" in factors:
            self.head.weight.copy_(factors["head.weight"].to(self.head.weight.device))
        if "head.bias" in factors:
            self.head.bias.copy_(factors["head.bias"].to(self.head.bias.device))

    @torch.no_grad()
    def set_adapter_deltas(self, deltas: Dict[str, torch.Tensor]) -> None:
        for idx, layer in enumerate(self.layers):
            key = f"layers.{idx}"
            if key in deltas:
                layer.set_from_effective_delta(deltas[key].to(layer.lora_a.device))
        if self.train_head:
            if "head.weight" in deltas:
                self.head.weight.copy_(deltas["head.weight"].to(self.head.weight.device))
            if "head.bias" in deltas:
                self.head.bias.copy_(deltas["head.bias"].to(self.head.bias.device))

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        for name, parameter in self.named_parameters():
            if parameter.requires_grad and ("lora_" in name or name.startswith("head.")):
                yield parameter

    def prepare_for_pretraining(self) -> Iterable[nn.Parameter]:
        for parameter in self.parameters():
            parameter.requires_grad = False
        for parameter in self.conv.parameters():
            parameter.requires_grad = True
        for parameter in self.recurrent.parameters():
            parameter.requires_grad = True
        for layer in self.layers:
            layer.weight.requires_grad = True
            layer.bias.requires_grad = True
        for parameter in self.head.parameters():
            parameter.requires_grad = True
        return (parameter for parameter in self.parameters() if parameter.requires_grad)


def build_model(
    input_dim: int,
    num_classes: int,
    cfg: dict,
    input_shape: tuple[int, ...] | None = None,
    load_pretrained: bool = True,
) -> TabularLoRAMLP | ImageLoRACNN | TabularLoRACNN | TabularLoRALSTM | TabularLoRAHybrid:
    model_type = str(cfg.get("type", "tabular_mlp")).lower()
    if model_type == "image_cnn":
        if input_shape is None or len(input_shape) != 3:
            raise ValueError("image_cnn requires input_shape=(channels, height, width).")
        model: TabularLoRAMLP | ImageLoRACNN | TabularLoRACNN | TabularLoRALSTM = ImageLoRACNN(
            input_channels=int(input_shape[0]),
            num_classes=num_classes,
            conv_channels=[int(value) for value in cfg.get("conv_channels", [32, 64])],
            adaptive_pool=int(cfg.get("adaptive_pool", 4)),
            hidden_dims=list(cfg["hidden_dims"]),
            lora_rank=int(cfg["lora_rank"]),
            lora_alpha=float(cfg["lora_alpha"]),
            dropout=float(cfg.get("dropout", 0.0)),
            train_head=bool(cfg.get("train_head", True)),
            train_head_bias=bool(cfg.get("train_head_bias", False)),
            train_lora_a=bool(cfg.get("train_lora_a", True)),
        )
    elif model_type == "tabular_mlp":
        model = TabularLoRAMLP(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=list(cfg["hidden_dims"]),
            lora_rank=int(cfg["lora_rank"]),
            lora_alpha=float(cfg["lora_alpha"]),
            dropout=float(cfg.get("dropout", 0.0)),
            train_head=bool(cfg.get("train_head", True)),
            train_head_bias=bool(cfg.get("train_head_bias", False)),
            train_lora_a=bool(cfg.get("train_lora_a", True)),
            train_lora_b=bool(cfg.get("train_lora_b", True)),
            train_base=bool(cfg.get("train_base", False)),
        )
    elif model_type == "tabular_cnn":
        model = TabularLoRACNN(
            input_dim=input_dim,
            num_classes=num_classes,
            conv_channels=[int(value) for value in cfg.get("conv_channels", [32, 64])],
            adaptive_pool=int(cfg.get("adaptive_pool", 4)),
            hidden_dims=list(cfg["hidden_dims"]),
            lora_rank=int(cfg["lora_rank"]),
            lora_alpha=float(cfg["lora_alpha"]),
            dropout=float(cfg.get("dropout", 0.0)),
            train_head=bool(cfg.get("train_head", True)),
            train_head_bias=bool(cfg.get("train_head_bias", False)),
            train_lora_a=bool(cfg.get("train_lora_a", True)),
            train_lora_b=bool(cfg.get("train_lora_b", True)),
        )
    elif model_type == "tabular_hybrid":
        model = TabularLoRAHybrid(
            input_dim=input_dim,
            num_classes=num_classes,
            conv_channels=[int(value) for value in cfg.get("conv_channels", [32, 64])],
            adaptive_pool=int(cfg.get("adaptive_pool", 4)),
            lstm_hidden=int(cfg.get("lstm_hidden", 128)),
            hidden_dims=list(cfg["hidden_dims"]),
            lora_rank=int(cfg["lora_rank"]),
            lora_alpha=float(cfg["lora_alpha"]),
            dropout=float(cfg.get("dropout", 0.0)),
            train_head=bool(cfg.get("train_head", True)),
            train_head_bias=bool(cfg.get("train_head_bias", False)),
            train_lora_a=bool(cfg.get("train_lora_a", True)),
            train_lora_b=bool(cfg.get("train_lora_b", True)),
        )
    elif model_type == "tabular_lstm":
        model = TabularLoRALSTM(
            input_dim=input_dim,
            num_classes=num_classes,
            lstm_hidden=int(cfg.get("lstm_hidden", 128)),
            lstm_layers=int(cfg.get("lstm_layers", 1)),
            hidden_dims=list(cfg["hidden_dims"]),
            lora_rank=int(cfg["lora_rank"]),
            lora_alpha=float(cfg["lora_alpha"]),
            dropout=float(cfg.get("dropout", 0.0)),
            train_head=bool(cfg.get("train_head", True)),
            train_head_bias=bool(cfg.get("train_head_bias", False)),
            train_lora_a=bool(cfg.get("train_lora_a", True)),
            train_lora_b=bool(cfg.get("train_lora_b", True)),
        )
    else:
        raise ValueError(f"Unsupported model.type: {model_type}")

    selected_layers = cfg.get("train_lora_layers")
    if selected_layers is not None:
        normalized = {
            (len(model.layers) + int(index) if int(index) < 0 else int(index))
            for index in selected_layers
        }
        if not normalized or min(normalized) < 0 or max(normalized) >= len(model.layers):
            raise ValueError(f"Invalid model.train_lora_layers={selected_layers}")
        for index, layer in enumerate(model.layers):
            enabled = index in normalized
            # Preserve the global train_lora_a switch when selecting layers.
            layer.lora_a.requires_grad = enabled and bool(cfg.get("train_lora_a", True))
            layer.lora_b.requires_grad = enabled

    checkpoint = cfg.get("pretrained_checkpoint")
    if load_pretrained and checkpoint:
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.exists():
            payload = torch.load(checkpoint_path, map_location="cpu")
            state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
            load_public_lora = bool(cfg.get("load_pretrained_lora", False))
            load_head = bool(cfg.get("load_pretrained_head", True))
            pretrained_state = {
                key: value for key, value in state_dict.items()
                if (load_public_lora or (".lora_a" not in key and ".lora_b" not in key))
                and (load_head or not key.startswith("head."))
            }
            missing, unexpected = model.load_state_dict(pretrained_state, strict=False)
            invalid_missing = [
                key
                for key in missing
                if (load_public_lora or (".lora_a" not in key and ".lora_b" not in key))
                and (load_head or not key.startswith("head."))
            ]
            if invalid_missing or unexpected:
                raise ValueError(
                    f"Incompatible pretrained checkpoint {checkpoint_path}: "
                    f"missing={invalid_missing}, unexpected={unexpected}"
                )
        elif bool(cfg.get("require_pretrained", False)):
            raise FileNotFoundError(
                f"Missing pretrained checkpoint: {checkpoint_path}. "
                "Run python -m fedgauss.pretrain_backbone first."
            )
    return model


def count_adapter_params(model) -> int:
    total = 0
    for layer in model.layers:
        if layer.lora_a.requires_grad:
            total += layer.lora_a.numel()
        if layer.lora_b.requires_grad:
            total += layer.lora_b.numel()
    total += sum(p.numel() for p in model.head.parameters() if p.requires_grad)
    return total


def count_full_delta_params(model) -> int:
    total = 0
    for layer in model.layers:
        total += layer.in_features * layer.out_features
    if model.train_head:
        total += sum(p.numel() for p in model.head.parameters())
    return total
