"""Low-rank adapters on the query and value projections."""

from __future__ import annotations

import math

import torch
from adaptcal.vit import ViTS14
from torch import nn


class LoRALinear(nn.Module):
    """``y = base(x) + (alpha / r) · (x Aᵀ) Bᵀ`` with a frozen base layer, A Kaiming-uniform and B zeros."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, generator: torch.Generator) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5), generator=generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * ((x @ self.lora_A.t()) @ self.lora_B.t())


def inject(model: ViTS14, rank: int, alpha: float, generator: torch.Generator) -> list[LoRALinear]:
    """Wrap ``query`` and ``value`` of every block, in block order (query before value)."""
    wrapped = []
    for layer in model.encoder.layer:
        attn = layer.attention.attention
        attn.query = LoRALinear(attn.query, rank, alpha, generator)
        attn.value = LoRALinear(attn.value, rank, alpha, generator)
        wrapped += [attn.query, attn.value]
    return wrapped
