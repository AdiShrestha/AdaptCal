"""Compact DINOv2 ViT-S/14 whose parameter names match the reference implementation's checkpoint."""

from __future__ import annotations

import math

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

WIDTH, DEPTH, HEADS, MLP, PATCH, EPS = 384, 12, 6, 1536, 14, 1e-6


class PatchEmbeddings(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Conv2d(3, WIDTH, kernel_size=PATCH, stride=PATCH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x).flatten(2).transpose(1, 2)


class Embeddings(nn.Module):
    """CLS token, patch embeddings and learned positional embeddings (stored at the pretrained grid until resized)."""

    def __init__(self, grid: int = 37) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.mask_token = nn.Parameter(torch.zeros(1, WIDTH), requires_grad=False)  # loaded, never used or trained
        self.patch_embeddings = PatchEmbeddings()
        self.position_embeddings = nn.Parameter(torch.zeros(1, grid * grid + 1, WIDTH))

    def resize_positions(self, grid: int) -> None:
        """Interpolate the patch positional embeddings to ``grid``×``grid`` as the reference implementation does."""
        pos = self.position_embeddings.data
        n = pos.shape[1] - 1
        old = int(math.isqrt(n))
        if old * old != n:
            raise ValueError("positional grid is not square")
        if old == grid:
            return
        cls_pos, patch_pos = pos[:, :1], pos[:, 1:]
        patch_pos = patch_pos.reshape(1, old, old, WIDTH).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos.to(torch.float32), size=(grid, grid), mode="bicubic", align_corners=False,
                                  antialias=True).to(pos.dtype)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid * grid, WIDTH)
        self.position_embeddings = nn.Parameter(torch.cat([cls_pos, patch_pos], dim=1).contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embeddings(x)
        if tokens.shape[1] + 1 != self.position_embeddings.shape[1]:
            raise ValueError("input size does not match the resized positional grid")
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        return torch.cat([cls, tokens], dim=1) + self.position_embeddings


class SelfAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        d = WIDTH // HEADS

        def split(t: torch.Tensor) -> torch.Tensor:
            return t.view(b, n, HEADS, d).transpose(1, 2)

        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        attn = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(d), dim=-1)
        return (attn @ v).transpose(1, 2).reshape(b, n, WIDTH)


class SelfOutput(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense = nn.Linear(WIDTH, WIDTH)


class Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = SelfAttention()
        self.output = SelfOutput()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output.dense(self.attention(x))


class LayerScale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.lambda1


class Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(WIDTH, MLP)
        self.fc2 = nn.Linear(MLP, WIDTH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, eps=EPS)
        self.attention = Attention()
        self.layer_scale1 = LayerScale()
        self.norm2 = nn.LayerNorm(WIDTH, eps=EPS)
        self.mlp = Mlp()
        self.layer_scale2 = LayerScale()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class Encoder(nn.Module):
    def __init__(self, depth: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList(Layer() for _ in range(depth))


class ViTS14(nn.Module):
    """Backbone returning final-LayerNorm tokens (CLS first)."""

    def __init__(self, depth: int = DEPTH, grid: int = 37) -> None:
        super().__init__()
        self.embeddings = Embeddings(grid)
        self.encoder = Encoder(depth)
        self.layernorm = nn.LayerNorm(WIDTH, eps=EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embeddings(x)
        for layer in self.encoder.layer:
            h = layer(h)
        return self.layernorm(h)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Head input: concat(CLS, mean of patch tokens), 768 values."""
        h = self.forward(x)
        return torch.cat([h[:, 0], h[:, 1:].mean(dim=1)], dim=1)


def load_pretrained(path: str, input_size: int = 112) -> ViTS14:
    """Load the checkpoint strictly (every key, nothing missing or unexpected), then resize positions once."""
    state = load_file(path, device="cpu")
    model = ViTS14(depth=DEPTH, grid=37)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.embeddings.resize_positions(input_size // PATCH)
    return model
