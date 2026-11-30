"""Per-variant switches: configuration schema, trainable parameters, optimiser groups and temperature scaling."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from adaptcal.lora import inject
from adaptcal.vit import ViTS14
from torch import nn

WEIGHT_DECAY = 0.05


@dataclass(frozen=True)
class Arm:
    name: str
    config_keys: frozenset
    lr_grid: tuple
    temperature: bool
    frozen_backbone: bool


ARMS = {
    "lora": Arm("lora", frozenset({"rank", "alpha", "lr"}), (1e-4, 3e-4, 1e-3), True, False),
    "lora_no_ts": Arm("lora_no_ts", frozenset({"rank", "alpha", "lr"}), (1e-4, 3e-4, 1e-3), False, False),
    "head_only": Arm("head_only", frozenset({"lr"}), (1e-3, 3e-3, 1e-2), True, True),
    "full_ft": Arm("full_ft", frozenset({"layer_decay", "lr"}), (1e-5, 3e-5, 1e-4), True, False),
    "bitfit": Arm("bitfit", frozenset({"lr"}), (1e-4, 3e-4, 1e-3), True, False),
}
FIXED = {"rank": 8, "alpha": 16, "layer_decay": 0.75}


class ConfigError(ValueError):
    """The variant configuration does not match its schema."""


def validate_config(arm: str, config: dict) -> dict:
    """Exact key match, fixed structural values, and a learning rate from the variant's fixed grid."""
    spec = ARMS[arm]
    if not isinstance(config, dict) or set(config) != spec.config_keys:
        raise ConfigError(f"{arm}: config keys {sorted(config) if isinstance(config, dict) else config} "
                          f"!= {sorted(spec.config_keys)}")
    for key, value in FIXED.items():
        if key in config and config[key] != value:
            raise ConfigError(f"{arm}: {key} must be {value}, got {config[key]}")
    lr = config["lr"]
    if isinstance(lr, bool) or not isinstance(lr, int | float) or not any(abs(lr - g) <= 1e-12 * g for g in spec.lr_grid):
        raise ConfigError(f"{arm}: lr {lr} is not in the fixed grid {spec.lr_grid}")
    return dict(config)


def _decays(name: str, p: nn.Parameter) -> bool:
    """Weight decay applies to weight matrices and convolution kernels (including LoRA A), never to anything else."""
    if name.endswith("lora_B"):
        return False
    if name.endswith("lora_A"):
        return True
    return p.ndim >= 2 and name.endswith("weight")


def _block_index(name: str) -> int | None:
    if name.startswith("encoder.layer."):
        return int(name.split(".")[2])
    return None


def configure(arm: str, backbone: ViTS14, head: nn.Linear, config: dict,
              lora_generator: torch.Generator) -> list[dict]:
    """Set ``requires_grad`` for the variant and return AdamW parameter groups (each with ``base_lr``)."""
    lr = float(config["lr"])
    for p in backbone.parameters():
        p.requires_grad_(False)
    if arm in ("lora", "lora_no_ts"):
        inject(backbone, int(config["rank"]), float(config["alpha"]), lora_generator)
    named = []
    if arm in ("lora", "lora_no_ts"):
        named = [(n, p) for n, p in backbone.named_parameters() if n.endswith(("lora_A", "lora_B"))]
    elif arm == "bitfit":
        for n, p in backbone.named_parameters():
            if n == "embeddings.mask_token" or "layer_scale" in n:
                continue
            is_norm = ".norm1." in n or ".norm2." in n or n.startswith("layernorm.")
            if n.endswith("bias") or is_norm:
                named.append((n, p))
    elif arm == "full_ft":
        named = [(n, p) for n, p in backbone.named_parameters() if n != "embeddings.mask_token"]
    elif arm != "head_only":
        raise ConfigError(f"unknown arm {arm}")
    for _, p in named:
        p.requires_grad_(True)
    named += [(f"head.{n}", p) for n, p in head.named_parameters()]

    groups: dict[tuple[float, float], list] = {}
    depth = len(backbone.encoder.layer)
    for n, p in named:
        scale = 1.0
        if arm == "full_ft":
            decay = float(config["layer_decay"])
            b = _block_index(n)
            if b is not None:
                scale = decay ** (depth - b)
            elif n.startswith("embeddings."):
                scale = decay ** (depth + 1)
        wd = WEIGHT_DECAY if _decays(n, p) else 0.0
        groups.setdefault((lr * scale, wd), []).append(p)
    return [{"params": ps, "lr": base, "base_lr": base, "weight_decay": wd} for (base, wd), ps in sorted(groups.items())]


def trainable_count(groups: list[dict]) -> int:
    return sum(p.numel() for g in groups for p in g["params"])
