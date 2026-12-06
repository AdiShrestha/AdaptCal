"""Shared training loop for every adaptation variant (one entry point per variant calls ``main``)."""

from __future__ import annotations

import math
import platform
import random
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from adaptcal.arms import ARMS, configure, trainable_count, validate_config
from adaptcal.calibration import fit_temperature, log_softmax, nll
from adaptcal.request import load_tables, parse, write_json, write_predictions
from adaptcal.vit import WIDTH, ViTS14, load_pretrained
from torch import nn
from torch.nn import functional as F

THREADS = 2
BATCH, MAX_STEPS, WARMUP, EVAL_EVERY, PATIENCE = 32, 1500, 75, 100, 3
HOLDOUT_FRACTION, PAD, INPUT = 0.15, 4, 112
INFER_BATCH = 128
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def lr_multiplier(t: int) -> float:
    """1-based step t: linear warm-up to step 75, then cosine to 0 at step 1,500."""
    if t <= WARMUP:
        return t / WARMUP
    return 0.5 * (1 + math.cos(math.pi * (t - WARMUP) / (MAX_STEPS - WARMUP)))


def setup_determinism(seed: int, threads: int) -> None:
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already set in this process (tests); the value is checked below
        pass
    if torch.get_num_interop_threads() != 1:
        raise RuntimeError("inter-op thread pool must have exactly one thread")
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def streams(seed: int) -> dict[str, np.random.SeedSequence]:
    names = ("holdout", "batches", "augment", "head", "lora")
    return dict(zip(names, np.random.SeedSequence(seed).spawn(len(names)), strict=True))


def torch_generator(ss: np.random.SeedSequence) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(ss.generate_state(1, dtype=np.uint64)[0]))
    return g


def holdout_split(y: np.ndarray, ss: np.random.SeedSequence) -> tuple[np.ndarray, np.ndarray]:
    """Stratified 15 % hold-out: ≥ 1 row from every class with ≥ 2 rows, ≥ 1 row kept for training."""
    rng = np.random.default_rng(ss)
    hold = []
    for k in np.unique(y):
        idx = np.flatnonzero(y == k)
        if len(idx) < 2:
            continue
        n_h = min(len(idx) - 1, max(1, math.floor(HOLDOUT_FRACTION * len(idx) + 0.5)))
        hold.extend(rng.permutation(idx)[:n_h].tolist())
    hold_idx = np.array(sorted(hold), dtype=np.int64)
    train_idx = np.setdiff1d(np.arange(len(y)), hold_idx)
    return train_idx, hold_idx


def to_input(x_uint8: np.ndarray, device: str = "cpu") -> torch.Tensor:
    """(N, 64, 64, C) uint8 -> normalised (N, 3, 112, 112) float32 on ``device``."""
    x = torch.from_numpy(np.ascontiguousarray(x_uint8)).to(device)
    x = x.permute(0, 3, 1, 2).to(torch.float32) / 255.0
    x = F.interpolate(x, size=(INPUT, INPUT), mode="bilinear", align_corners=False, antialias=False)
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    return (x - MEAN.to(device)) / STD.to(device)


def augment(x: np.ndarray, rng: np.random.Generator, flip: bool) -> np.ndarray:
    """4-pixel reflect padding, random 64×64 crop, and a horizontal flip (p = 0.5) for RGB tasks only."""
    n, h, w, _ = x.shape
    padded = np.pad(x, ((0, 0), (PAD, PAD), (PAD, PAD), (0, 0)), mode="reflect")
    offsets = rng.integers(0, 2 * PAD + 1, size=(n, 2))
    flips = rng.random(n) < 0.5 if flip else np.zeros(n, dtype=bool)
    out = np.empty_like(x)
    for i in range(n):
        dy, dx = offsets[i]
        crop = padded[i, dy:dy + h, dx:dx + w]
        out[i] = crop[:, ::-1] if flips[i] else crop
    return out


class Model(nn.Module):
    def __init__(self, backbone: ViTS14, n_classes: int, head_gen: torch.Generator, frozen: bool) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(2 * WIDTH, n_classes)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01, generator=head_gen)
        nn.init.zeros_(self.head.bias)
        self.frozen = frozen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.frozen:
            with torch.no_grad():
                f = self.backbone.features(x)
        else:
            f = self.backbone.features(x)
        return self.head(f)


def logits_of(model: Model, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    out = []
    with torch.no_grad():
        for s in range(0, len(x), INFER_BATCH):
            out.append(model(to_input(x[s:s + INFER_BATCH], device)).to(torch.float32).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def trainable_state(model: Model) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def fit(model: Model, groups: list[dict], x: np.ndarray, y: np.ndarray, hold_x: np.ndarray, hold_y: np.ndarray,
        st: dict, rgb: bool, log=None, device: str = "cpu") -> dict:
    """Train with the shared schedule and early stopping; restores the best evaluated parameters."""
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    batch_rng = np.random.default_rng(st["batches"])
    aug_rng = np.random.default_rng(st["augment"])
    per_epoch = len(x) // BATCH
    if per_epoch < 1:
        raise ValueError(f"need at least {BATCH} inner-training rows, got {len(x)}")
    y_t = torch.from_numpy(y).to(device)
    best, best_step, best_state, bad, history = math.inf, 0, None, 0, []
    order, pos, t = None, per_epoch, 0
    t0 = time.time()
    while t < MAX_STEPS:
        if pos >= per_epoch:
            order, pos = batch_rng.permutation(len(x)), 0
        idx = order[pos * BATCH:(pos + 1) * BATCH]
        pos += 1
        t += 1
        m = lr_multiplier(t)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * m
        xb = to_input(augment(x[idx], aug_rng, rgb), device)
        loss = F.cross_entropy(model(xb), y_t[idx])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {t}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if t % EVAL_EVERY == 0:
            h = nll(logits_of(model, hold_x, device), hold_y)
            if not math.isfinite(h):
                raise FloatingPointError(f"non-finite hold-out loss at step {t}")
            history.append({"step": t, "holdout_nll": h, "train_loss": float(loss.detach()), "seconds": time.time() - t0})
            if log:
                log(f"step {t} hold-out nll {h:.5f}")
            if h < best:
                best, best_step, best_state, bad = h, t, trainable_state(model), 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is None:
        raise RuntimeError("no evaluation was made")
    with torch.no_grad():
        params = dict(model.named_parameters())
        for n, v in best_state.items():
            params[n].copy_(v)
    return {"best_step": best_step, "steps_run": t, "best_holdout_nll": best, "history": history,
            "train_seconds": time.time() - t0}


def build_model(arm: str, weights: str, n_classes: int, config: dict, st: dict,
                backbone: ViTS14 | None = None) -> tuple[Model, list[dict]]:
    backbone = backbone if backbone is not None else load_pretrained(weights)
    model = Model(backbone, n_classes, torch_generator(st["head"]), ARMS[arm].frozen_backbone)
    groups = configure(arm, backbone, model.head, config, torch_generator(st["lora"]))
    return model, groups


def train_and_predict(arm: str, weights: str, n_classes: int, config: dict, seed: int, x: np.ndarray, y: np.ndarray,
                      rows_x: np.ndarray, channels: int, backbone: ViTS14 | None = None,
                      device: str = "cpu") -> tuple[np.ndarray, dict]:
    """Shared procedure: hold-out split, training, temperature scaling, float64 probabilities for ``rows_x``.

    The model is built and initialised on the CPU (CPU generators), then moved to ``device``; callers seed the
    process with ``setup_determinism`` first.
    """
    st = streams(seed)
    tr_idx, ho_idx = holdout_split(y, st["holdout"])
    model, groups = build_model(arm, weights, n_classes, config, st, backbone)
    if device != "cpu":
        model.to(device)
    info = fit(model, groups, x[tr_idx], y[tr_idx], x[ho_idx], y[ho_idx], st, channels == 3, device=device)
    hold_logits = logits_of(model, x[ho_idx], device)
    temperature = fit_temperature(hold_logits, y[ho_idx]) if ARMS[arm].temperature else 1.0
    z = logits_of(model, rows_x, device)
    p = np.exp(log_softmax(z / temperature))
    diag = {
        "temperature": temperature, "best_step": info["best_step"], "steps_run": info["steps_run"],
        "holdout_nll_before": nll(hold_logits, y[ho_idx]), "holdout_nll_after": nll(hold_logits, y[ho_idx], temperature),
        "rows": {"train": int(len(y)), "inner_train": int(len(tr_idx)), "holdout": int(len(ho_idx)),
                 "inference": int(len(rows_x))},
        "channels": channels, "trainable_parameters": trainable_count(groups), "history": info["history"],
        "train_seconds": info["train_seconds"], "device": device,
    }
    return p, diag


def run(arm: str, request_path: str, backbone: ViTS14 | None = None, threads: int = THREADS) -> dict:
    """Execute one request; returns the diagnostics written next to the predictions."""
    wall = time.time()
    req = parse(request_path, arm)
    config = validate_config(arm, req.config)
    setup_determinism(req.seed, threads)
    x, y, _, rows_x, rows_ids, channels = load_tables(req)
    p, core = train_and_predict(arm, req.weights, req.n_classes, config, req.seed, x, y, rows_x, channels, backbone)
    sample_type = pq.read_schema(req.rows_path).field("sample_id").type
    diag = {
        "arm": arm, "stage": req.stage, "dataset_id": req.dataset_id, "seed": req.seed, "config": config, **core,
        "threads": threads, "interop_threads": torch.get_num_interop_threads(), "wall_seconds": time.time() - wall,
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                     "pyarrow": pa.__version__, "platform": platform.platform()},
    }
    write_json(req.out_dir, "diagnostics.json", diag)
    write_predictions(req.out_dir, rows_ids, p, sample_type)
    return diag


def main(arm: str) -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: arm_{arm}.py <request.json>")
    run(arm, sys.argv[1])
