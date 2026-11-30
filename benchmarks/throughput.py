"""Training and inference throughput of each adaptation variant on 64 px images.

    python benchmarks/throughput.py --train train.parquet --rows rows.parquet [--steps 200] [--threads 2 4]
    python benchmarks/throughput.py --synthetic 2000 [--steps 200]

Tables use the run format (``sample_id``, ``target``, ``px_*``). Reports training images/s (batch 32), inference
images/s (batch 128) and peak RSS per variant and thread count, as JSON on stdout.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
import torch  # noqa: E402
from adaptcal import train  # noqa: E402
from adaptcal.arms import ARMS  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[1] / "source" / "weights" / "dinov2_vits14.safetensors"


def load(args) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if args.synthetic:
        rng = np.random.default_rng(0)
        x = rng.integers(0, 256, (args.synthetic, 64, 64, 3), dtype=np.uint8)
        return x, np.arange(args.synthetic) % 8, x[:500]
    import pyarrow.parquet as pq
    from adaptcal import request

    t, r = pq.read_table(args.train), pq.read_table(args.rows)
    layout, c = request.pixel_layout([n for n in t.column_names if n.startswith("px_")])
    y = np.asarray(t.column("target").to_numpy(), dtype=np.int64)
    return request.images(t, layout, c), y, request.images(r, layout, c)


def bench(arm: str, threads: int, steps: int, x, y, rows) -> dict:
    torch.set_num_threads(threads)
    st = train.streams(101)
    cfg = {"lora": {"rank": 8, "alpha": 16, "lr": 3e-4}, "lora_no_ts": {"rank": 8, "alpha": 16, "lr": 3e-4},
           "head_only": {"lr": 3e-3}, "full_ft": {"layer_decay": 0.75, "lr": 3e-5}, "bitfit": {"lr": 3e-4}}[arm]
    model, groups = train.build_model(arm, str(WEIGHTS), int(y.max()) + 1, cfg, st)
    saved = train.MAX_STEPS, train.EVAL_EVERY
    train.MAX_STEPS, train.EVAL_EVERY = steps, steps
    try:
        t0 = time.perf_counter()
        train.fit(model, groups, x, y, x[:32], y[:32], st, x.shape[3] == 3)
        t_train = time.perf_counter() - t0
    finally:
        train.MAX_STEPS, train.EVAL_EVERY = saved
    t0 = time.perf_counter()
    train.logits_of(model, rows)
    t_inf = time.perf_counter() - t0
    return {"arm": arm, "threads": threads, "steps": steps, "train_images_per_s": round(steps * 32 / t_train, 1),
            "inference_images_per_s": round(len(rows) / t_inf, 1),
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train")
    ap.add_argument("--rows")
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--threads", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    args = ap.parse_args()
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    x, y, rows = load(args)
    results = [bench(a, t, args.steps, x, y, rows) for t in args.threads for a in args.arms]
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
