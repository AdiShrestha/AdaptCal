"""Compare the compact ViT-S/14 with the reference DINOv2 implementation on the same weights.

Needs an environment with ``transformers`` installed (never the worker environment):
    python scripts/check_vit_reference.py [--weights source/weights/dinov2_vits14.safetensors]
Pass criterion: max |Δ CLS| < 1e-5 in float32 on 16 random 112 px images (positional embeddings interpolated to 8×8).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import Dinov2Config, Dinov2Model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from adaptcal.vit import load_pretrained  # noqa: E402

TOLERANCE = 1e-5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "source/weights/dinov2_vits14.safetensors"))
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    x = torch.rand(16, 3, 112, 112) * 4 - 2

    cfg = Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, mlp_ratio=4, patch_size=14,
                       image_size=518, layer_norm_eps=1e-6, hidden_act="gelu", layerscale_value=1.0,
                       attn_implementation="eager")
    ref = Dinov2Model(cfg).eval()
    missing, unexpected = ref.load_state_dict(load_file(args.weights), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"reference load: missing={missing} unexpected={unexpected}")
    ours = load_pretrained(args.weights).eval()
    with torch.no_grad():
        r = ref(pixel_values=x).last_hidden_state
        o = ours(x)
    d_cls = float((r[:, 0] - o[:, 0]).abs().max())
    d_patch = float((r[:, 1:].mean(1) - o[:, 1:].mean(1)).abs().max())
    d_all = float((r - o).abs().max())
    import transformers

    result = {"max_abs_diff_cls": d_cls, "max_abs_diff_mean_patch": d_patch, "max_abs_diff_all_tokens": d_all,
              "tolerance": TOLERANCE, "passed": d_cls < TOLERANCE, "tokens": list(o.shape),
              "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                           "numpy": np.__version__}}
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
