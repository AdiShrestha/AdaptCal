"""Synthetic tests for the model and run code (run with the worker runtime)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from adaptcal import arms, calibration, request, train  # noqa: E402
from adaptcal.lora import inject  # noqa: E402
from adaptcal.vit import ViTS14  # noqa: E402

WEIGHTS = Path(__file__).resolve().parents[1] / "source" / "weights" / "dinov2_vits14.safetensors"
CONFIGS = {"lora": {"rank": 8, "alpha": 16, "lr": 1e-3}, "lora_no_ts": {"rank": 8, "alpha": 16, "lr": 1e-3},
           "head_only": {"lr": 1e-2}, "full_ft": {"layer_decay": 0.75, "lr": 1e-4}, "bitfit": {"lr": 1e-3}}


def tiny_backbone(seed: int = 0) -> ViTS14:
    torch.manual_seed(seed)
    m = ViTS14(depth=2, grid=8)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.02)
        for layer in m.encoder.layer:
            layer.layer_scale1.lambda1.fill_(0.1)
            layer.layer_scale2.lambda1.fill_(0.1)
    return m


def pixel_names(channels):
    return [f"px_r{r:02d}_c{c:02d}_k{k}" for r in range(64) for c in range(64) for k in range(channels)]


def make_tables(tmp: Path, n_train=96, n_rows=20, k=3, channels=3, drop=(), seed=0):
    rng = np.random.default_rng(seed)
    names = [n for n in pixel_names(channels) if n not in drop]
    y = np.arange(n_train) % k

    def imgs(n, labels):
        base = rng.integers(0, 60, (n, 64, 64, channels))
        if labels is not None:
            base[:, : 16 * (1 + labels[0] % 2)] += 0  # keep simple
            base += (labels[:, None, None, None] * 60)
        return np.clip(base, 0, 255).astype(np.uint8).reshape(n, -1)

    xtr = imgs(n_train, y)
    xr = imgs(n_rows, np.arange(n_rows) % k)
    all_names = pixel_names(channels)
    keep = [all_names.index(n) for n in names]
    tr = {"sample_id": pa.array([f"s{i}" for i in range(n_train)]), "target": pa.array(y.astype(float))}
    tr.update({n: pa.array(xtr[:, j].astype(float)) for n, j in zip(names, keep, strict=True)})
    rows = {"sample_id": pa.array([f"r{i}" for i in range(n_rows)])}
    rows.update({n: pa.array(xr[:, j].astype(float)) for n, j in zip(names, keep, strict=True)})
    pq.write_table(pa.table(tr), tmp / "train.parquet")
    pq.write_table(pa.table(rows), tmp / "rows.parquet")
    return names


def make_request(tmp: Path, arm: str, k=3, channels=3, over=None):
    names = make_tables(tmp, k=k, channels=channels)
    out = tmp / f"out_{arm}"
    out.mkdir(exist_ok=True)
    req = {"stage": "pilot", "arm": arm, "dataset_id": "synthetic", "seed": 101, "task": "multiclass",
           "metric": "multiclass_brier", "features": names, "train": str(tmp / "train.parquet"),
           "rows": str(tmp / "rows.parquet"), "config": CONFIGS[arm], "state_paths": [str(WEIGHTS)],
           "device": "cpu", "n_classes": k, "classes": list(range(k)), "out_dir": str(out)}
    req.update(over or {})
    p = tmp / f"request_{arm}.json"
    p.write_text(json.dumps(req))
    return p, out


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(train, "MAX_STEPS", 30)
    monkeypatch.setattr(train, "WARMUP", 5)
    monkeypatch.setattr(train, "EVAL_EVERY", 10)


# ---------------------------------------------------------------- request validation

@pytest.mark.parametrize("over, msg", [
    ({"task": "binary"}, "multiclass"),
    ({"n_classes": 2, "classes": [0, 1]}, ">= 3"),
    ({"classes": [0, 1]}, "len(classes)"),
    ({"features": ["px_r00_c00_k0", "age"]}, "unexpected feature"),
    ({"state_paths": ["weights/dinov2_vits14.safetensors"]}, "absolute"),
    ({"arm": "bitfit"}, "entry point"),
    ({"device": "mps"}, "cpu"),
    ({"device": "cuda"}, "cpu"),
])
def test_request_errors(tmp_path, over, msg):
    p, _ = make_request(tmp_path, "lora", over=over)
    with pytest.raises(request.RequestError, match=msg.replace("(", r"\(").replace(")", r"\)")):
        request.parse(str(p), "lora")


@pytest.mark.parametrize("arm, cfg", [("lora", {"rank": 8, "lr": 1e-3}), ("lora", {"rank": 4, "alpha": 16, "lr": 1e-3}),
                                      ("head_only", {"lr": 5e-3}), ("full_ft", {"lr": 1e-4}),
                                      ("bitfit", {"lr": 1e-3, "extra": 1})])
def test_config_errors(arm, cfg):
    with pytest.raises(arms.ConfigError):
        arms.validate_config(arm, cfg)


def test_missing_class_rejected(tmp_path):
    p, _ = make_request(tmp_path, "lora", over={"n_classes": 4, "classes": [0, 1, 2, 3]})  # table has only 3 classes
    req = request.parse(str(p), "lora")
    with pytest.raises(request.RequestError, match="absent"):
        request.load_tables(req)


def test_pixel_reconstruction_and_dropped_positions(tmp_path):
    names = make_tables(tmp_path, channels=3, drop=("px_r00_c00_k1", "px_r63_c63_k2"))
    layout, c = request.pixel_layout(names)
    assert c == 3
    tbl = pq.read_table(tmp_path / "train.parquet")
    imgs = request.images(tbl, layout, c)
    assert imgs.shape == (96, 64, 64, 3) and imgs.dtype == np.uint8
    assert np.all(imgs[:, 0, 0, 1] == 0) and np.all(imgs[:, 63, 63, 2] == 0)
    assert np.array_equal(imgs[:, 5, 7, 2], np.asarray(tbl.column("px_r05_c07_k2").to_numpy(), dtype=np.uint8))
    layout1, c1 = request.pixel_layout(pixel_names(1)[:10])
    assert c1 == 1 and layout1[3][1] == 3


def test_non_integer_pixels_rejected(tmp_path):
    names = make_tables(tmp_path, channels=1)
    tbl = pq.read_table(tmp_path / "train.parquet")
    bad = tbl.set_column(tbl.schema.get_field_index(names[0]), names[0], pa.array(np.full(tbl.num_rows, 0.5)))
    layout, c = request.pixel_layout(names)
    with pytest.raises(request.RequestError):
        request.images(bad, layout, c)


# ---------------------------------------------------------------- parameters

def full_size_counts(arm, k=8):
    bb = ViTS14(depth=12, grid=8)
    head = torch.nn.Linear(768, k)
    g = torch.Generator().manual_seed(0)
    groups = arms.configure(arm, bb, head, CONFIGS[arm], g)
    return arms.trainable_count(groups), groups, bb


def test_trainable_counts():
    k = 8
    head = 768 * k + k
    assert full_size_counts("lora", k)[0] == 12 * 2 * (8 * 384 + 384 * 8) + head == 147_456 + head
    assert full_size_counts("head_only", k)[0] == head
    n_ft, groups, bb = full_size_counts("full_ft", k)
    assert n_ft == sum(p.numel() for n, p in bb.named_parameters() if n != "embeddings.mask_token") + head
    lrs = sorted({g["base_lr"] for g in groups})
    assert math.isclose(lrs[0], 1e-4 * 0.75**13) and math.isclose(lrs[-1], 1e-4)
    n_bf, _, bb = full_size_counts("bitfit", k)
    expected = sum(p.numel() for n, p in bb.named_parameters()
                   if (n.endswith("bias") or ".norm" in n or n.startswith("layernorm.")) and "layer_scale" not in n)
    assert n_bf == expected + head


def test_mask_token_never_trained():
    for arm in CONFIGS:
        _, groups, bb = full_size_counts(arm)
        ids = {id(p) for g in groups for p in g["params"]}
        assert id(bb.embeddings.mask_token) not in ids and not bb.embeddings.mask_token.requires_grad


def test_weight_decay_assignment():
    _, groups, bb = full_size_counts("lora")
    decayed = {id(p) for g in groups if g["weight_decay"] > 0 for p in g["params"]}
    a = bb.encoder.layer[0].attention.attention.query
    assert id(a.lora_A) in decayed and id(a.lora_B) not in decayed


def test_lora_with_zero_b_matches_frozen_model():
    bb = tiny_backbone()
    x = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        ref = bb(x)
        inject(bb, 8, 16, torch.Generator().manual_seed(1))
        out = bb(x)
    assert torch.equal(ref, out)


# ---------------------------------------------------------------- calibration

def test_golden_section_convex():
    assert abs(calibration.golden_section(lambda u: (u - 0.7) ** 2, -3, 3) - 0.7) < 1e-5


def test_temperature_recovers_known_t():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, (20000, 5))
    p = calibration.softmax(z / 2.5)
    y = np.array([rng.choice(5, p=row) for row in p])
    assert abs(calibration.fit_temperature(z, y) - 2.5) < 0.05
    # exactness of the search itself: the fitted T is the NLL minimiser to 1e-3
    t = calibration.fit_temperature(z, y)
    assert calibration.nll(z, y, t) <= min(calibration.nll(z, y, t * (1 + d)) for d in (-1e-3, 1e-3))


def test_schedule():
    assert train.lr_multiplier(1) == 1 / 75 and train.lr_multiplier(75) == 1.0
    assert abs(train.lr_multiplier(1500)) < 1e-15 and abs(train.lr_multiplier(787.5) - 0.5) < 1e-12


def test_holdout_split_rules():
    y = np.array([0] * 20 + [1] * 2 + [2])
    tr, ho = train.holdout_split(y, np.random.SeedSequence(1))
    assert set(y[ho]) == {0, 1} and (y[ho] == 0).sum() == 3 and (y[ho] == 1).sum() == 1
    assert 2 in set(y[tr]) and not set(tr) & set(ho)


# ---------------------------------------------------------------- writers

@pytest.mark.parametrize("p", [
    np.array([[np.nan, 1.0, 0.0], [0.2, 0.3, 0.5]]),
    np.array([[1.2, -0.2, 0.0], [0.2, 0.3, 0.5]]),
    np.array([[0.5, 0.3, 0.3], [0.2, 0.3, 0.5]]),
    np.array([[0.2, 0.3, 0.5], [0.2, 0.3, 0.5]]),
])
def test_writer_rejects_bad_predictions(tmp_path, p):
    with pytest.raises(ValueError):
        request.write_predictions(str(tmp_path), ["a", "b"], p)
    assert not (tmp_path / "predictions.parquet").exists()


def test_writer_schema(tmp_path):
    request.write_predictions(str(tmp_path), ["a", "b"], np.array([[0.1, 0.2, 0.7], [0.3, 0.3, 0.4]]))
    t = pq.read_table(tmp_path / "predictions.parquet")
    assert t.column_names == ["sample_id", "p_0", "p_1", "p_2"] and t.schema.field("p_0").type == pa.float64()


# ---------------------------------------------------------------- smoke and determinism

@pytest.mark.parametrize("arm", list(CONFIGS))
def test_smoke_each_arm(tmp_path, arm, short):
    p, out = make_request(tmp_path, arm, channels=3 if arm != "bitfit" else 1)
    diag = train.run(arm, str(p), backbone=tiny_backbone())
    t = pq.read_table(out / "predictions.parquet")
    assert t.num_rows == 20 and t.column_names == ["sample_id", "p_0", "p_1", "p_2"]
    assert diag["steps_run"] <= 30 and diag["best_step"] in (10, 20, 30)
    assert (diag["temperature"] == 1.0) == (arm == "lora_no_ts")


def test_determinism(tmp_path, short):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, out_a = make_request(tmp_path / "a", "lora")
    b, out_b = make_request(tmp_path / "b", "lora")
    train.run("lora", str(a), backbone=tiny_backbone())
    train.run("lora", str(b), backbone=tiny_backbone())
    pa_, pb_ = pq.read_table(out_a / "predictions.parquet"), pq.read_table(out_b / "predictions.parquet")
    assert pa_.drop(["sample_id"]).equals(pb_.drop(["sample_id"]))


@pytest.mark.skipif(not WEIGHTS.exists(), reason="pretrained weights not present")
@pytest.mark.parametrize("arm", list(CONFIGS))
def test_real_weights_short_run(tmp_path, arm, monkeypatch):
    monkeypatch.setattr(train, "MAX_STEPS", 20)
    monkeypatch.setattr(train, "WARMUP", 5)
    monkeypatch.setattr(train, "EVAL_EVERY", 10)
    p, out = make_request(tmp_path, arm)
    diag = train.run(arm, str(p))
    assert (out / "predictions.parquet").exists() and diag["steps_run"] <= 20
