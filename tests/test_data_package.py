"""Synthetic tests for the data package (run in the conversion environment)."""

from __future__ import annotations

import importlib.util
import io
import zipfile

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("PIL")

from adaptcal_data import dedup, selection, write  # noqa: E402
from adaptcal_data.npz_stream import iter_rows, read_small  # noqa: E402
from adaptcal_data.render import render  # noqa: E402

HAS_API = importlib.util.find_spec("medmnistc") is not None and importlib.util.find_spec("wand") is not None


# ---------------------------------------------------------------- selection

def test_quota_take_all_and_min_one():
    assert selection.quota(10, [3, 4]) == [3, 4]
    q = selection.quota(10, [1000, 1, 5])
    assert sum(q) == 10 and q[1] == 1 and q[2] >= 1


def test_quota_remainders_and_ties():
    # exact 3.33.. each: one extra goes to the lowest class index
    assert selection.quota(10, [10, 10, 10]) == [4, 3, 3]
    # removals: min-1 inflation forces a removal from the smallest-remainder class (ties -> higher index)
    # min-1 inflation gives [2, 2, 1, 1, 1]; equal remainders -> remove from the higher index first
    assert selection.quota(5, [10, 10, 1, 1, 1]) == [1, 1, 1, 1, 1]
    assert selection.quota(6, [10, 10, 1, 1, 1]) == [2, 1, 1, 1, 1]
    with pytest.raises(selection.SelectionError):
        selection.quota(4, [100, 100, 1, 1, 1])


def test_quota_capping():
    q = selection.quota(50, [100, 2])
    assert q[1] <= 2 and sum(q) == 50


def test_hash_golden():
    assert selection.h("fit", "bloodmnist", 0) == \
        __import__("hashlib").sha256(b"adaptcal|fit|bloodmnist|0").hexdigest()
    assert selection.call_seed("bloodmnist", 7, "pixelate", 1) == int.from_bytes(
        __import__("hashlib").sha256(b"bloodmnist|7|pixelate|1").digest()[:4], "little")


def test_take_is_hash_ordered_and_complete():
    labels = np.array([0, 1] * 50)
    got = selection.take("fit", "x", np.arange(100), labels, 2, 10, "fit")
    assert len(got) == 10 and set(labels[got]) == {0, 1}
    want0 = sorted([i for i in range(100) if labels[i] == 0], key=lambda i: selection.h("fit", "x", i))[:5]
    assert set(want0) <= set(got.tolist())


def test_test_halves_disjoint_and_failure():
    labels = np.array([0, 1, 2] * 40)
    a, b = selection.test_halves("x", np.arange(120), labels, 3)
    assert len(a) == 60 and len(b) == 60 and not set(a) & set(b)
    bad = np.array([0] * 20 + [1])
    with pytest.raises(selection.SelectionError):
        selection.test_halves("x", np.arange(21), bad, 2)


def test_rotation_balance_and_distinct():
    names = [f"c{j}" for j in range(7)]
    rot = selection.rotation("x", np.arange(70), names)
    for cs in rot.values():
        assert len(set(cs)) == 5
    for k in range(5):
        cells = np.bincount([names.index(cs[k]) for cs in rot.values()], minlength=7)
        assert cells.max() - cells.min() <= 1


def test_rehearsal_disjoint():
    labels = np.repeat(np.arange(4), 1000)
    s0 = selection.rehearsal("x", np.arange(4000), labels, 4)
    assert [len(s0[t]) for t in ("s0fit", "s0sel", "s0test")] == [1999, 500, 300]
    assert not (set(s0["s0fit"]) & set(s0["s0sel"])) and not (set(s0["s0sel"]) & set(s0["s0test"]))


# ---------------------------------------------------------------- npz streaming

@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_npz_stream_matches_np_load(tmp_path, compression, monkeypatch):
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, (37, 9, 9, 3), dtype=np.uint8)
    labels = rng.integers(0, 5, (37, 1)).astype(np.uint8)
    p = tmp_path / "x.npz"
    with zipfile.ZipFile(p, "w", compression=compression) as zf:
        for name, arr in (("train_images", imgs), ("train_labels", labels)):
            buf = io.BytesIO()
            np.save(buf, arr)
            zf.writestr(f"{name}.npy", buf.getvalue())
    monkeypatch.setattr("adaptcal_data.npz_stream.CHUNK_BYTES", 500)  # force many chunks
    ref = np.load(p)
    assert np.array_equal(read_small(str(p), "train_labels"), ref["train_labels"])
    got = dict(iter_rows(str(p), "train_images"))
    assert np.array_equal(np.stack([got[i] for i in range(37)]), ref["train_images"])
    sub = dict(iter_rows(str(p), "train_images", [36, 3, 3, 20]))
    assert sorted(sub) == [3, 20, 36] and all(np.array_equal(sub[i], imgs[i]) for i in sub)


# ---------------------------------------------------------------- render

def test_box_render_golden():
    img = np.zeros((224, 224), dtype=np.uint8)
    img[:112] = 200
    out = render(img)
    assert out.shape == (64, 64) and out.dtype == np.uint8
    assert out[0, 0] == 200 and out[-1, -1] == 0
    rgb = np.full((224, 224, 3), 7, dtype=np.uint8)
    assert np.all(render(rgb) == 7) and render(rgb).shape == (64, 64, 3)
    with pytest.raises(TypeError):
        render(img.astype(np.float32))


# ---------------------------------------------------------------- dedup

def test_dedup_groups_and_eligibility():
    a, b = np.zeros((2, 2), np.uint8), np.ones((2, 2), np.uint8)
    hashes = {("train", 0): dedup.image_hash(a), ("test", 5): dedup.image_hash(a), ("test", 6): dedup.image_hash(b)}
    groups = dedup.duplicate_groups(hashes)
    assert groups == [[("test", 5), ("train", 0)]]
    assert dedup.ineligible(groups) == {("test", 5), ("train", 0)}


def test_near_duplicate_rates():
    ref = np.arange(20, dtype=float).reshape(5, 4)
    ev = np.vstack([ref[:2], ref[2:3] + 1e-9, ref[3:4] + 100])
    r = dedup.near_duplicate_rates(ref, ev)
    assert r["0"] == 0.5 and r["1e-06"] == 0.75 and r["0.001"] == 0.75


# ---------------------------------------------------------------- writer

def _rows(n, channels=1):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        split = ("train", "val", "test")[i % 3]
        rows.append(write.Row(f"{split}-{i:06d}", split, split, i, i % 2, "none", 0, "x",
                              rng.integers(0, 256, (64, 64) if channels == 1 else (64, 64, 3), dtype=np.uint8)))
    return rows


def test_columns_and_order():
    cols = write.pixel_columns(3)
    assert cols[:4] == ["px_r00_c00_k0", "px_r00_c00_k1", "px_r00_c00_k2", "px_r00_c01_k0"]
    assert cols == sorted(cols) and len(cols) == 12288


def test_parquet_deterministic_and_rowmeta(tmp_path):
    import pyarrow.parquet as pq

    rows = write.sort_rows(_rows(30, 3))
    assert [r.split for r in rows] == sorted([r.split for r in rows], key=write.SPLIT_ORDER.get)
    t = write.build_table(rows, 3)
    p1, p2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    write.write_parquet(t, str(p1))
    write.write_parquet(write.build_table(rows, 3), str(p2))
    assert p1.read_bytes() == p2.read_bytes()
    back = pq.read_table(p1)
    assert back.column_names[:3] == ["image_uid", "split", "label"] and back.schema.metadata is None
    meta = write.rowmeta_bytes(rows).decode().splitlines()
    assert meta[0].startswith("row,image_uid") and meta[1].startswith("1,")
    third = meta[3].split(",")
    assert third[1] == back.column("image_uid")[2].as_py()
    px = np.array([back.column(c)[2].as_py() for c in write.pixel_columns(3)], dtype=np.uint8)
    assert np.array_equal(px, rows[2].pixels.reshape(-1))


# ---------------------------------------------------------------- corruption API calling convention

needs_api = pytest.mark.skipif(not HAS_API, reason="corruption API not installed")


@needs_api
def test_severity_index_maps_k_minus_one(monkeypatch):
    from adaptcal_data import corrupt
    from adaptcal_data.corrupt import CORRUPTIONS_DS

    seen = []
    c = CORRUPTIONS_DS["bloodmnist"]["brightness_up"]
    orig = type(c).apply

    def spy(self, img, severity=-1, augmentation=False):
        seen.append(self.severity_params[severity])
        return orig(self, img, severity, augmentation)

    monkeypatch.setattr(type(c), "apply", spy)
    img = np.full((224, 224, 3), 100, np.uint8)
    corrupt.apply("bloodmnist", img, "brightness_up", 1, 0)
    corrupt.apply("bloodmnist", img, "brightness_up", 5, 0)
    assert seen == [c.severity_params[0], c.severity_params[4]]
    with pytest.raises(ValueError):
        corrupt.apply("bloodmnist", img, "brightness_up", 6, 0)


@needs_api
def test_grey_rgb_roundtrip_identity():
    from PIL import Image

    g = np.random.default_rng(3).integers(0, 256, (224, 224), dtype=np.uint8)
    back = np.array(Image.fromarray(np.array(Image.fromarray(g).convert("RGB"))).convert("L"))
    assert np.array_equal(back, g)


@needs_api
def test_impulse_noise_seeded_per_call():
    from adaptcal_data import corrupt

    rng = np.random.default_rng(5)
    a = rng.integers(60, 200, (224, 224), dtype=np.uint8)
    b = rng.integers(60, 200, (224, 224), dtype=np.uint8)
    s_a = selection.call_seed("organamnist", 1, "impulse_noise", 3)
    s_b = selection.call_seed("organamnist", 2, "impulse_noise", 3)
    out1 = corrupt.apply("organamnist", a, "impulse_noise", 3, s_a)
    out2 = corrupt.apply("organamnist", a, "impulse_noise", 3, s_a)
    assert np.array_equal(out1, out2)
    mask_a = out1 != a  # channels are hit independently, so grey outputs are rarely exactly 0 or 255
    mask_b_out = corrupt.apply("organamnist", b, "impulse_noise", 3, s_b)
    mask_b = mask_b_out != b
    assert mask_a.any() and not np.array_equal(mask_a, mask_b)


@needs_api
@pytest.mark.parametrize("flag", ["bloodmnist", "octmnist", "tissuemnist", "organamnist", "pathmnist", "dermamnist",
                                  "retinamnist"])
def test_every_corruption_deterministic_uint8(flag):
    from adaptcal_data import corrupt

    rgb = flag in ("bloodmnist", "pathmnist", "dermamnist", "retinamnist")
    img = np.random.default_rng(9).integers(0, 256, (224, 224, 3) if rgb else (224, 224), dtype=np.uint8)
    for name in corrupt.corruption_names(flag):
        for k in (1, 5):
            s = selection.call_seed(flag, 0, name, k)
            x, y = corrupt.apply(flag, img, name, k, s), corrupt.apply(flag, img, name, k, s)
            assert x.dtype == np.uint8 and x.shape == img.shape and np.array_equal(x, y), (flag, name, k)


# ---------------------------------------------------------------- task table vs the medmnist package

def test_task_table_matches_medmnist_info():
    info = pytest.importorskip("medmnist.info").INFO
    from adaptcal_data import datasets

    for t in datasets.TASKS.values():
        d = info[t.flag]
        assert d["n_channels"] == t.n_channels and d["n_samples"] == t.n_samples and d["license"] == t.license
        assert d["MD5_224"] == t.md5_224 and d["url_224"] == t.url_224
        assert tuple(d["label"][str(k)] for k in range(len(d["label"]))) == t.labels
    assert datasets.get("organa").n_samples["train"] == 34561
