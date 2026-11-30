"""Synthetic tests for the per-image descriptors and the row-local featurizer."""

from __future__ import annotations

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")

import featurize  # noqa: E402
from adaptcal import descriptors as D  # noqa: E402


def table(imgs: np.ndarray, ids=None) -> pa.Table:
    n, _, _, c = imgs.shape
    flat = imgs.reshape(n, -1)
    cols = {"record_id": pa.array(ids or [f"a:{i + 1}" for i in range(n)])}
    for j, name in enumerate(featurize.pixel_names(c)):
        cols[name] = pa.array(flat[:, j].astype(np.uint8))
    return pa.table(cols)


def rand_imgs(n=12, c=3, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 64, 64, c), dtype=np.uint8)


# ---------------------------------------------------------------- descriptor golden values

def test_constant_image():
    img = np.full((64, 64, 1), 100, np.uint8)
    v = dict(zip(D.names(1), D.describe(img), strict=True))
    assert v["mom0_mean"] == 100 and v["mom0_std"] == 0 and v["mom0_skew"] == 0 and v["mom0_kurt"] == 0
    assert v["hist0_06"] == 1.0 and v["grad_00"] == 1.0 and v["lbp_8"] == 1.0
    assert v["glcm_d1_a000_contrast"] == 0 and v["glcm_d1_a000_energy"] == 1.0
    assert v["glcm_d2_a135_correlation"] == 1.0 and v["glcm_d1_a090_homogeneity"] == 1.0


def test_ramp_and_checkerboard():
    ramp = np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1))[..., None]
    v = dict(zip(D.names(1), D.describe(ramp), strict=True))
    assert v["mom0_mean"] == pytest.approx(126.0) and v["mom0_p50"] == pytest.approx(126.0)
    assert v["mom0_skew"] == pytest.approx(0.0, abs=1e-12)
    # vertical neighbours are identical -> 90 degree contrast 0, correlation 1
    assert v["glcm_d1_a090_contrast"] == 0 and v["glcm_d1_a090_correlation"] == pytest.approx(1.0)
    checker = (np.indices((64, 64)).sum(0) % 2 * 255).astype(np.uint8)[..., None]
    w = dict(zip(D.names(1), D.describe(checker), strict=True))
    assert w["glcm_d1_a000_contrast"] == pytest.approx(49.0) and w["glcm_d1_a000_correlation"] == pytest.approx(-1.0)
    assert w["glcm_d1_a045_contrast"] == 0 and w["glcm_d2_a000_contrast"] == 0
    assert w["hist0_00"] == 0.5 and w["hist0_15"] == 0.5


def test_glcm_hand_computed():
    q = np.array([[0, 0, 1], [1, 2, 2]])
    m = D.glcm(q, 0, 1, levels=3)
    pairs = np.zeros((3, 3))
    for a, b in ((0, 0), (0, 1), (1, 2), (2, 2)):
        pairs[a, b] += 1
        pairs[b, a] += 1
    assert np.array_equal(m, pairs / pairs.sum())
    m45 = D.glcm(q, -1, 1, levels=3)  # pixel (1,c) with (0,c+1)
    p45 = np.zeros((3, 3))
    for a, b in ((1, 0), (2, 1)):
        p45[a, b] += 1
        p45[b, a] += 1
    assert np.array_equal(m45, p45 / p45.sum())


def test_chromaticity_black_pixels_finite():
    img = np.zeros((64, 64, 3), np.uint8)
    v = dict(zip(D.names(3), D.describe(img), strict=True))
    assert v["chroma_r"] == pytest.approx(1 / 3) and np.all(np.isfinite(D.describe(img)))


def test_names_unique_and_counts():
    assert len(set(D.names(3))) == len(D.names(3)) == 3 * 25 + 12 + 10 + 32 + 3
    assert len(D.names(1)) == 25 + 12 + 10 + 32


# ---------------------------------------------------------------- featurizer contract

@pytest.mark.parametrize("c", [1, 3])
def test_row_locality(c):
    imgs = rand_imgs(c=c)
    t = table(imgs)
    full = featurize.featurize(t, "blood")
    perm = np.random.default_rng(1).permutation(len(imgs))
    shuffled = featurize.featurize(t.take(pa.array(perm)), "blood")
    assert shuffled.equals(full.take(pa.array(perm)))
    single = featurize.featurize(t.slice(5, 1), "blood")
    assert single.equals(full.slice(5, 1))
    renamed = featurize.featurize(t.set_column(0, "record_id", pa.array([f"x{i}" for i in range(len(imgs))])), "blood")
    assert renamed.drop(["record_id"]).equals(full.drop(["record_id"]))


def test_column_order_and_types():
    out = featurize.featurize(table(rand_imgs(n=2)), None)
    names = out.column_names
    assert names[0] == "record_id" and names[1] == "px_r00_c00_k0"
    assert names[-1] == "hc_chroma_b" and all(out.schema.field(n).type == pa.float64() for n in names[1:])


def test_unexpected_columns_raise():
    t = table(rand_imgs(n=2)).append_column("label", pa.array([0, 1]))
    with pytest.raises(ValueError, match="unexpected"):
        featurize.featurize(t, None)
    with pytest.raises(ValueError, match="unknown dataset"):
        featurize.featurize(table(rand_imgs(n=2)), "nope")


def test_drop_applied_per_dataset(monkeypatch):
    monkeypatch.setitem(featurize.DROP, "blood", ("hc_lbp_9", "px_r00_c00_k0"))
    t = table(rand_imgs(n=2))
    assert "px_r00_c00_k0" not in featurize.featurize(t, "blood").column_names
    assert "hc_lbp_9" not in featurize.featurize(t, "blood").column_names
    assert "px_r00_c00_k0" in featurize.featurize(t, "path").column_names


def test_main_writes_one_file(tmp_path):
    import pyarrow.parquet as pq

    pq.write_table(table(rand_imgs(n=3, c=1)), tmp_path / "in.parquet")
    out = tmp_path / "out"
    out.mkdir()
    assert featurize.main(["featurize.py", str(tmp_path / "in.parquet"), str(out), "oct"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["features.parquet"]
