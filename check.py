"""快速自检，检查反向传播、分组边界和结果能否从逐条预测重算。"""
import argparse
from pathlib import Path
import numpy as np
from experiment import data, split_ids, groups, SPLITS, ROOT
from model import features, basis, initialize, loss_grad, KNOTS
from scipy.spatial.distance import cdist
import pandas as pd


def test_grad():
    rng = np.random.default_rng(100)
    q = rng.normal(size=(12, 8))
    q[:, 7] = [1, 3, 5, 7, 9, 14, 28, 56, 70, 90, 180, 365]
    y = rng.normal(size=len(q))
    for kind in ["raw", "log", "free", "mono"]:
        f = features(q, kind)
        f = (f-f.mean(0))/f.std(0)
        params = initialize(rng, kind)
        def loss():
            return loss_grad(params, f, basis(q[:, 7]), y, kind)
        _, grads = loss()
        eps = 1e-5
        errors = []
        for w, g in zip(params, grads):
            for i in range(w.size):
                old = w.flat[i]
                w.flat[i] = old + eps
                above = loss()[0]
                w.flat[i] = old - eps
                below = loss()[0]
                w.flat[i] = old
                errors.append(abs(g.flat[i] - (above - below)/(2*eps)))
        print(kind, "max gradient error:", max(errors))
        assert max(errors) < 1e-6
    np.testing.assert_allclose(np.diff(basis(KNOTS), axis=0), np.eye(8))
    assert not basis([28]).any()


def test_results(out):
    x, y, excel, mixes, mid, gid = data()
    rec = pd.read_csv(out / "records.csv")
    np.testing.assert_allclose(rec.iloc[:, 4:], np.c_[x, y])
    np.testing.assert_array_equal(rec.excel_row, excel)
    np.testing.assert_array_equal(rec.mix, mid)
    np.testing.assert_array_equal(rec.group, gid)
    scores = pd.read_csv(out / "metrics.csv").set_index(["split", "model"])
    p = pd.read_csv(out / "predictions.csv")
    required = {"ridge", "trees", "iso", "raw", "log", "free", "mono"}
    modes = {"random", "exact", "tol0.5", "near", "tol2"}
    assert set(p.split) == modes
    for mode in modes:
        assert set(p[p.split == mode].model) == (required if mode == "near" else {"mono", "trees"})
    assert np.isfinite(p.pred).all()
    for (mode, name), d in p.groupby(["split", "model"]):
        assert len(d) == len(y) * 3
        assert set(d.seed) == set(SPLITS)
        for seed, one in d.groupby("seed"):
            a = one.sort_values("id")
            np.testing.assert_array_equal(a.id, np.arange(len(y)))
            ids = {"near": gid, "random": np.arange(len(y)), "exact": mid,
                   "tol0.5": groups(mixes, .5)[mid], "tol2": groups(mixes, 2.)[mid]}[mode]
            np.testing.assert_array_equal(a.fold, split_ids(ids, seed))
            for k in range(1, 6):
                b = a.fold.to_numpy() == k
                np.testing.assert_array_equal(a.near_seen.to_numpy()[b], np.isin(gid[b], gid[~b]))
                if mode != "random":
                    tol = {"near": 1, "exact": 0, "tol0.5": .5, "tol2": 2}[mode]
                    assert cdist(x[b, :7], x[~b, :7], "chebyshev").min() > tol
        err = d.pred.to_numpy() - y[d.id.to_numpy()]
        score = scores.loc[(mode, name)]
        np.testing.assert_allclose([abs(err).mean(), np.sqrt(np.mean(err**2)), 1 - np.mean(err**2)/y.var()],
                                   [score.MAE, score.RMSE, score.R2])
    c = pd.read_csv(out / "curves.csv")
    t = c.melt(id_vars=["seed", "fold", "model", "mix"], var_name="day", value_name="grid")
    t.day = t.day.astype(int)
    d = p[p.split == "near"].merge(rec, on="id")
    joined = d.merge(t, on=["seed", "fold", "model", "mix", "day"], validate="many_to_one")
    assert len(joined) == np.isin(x[:, 7], KNOTS).sum() * 3 * 7
    np.testing.assert_allclose(joined.grid, joined.pred, atol=1e-8)
    for name in ["mono", "iso"]:
        grid = c[c.model == name].iloc[:, 4:].to_numpy()
        assert np.diff(grid, axis=1).min() >= -1e-8
    print("Data, splits, predictions, metrics and curves checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", nargs="?", type=Path, default=ROOT / "results")
    test_grad()
    test_results(parser.parse_args().out)
