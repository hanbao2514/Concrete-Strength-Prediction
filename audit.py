"""独立从原表和折外预测核对分组、增长量、消融与重抽样区间。"""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DIGEST = "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4"


def close(left, right):
    np.testing.assert_allclose(left, right, rtol=1e-9, atol=1e-9)


def verify_intervals(out, loss, groups, filename):
    # 用抽样频数矩阵重算成对区间，而不是调用 analysis.py 的汇总函数。
    loss = loss.copy()
    loss["group"] = groups
    by = loss.groupby("group")
    totals, counts = by.sum(), by.size().to_numpy()
    n = len(counts)
    rng = np.random.default_rng(2026)
    freq = np.array([np.bincount(rng.integers(n, size=n), minlength=n)
                     for _ in range(10000)])
    for row in pd.read_csv(out / filename).itertuples():
        diff = (totals[row.model] - totals[row.ref]).to_numpy()
        draws = (freq @ diff) / (freq @ counts)
        close([diff.sum()/counts.sum(), *np.percentile(draws, [2.5, 97.5])],
              [row.MAE_diff, row.low, row.high])
    print(filename, n, "groups, 10000 paired bootstrap resamples: OK")


def audit(out):
    def read(name):
        return pd.read_csv(out / (name + ".csv"))
    xls = ROOT / "data" / "Concrete_Data.xls"
    assert hashlib.sha256(xls.read_bytes()).hexdigest() == DIGEST
    source = pd.read_excel(xls, engine="xlrd")
    assert source.shape == (1030, 9) and not source.isna().any().any()
    unique = source.drop_duplicates()
    rec = read("records")
    close(unique.to_numpy(), rec.iloc[:, 4:].to_numpy())
    close(unique.index + 2, rec.excel_row)
    assert rec["id"].tolist() == list(range(1005))
    assert len(unique.iloc[:, :8].drop_duplicates()) == 996
    # 独立使用按百万分之一 kg/m³ 放大的整数重建相近关系，排除浮点阈值误差。
    recipes = rec.iloc[:, 4:11].drop_duplicates().sort_values(list(rec.columns[4:11]))
    close(rec.iloc[:, 4:11], recipes.to_numpy()[rec.mix])
    x = (recipes.to_numpy()*1e6).round().astype(np.int64)
    close(x/1e6, recipes.to_numpy())
    dist = np.max(np.abs(x[:, None] - x[None, :]), axis=2)
    component_ids = {}
    for tol, mode, expected in [(0,"exact",428),(.5,"tol0.5",329),(1,"near",315),(2,"tol2",311)]:
        ids = np.arange(len(x))
        for i, j in zip(*np.where(np.triu(dist <= tol*1e6, k=1))):
            ids[ids == ids[j]] = ids[i]
        assert len(np.unique(ids)) == expected
        component_ids[mode] = ids[rec.mix]
    assigned = pd.DataFrame({"original": rec.group, "rebuilt": component_ids["near"]})
    assert assigned.drop_duplicates().shape == (315,2)
    print("Workbook, cleaning and connected components: OK")

    pred = read("predictions").merge(rec, on="id", validate="many_to_one")
    for name, ids in component_ids.items():
        block = pred.loc[pred.split == name].copy()
        block["component"] = ids[block.id]
        assert block.groupby(["seed","component"]).fold.nunique().max() == 1
    scores = read("metrics").set_index(["split", "model"])
    for key, b in pred.groupby(["split","model"]):
        close([mean_absolute_error(b.MPa, b.pred), root_mean_squared_error(b.MPa,b.pred),
               r2_score(b.MPa,b.pred), b.near_seen.mean()],
              scores.loc[key, ["MAE","RMSE","R2","seen"]].to_numpy())

    primary = pred[pred.split == "near"]
    all_pred = primary.pivot(index=["seed","id"], columns="model", values="pred")
    ids = all_pred.index.get_level_values("id")
    loss = all_pred.sub(rec.MPa.to_numpy()[ids], axis=0).abs()
    verify_intervals(out, loss, rec.group.to_numpy()[ids], "paired.csv")

    obs = rec.pivot_table(index="mix", columns="day", values="MPa", aggfunc="mean")
    paired = obs[[7,28]].dropna()
    assert len(paired) == 115
    target = paired[28] - paired[7]
    assert target.min() > 0
    assert np.histogram(target, bins=np.arange(0,36,5))[0].tolist() == [7,26,53,18,8,1,2]
    assert int((obs.notna().sum(axis=1)>1).sum()) == 182
    changes = [np.diff(a.dropna().to_numpy()) for _,a in obs.iterrows()]
    assert len(np.concatenate(changes)) == 568 and (np.concatenate(changes)<0).sum() == 6
    c = read("curves")
    subset = c[c.mix.isin(paired.index)].copy()
    subset["growth"] = subset["28"] - subset["7"]
    subset["truth"] = subset.mix.map(target)
    subset["error"] = (subset.growth - subset.truth).abs()
    err = subset.pivot(index=["seed","mix"], columns="model", values="error")
    group = rec.groupby("mix").group.first()
    verify_intervals(out, err, group.loc[err.index.get_level_values("mix")].to_numpy(), "paired_growth.csv")
    stats = read("shape").set_index("model")
    for model, block in c.groupby("model"):
        g = block[["3","7","14","28","56","90","180","365"]].to_numpy()
        delta = g[:,1:] - g[:,:-1]
        close([err[model].mean(),(delta < -1e-8).sum(),(delta < -1).sum(),(g < 0).sum()],
              stats.loc[model,["growth_mae","drops","drops_gt1","negatives"]].to_numpy())
    d28 = primary.loc[primary.day==28].copy()
    d28["multi"] = d28.mix.isin(obs.index[obs.count(axis=1)>1])
    at = read("at28").set_index(["model","multi"])
    for key, block in d28.groupby(["model","multi"]):
        close([len(block),mean_absolute_error(block.MPa,block.pred)],at.loc[key,["n","MAE"]].to_numpy())
    print("Performance, growth, curves and 28-day subgroups: OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", nargs="?", type=Path, default=ROOT / "results")
    audit(parser.parse_args().out)
