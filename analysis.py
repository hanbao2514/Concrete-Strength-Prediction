"""基于已保存的预测重新计算报告指标，不必重新训练。"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def metrics(d):
    err = d.pred - d.MPa
    return dict(n=len(d), MAE=err.abs().mean(), RMSE=np.sqrt((err**2).mean()),
                R2=1 - (err**2).sum() / ((d.MPa - d.MPa.mean())**2).sum(),
                bias=err.mean(), P90=err.abs().quantile(.9), seen=d.near_seen.mean())


def by(d, cols):
    return pd.DataFrame([dict(zip(cols, name), **metrics(block)) for name, block in d.groupby(cols)])


def summarize(out):
    rec = pd.read_csv(out / "records.csv")
    p = pd.read_csv(out / "predictions.csv").merge(rec, on="id", validate="many_to_one")
    curves = pd.read_csv(out / "curves.csv")
    assert len(p) == len(rec) * 3 * 15
    assert not p.duplicated(["split", "seed", "model", "id"]).any()
    assert len(curves) == 428 * 3 * 7
    assert not curves.duplicated(["seed", "model", "mix"]).any()
    main = p[p.split == "near"].copy()
    assert main.groupby(["seed", "group"]).fold.nunique().max() == 1
    assert not main.near_seen.any()
    summary = by(p, ["split", "model"])
    summary.to_csv(out / "metrics.csv", index=False)
    by(p, ["split", "model", "seed"]).to_csv(out / "by_repeat.csv", index=False)
    by(p, ["split", "model", "seed", "fold"]).to_csv(out / "by_fold.csv", index=False)
    main["band"] = pd.cut(main.day, [0, 7, 27, 28, 90, 365], labels=["1-7", "8-27", "28", "29-90", "91-365"])
    by(main, ["model", "band"]).to_csv(out / "by_age.csv", index=False)
    main["multi"] = main.groupby("mix").day.transform("nunique") > 1
    by(main[main.day == 28], ["model", "multi"]).to_csv(out / "at28.csv", index=False)
    print(summary.round(4).to_string(index=False))

    # 先对同一配方、同一龄期的不同观测取均值，再计算相邻观测对与 7 至 28 天增量。
    pairs, growth = [], []
    for (model, seed, mix), d in main.groupby(["model", "seed", "mix"]):
        u = d.groupby("day")[["MPa", "pred"]].mean().sort_index()
        days = u.index.to_numpy()
        values = u.to_numpy()
        for i, (dy, dp) in enumerate(np.diff(values, axis=0)):
            pairs.append((model, seed, mix, days[i], days[i+1], dy, dp))
        if 7 in days and 28 in days:
            dy, dp = u.loc[28] - u.loc[7]
            growth.append((model, seed, mix, dy, dp))
    pairs = pd.DataFrame(pairs, columns=["model", "seed", "mix", "from", "to", "dy", "dp"])
    growth = pd.DataFrame(growth, columns=["model", "seed", "mix", "dy", "dp"])
    pairs.to_csv(out / "adjacent.csv", index=False)
    growth.to_csv(out / "growth.csv", index=False)
    assert len(pairs) == 568*21 and len(growth) == 115*21
    grid_days = [3, 7, 14, 28, 56, 90, 180, 365]
    shape = []
    for model, d in curves.groupby("model"):
        delta = np.diff(d[[str(x) for x in grid_days]].to_numpy(), axis=1)
        down = delta < -1e-8
        z = pairs[pairs.model == model]
        g = growth[growth.model == model]
        shape.append(dict(model=model, drops=down.sum(), drops_gt1=(delta < -1).sum(), comparisons=down.size,
                          negatives=(d[[str(x) for x in grid_days]].to_numpy()<0).sum(),
                          curve_drop_rate=down.any(axis=1).mean(), drop_rate=down.mean(),
                          observed_drops=(z.dp < -1e-8).sum(), observed_n=len(z),
                          growth_mae=(g.dp - g.dy).abs().mean(), growth_bias=(g.dp - g.dy).mean()))
    shape = pd.DataFrame(shape)
    assert shape[shape.model.isin(["mono","iso"])].drops.sum() == 0
    print(shape.round(4).to_string(index=False))
    shape.to_csv(out / "shape.csv", index=False)

    # 固定折外预测，按近似配方组做配对有放回重抽样，保留组内所有记录和三次划分。
    main["ae"] = (main.pred - main.MPa).abs()
    e = main.groupby(["group", "model"]).ae.sum().unstack()
    size = main[main.model == "mono"].groupby("group").size().to_numpy()
    ids = np.random.default_rng(2026).integers(0, len(size), (10000, len(size)))
    denom = size[ids].sum(axis=1)
    comparisons = []
    for a, b in [("mono", "free"), ("mono", "log"), ("mono", "trees"), ("mono","iso"), ("log", "raw")]:
        diff = (e[a] - e[b]).to_numpy()
        boots = diff[ids].sum(axis=1) / denom
        comparisons.append((a, b, diff.sum()/size.sum(), *np.quantile(boots, [.025, .975])))
    ci = pd.DataFrame(comparisons, columns=["model", "ref", "MAE_diff", "low", "high"])
    print(ci.round(4).to_string(index=False))
    ci.to_csv(out / "paired.csv", index=False)
    growth["ae"] = (growth.dp - growth.dy).abs()
    growth["group"] = growth.mix.map(rec.groupby("mix").group.first())
    e = growth.groupby(["group", "model"]).ae.sum().unstack()
    size = growth[growth.model == "mono"].groupby("group").size().to_numpy()
    ids = np.random.default_rng(2026).integers(0, len(size), (10000, len(size)))
    comp = []
    for b in ["free", "log", "trees", "iso"]:
        diff = (e["mono"] - e[b]).to_numpy()
        boots = diff[ids].sum(axis=1) / size[ids].sum(axis=1)
        comp.append(("mono", b, diff.sum()/size.sum(), *np.quantile(boots, [.025, .975])))
    pd.DataFrame(comp, columns=ci.columns).to_csv(out / "paired_growth.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", nargs="?", type=Path, default=Path(__file__).resolve().parent / "results")
    summarize(parser.parse_args().out)
