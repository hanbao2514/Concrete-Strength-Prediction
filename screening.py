"""报告表 5 和第 6 章。用已有折外预测模拟试配筛选，无须重新训练。

在项目根目录执行 python screening.py，输出到 screening_results/。
复核重新训练的结果可执行 python screening.py --source rerun --out screening_rerun。
候选只要求有 7、28 天两端的记录。每个近似配方组保留 mix 编号最小者，
先以同一测试折内的预测增量排序，实测值只用于事后计分。并列按 mix 升序。

summary.csv 的 all 对应表 5。precision 为 15 个测试折的平均命中率，
selected_gain 是入选者的平均实测增长量，random_precision、random_gain 为
等概率无放回抽取的期望。single_measure 在选代表前排除端点有重复测量的配方。
by_fold.csv 可逐折复查。ranks.csv 含配方号、组号、预测与实测增量和名次。
增量单位均为 MPa。附加复核只扩展预测名单，评价目标始终为实测前五。
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = ["trees", "iso", "raw", "log", "free", "mono"]
BUDGETS = (3, 5, 7)


def prepare(source):
    records = pd.read_csv(source / "records.csv")
    growth = pd.read_csv(source / "growth.csv")
    curves = pd.read_csv(source / "curves.csv")
    keys = ["seed", "model", "mix"]
    raw = records[records.day.isin([7, 28])]
    actual = raw.pivot_table(index="mix", columns="day", values="MPa", aggfunc="mean")
    actual = actual[[7, 28]].dropna()
    repeated = raw.loc[raw.duplicated(["mix", "day"], keep=False), "mix"].unique()
    ids = records[["mix", "group"]].drop_duplicates()
    assert ids.mix.is_unique and len(actual) == 115
    g = growth.merge(curves[keys + ["fold", "7", "28"]], on=keys, validate="one_to_one")
    g = g.merge(ids, on="mix", validate="many_to_one")
    assert len(g) == len(growth) == 115 * 7 * 3
    assert g.groupby(["seed", "group"]).fold.nunique().max() == 1
    np.testing.assert_allclose(g.dp, g["28"] - g["7"], atol=1e-8)
    np.testing.assert_allclose(g.dy, g.mix.map(actual[28] - actual[7]), atol=1e-8)
    # 岭回归同一折预测增量恒定，无法按配方排序。另报均匀随机抽取的理论期望。
    ridge = g[g.model == "ridge"].groupby(["seed", "fold"]).dp
    assert (ridge.max() - ridge.min()).max() < 1e-8
    return g[g.model.isin(MODELS)].copy(), repeated


def evaluate(data, scenario):
    summaries, ranks = [], []
    for (seed, fold, model), part in data.groupby(["seed", "fold", "model"]):
        candidates = part.sort_values("mix").drop_duplicates("group", keep="first").copy()
        n = len(candidates)
        assert n >= max(BUDGETS)
        for col in ("dp", "dy"):
            # 仅在排名时把浮点运算产生的极小差异视为并列，均值使用原值。
            candidates[col + "_rank"] = candidates[col].round(9).rank(
                method="first", ascending=False).astype(int)
        candidates["scenario"] = scenario
        ranks.append(candidates)
        for k in BUDGETS:
            chosen = candidates[candidates.dp_rank <= k]
            truth = candidates[candidates.dy_rank <= k]
            hits = int((chosen.dy_rank <= k).sum())
            assert len(chosen) == len(truth) == k
            summaries.append(dict(scenario=scenario, model=model, seed=seed,
                                  fold=fold, k=k, candidates=n, hits=hits,
                                  precision=hits/k, random_precision=k/n,
                                  selected_gain=chosen.dy.mean(), random_gain=candidates.dy.mean(),
                                  ideal_gain=truth.dy.mean()))
    detail = pd.concat(ranks, ignore_index=True)
    return pd.DataFrame(summaries), detail


def run(source, out):
    g, repeated = prepare(source)
    # 敏感性分析只改变评分候选池，不重新拟合模型。
    parts = [evaluate(g, "all"), evaluate(g[~g.mix.isin(repeated)], "single_measure")]
    folds = pd.concat([item[0] for item in parts], ignore_index=True)
    ranks = pd.concat([item[1] for item in parts], ignore_index=True)
    assert not ranks.duplicated(["scenario", "model", "seed", "group"]).any()
    assert ranks[ranks.scenario == "all"].groupby(["model", "seed"]).size().eq(108).all()
    assert folds.groupby(["scenario", "seed", "fold", "k"]).candidates.nunique().eq(1).all()
    assert folds.groupby(["scenario", "seed", "fold", "k"]).ideal_gain.nunique().eq(1).all()
    stats = folds.groupby(["scenario", "k", "model"], as_index=False).agg(
        trials=("seed", "size"), hits=("hits", "sum"), precision=("precision", "mean"),
        random_precision=("random_precision", "mean"), selected_gain=("selected_gain","mean"),
        random_gain=("random_gain","mean"), ideal_gain=("ideal_gain","mean"))
    assert stats.trials.eq(15).all()
    stats["slots"] = stats.trials * stats.k
    stats["gain_above_random"] = stats.selected_gain - stats.random_gain
    stats["gap_to_ideal"] = stats.ideal_gain - stats.selected_gain
    assert stats.gap_to_ideal.min() >= -1e-9
    out.mkdir(exist_ok=True, parents=True)
    stats.to_csv(out / "summary.csv", index=False)
    folds.to_csv(out / "by_fold.csv", index=False)
    columns = ["scenario","model","seed","fold","mix","group","dp","dy","dp_rank","dy_rank"]
    ranks[columns].sort_values(columns[:4] + ["dp_rank"]).to_csv(out / "ranks.csv", index=False)
    print(stats[(stats.scenario == "all") & (stats.k == 5)].round(4).to_string(index=False))
    # 保持目标为实测前五，检查每轮追加第六名能覆盖多少个遗漏。
    demo = ranks[(ranks.scenario == "all") & (ranks.model == "mono")]
    extra = demo[demo.dp_rank == 6]
    assert len(extra) == 15
    hits = int(((demo.dp_rank <= 5) & (demo.dy_rank <= 5)).sum())
    n_extra = int((extra.dy_rank <= 5).sum())
    print(f"Mono: observed top-five recovered {hits}/75; with rank 6 added "
          f"{hits + n_extra}/75 ({n_extra} additional hits from {len(extra)} extra trials).")
    print("7 or 28 day repeated readings, mix IDs:", sorted(map(int,repeated)))
    print("Full results:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "screening_results")
    args = parser.parse_args()
    run(args.source, args.out)
