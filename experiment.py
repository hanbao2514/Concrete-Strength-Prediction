"""从 UCI 原始 XLS 重建分组，训练各模型并保存折外预测。"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
from pathlib import Path
import zipfile
import numpy as np
import xlrd
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components
from scipy.optimize import isotonic_regression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed
from model import fit_predict, features, SEEDS, KNOTS

ROOT = Path(__file__).resolve().parent
ZIP = ROOT / "data" / "uci.zip"
XLS = ROOT / "data" / "Concrete_Data.xls"
SHA = "dad85d14de8aee4e07479daa774e6b569a313715b71a3b92c95a07cf91c2c9a7"
MODELS = ("ridge", "trees", "raw", "log", "free", "mono")
SPLITS = (2026, 2027, 2028)


def write_csv(path, cols, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)


def groups(mixes, tol):
    # 单链连接，连通分量只作分折标识，模型输入仍用原数值。
    return connected_components(cdist(mixes, mixes, "chebyshev") <= tol,
                                directed=False)[1]


def data():
    if hashlib.sha256(ZIP.read_bytes()).hexdigest() != SHA:
        raise ValueError("原始数据包摘要不符。请核对 data/uci.zip。")
    source = XLS.read_bytes()
    with zipfile.ZipFile(ZIP) as z:
        if z.read("Concrete_Data.xls") != source:
            raise ValueError("独立 XLS 与 UCI 数据包中的工作簿不一致。请恢复原文件。")
    sheet = xlrd.open_workbook(file_contents=source).sheet_by_index(0)
    raw = np.array([sheet.row_values(i) for i in range(1, sheet.nrows)])
    assert raw.shape == (1030, 9) and np.isfinite(raw).all()
    keep = np.sort(np.unique(raw, axis=0, return_index=True)[1])
    a = raw[keep]
    mix, mid = np.unique(a[:, :7], axis=0, return_inverse=True)
    gid = groups(mix, 1.)[mid]
    assert (len(a), len(mix), len(np.unique(gid))) == (1005, 428, 315)
    return a[:, :8], a[:, 8], keep + 2, mix, mid, gid


def split_ids(keys, seed):
    """随机打乱分组后均分成五份，每组仅测试一次。"""
    fold = np.zeros(len(keys), int)
    for i, (_, test) in enumerate(KFold(5, shuffle=True, random_state=seed).split(np.unique(keys)), 1):
        fold[np.isin(keys, np.unique(keys)[test])] = i
    assert np.all(fold)
    return fold


def predict(kind, x, y, q):
    if kind == "ridge":
        scaler = StandardScaler()
        fit = scaler.fit_transform(features(x, "log"))
        return Ridge(alpha=1).fit(fit, y).predict(scaler.transform(features(q, "log")))
    return np.mean([fit_predict(x, y, q, kind, s) for s in SEEDS], axis=0)


def trees(x, y, q, project):
    forest = ExtraTreesRegressor(n_estimators=300, random_state=17, n_jobs=1).fit(x, y)
    yield "trees", forest.predict(q)
    if project:
        # 在整天网格上对模型输出做等权保序回归，不使用任何测试标签。
        recipes, idx = np.unique(q[:, :7], axis=0, return_inverse=True)
        days = np.arange(1, 366)
        grid = np.column_stack([np.repeat(recipes, len(days), axis=0), np.tile(days, len(recipes))])
        daily = forest.predict(grid).reshape(-1, len(days))
        adjusted = np.array([isotonic_regression(row).x for row in daily])
        yield "iso", adjusted[idx, q[:, 7].astype(int) - 1]


def one_fold(mode, seed, k, fold, x, y, mix, mid, gid):
    train, test = fold != k, fold == k
    seen = np.isin(gid[test], gid[train])
    if mode == "near":
        assert not seen.any()
    test_mids = np.unique(mid[test])
    grid = np.column_stack([np.repeat(mix[test_mids], len(KNOTS), axis=0),
                            np.tile(KNOTS, len(test_mids))])
    q = np.vstack([x[test], grid]) if mode == "near" else x[test]
    rows, curves = [], []
    def outputs():
        for kind in MODELS if mode == "near" else ("trees", "mono"):
            if kind == "trees":
                yield from trees(x[train], y[train], q, mode == "near")
            else:
                yield kind, predict(kind, x[train], y[train], q)
    for kind, p in outputs():
        n = test.sum()
        assert np.isfinite(p).all()
        rows.extend((mode, seed, k, kind, i, int(hit), pred)
                    for i, hit, pred in zip(np.where(test)[0], seen, p[:n]))
        if mode == "near":
            curves.extend((seed, k, kind, i, *line)
                          for i, line in zip(test_mids, p[n:].reshape(-1, len(KNOTS))))
    return rows, curves


def run(out, jobs):
    x, y, excel, mix, mid, gid = data()
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "records.csv",
              "id,excel_row,mix,group,cement,slag,fly_ash,water,superplasticizer,coarse,fine,day,MPa".split(","),
              ((i, excel[i], mid[i], gid[i], *row, y[i]) for i, row in enumerate(x)))
    tasks = []
    for mode, key in (("near", gid), ("exact", mid), ("random", np.arange(len(y))),
                      ("tol0.5", groups(mix, .5)[mid]), ("tol2", groups(mix, 2.)[mid])):
        for seed in SPLITS:
            fold = split_ids(key, seed)
            tasks.extend(delayed(one_fold)(mode, seed, k, fold, x, y, mix, mid, gid) for k in range(1, 6))
    result = Parallel(n_jobs=jobs, verbose=10)(tasks)
    write_csv(out / "predictions.csv", "split,seed,fold,model,id,near_seen,pred".split(","),
              (row for rows, _ in result for row in rows))
    write_csv(out / "curves.csv", ["seed", "fold", "model", "mix", *KNOTS],
              (row for _, curves in result for row in curves))
    from analysis import summarize
    summarize(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "rerun")
    args = parser.parse_args()
    run(args.out, args.jobs)
