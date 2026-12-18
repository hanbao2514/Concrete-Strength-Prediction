"""两层 tanh 网络。用 NumPy 实现前向传播、反向传播和 Adam。"""
import numpy as np

KNOTS = np.array([1, 3, 7, 14, 28, 56, 90, 180, 365])
SEEDS = (17, 43, 89)
L2 = 2e-4
EPOCHS = 300
BATCH = 64


def basis(days):
    """在 log(天数) 轴上分段线性插值，28 天处所有增量项均为零。"""
    u = np.log(KNOTS)
    def ramps(t):
        return np.clip((np.log(t)[:, None] - u[:-1]) / np.diff(u), 0., 1.)
    return ramps(np.asarray(days)) - ramps(np.array([28]))


def features(x, kind):
    if kind == "raw":
        return x
    if kind == "log":
        return np.column_stack([x[:, :7], np.log(x[:, 7])])
    return x[:, :7]


def initialize(rng, kind):
    curve = kind in ("free", "mono")
    widths = [7 if curve else 8, 32, 16, len(KNOTS) if curve else 1]
    params = []
    for a, b in zip(widths, widths[1:]):
        w = rng.normal(0., np.sqrt(2 / (a + b)), (a, b))
        params.extend([w, np.zeros(b)])
    return params


def forward(params, x, r, kind):
    w1, b1, w2, b2, w3, b3 = params
    a = np.tanh(x @ w1 + b1)
    h = np.tanh(a @ w2 + b2)
    z = h @ w3 + b3
    if kind in ("raw", "log"):
        return z[:, 0], (a, h, np.ones_like(z))
    # 两个增量分支在 s=0 处取值和斜率一致。free 使用 mono 的切线，
    # 故各区间增量可为负，而 mono 的增量由 softplus 保持非负。
    s = z[:, 1:]
    if kind == "mono":
        d = np.logaddexp(0., s - 1.5)
        slope = np.exp(-np.logaddexp(0., 1.5 - s))
    else:
        slope = 1 / (1 + np.exp(1.5))
        d = np.logaddexp(0., -1.5) + slope * s
    deriv = np.column_stack([np.ones(len(x)), r * slope])
    return z[:, 0] + (r * d).sum(axis=1), (a, h, deriv)


def loss_grad(params, x, r, y, kind):
    pred, (a, h, deriv) = forward(params, x, r, kind)
    err = pred - y
    loss = np.mean(err**2) + L2 * sum((w*w).sum() for w in params[::2])
    dz = (2 / len(x)) * err[:, None] * deriv
    dh = (dz @ params[4].T) * (1 - h*h)
    da = (dh @ params[2].T) * (1 - a*a)
    grads = []
    for inp, delta, weight in zip((x, a, h), (da, dh, dz), params[::2]):
        grads.extend([inp.T @ delta + 2 * L2 * weight, delta.sum(axis=0)])
    return loss, grads


def fit_predict(x, y, query, kind, seed):
    """所有标准化参数只在训练折估计，预测后还原到 MPa。"""
    rng = np.random.default_rng(seed)
    f = features(x, kind)
    mean, scale = f.mean(axis=0), f.std(axis=0)
    scale[scale == 0] = 1.
    f = (f - mean) / scale
    target = (y - y.mean()) / y.std()
    r = basis(x[:, 7])
    params = initialize(rng, kind)
    m = [np.zeros_like(w) for w in params]
    v = [np.zeros_like(w) for w in params]
    step = 0
    for epoch in range(EPOCHS):
        lr = .003 if epoch < 200 else .0006
        idx = rng.permutation(len(y))
        for start in range(0, len(y), BATCH):
            j = idx[start:start + BATCH]
            _, grads = loss_grad(params, f[j], r[j], target[j], kind)
            step += 1
            for k, g in enumerate(grads):
                m[k] = .9 * m[k] + .1 * g
                v[k] = .999 * v[k] + .001 * g*g
                params[k] -= lr * (m[k] / (1 - .9**step)) / (
                    np.sqrt(v[k] / (1 - .999**step)) + 1e-8)
    q = (features(query, kind) - mean) / scale
    z, _ = forward(params, q, basis(query[:, 7]), kind)
    return y.mean() + y.std() * z
