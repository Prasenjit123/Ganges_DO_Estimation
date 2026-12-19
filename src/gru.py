"""A small GRU for pooled correction of both DO extrema (NumPy, float64)."""
import numpy as np


def init(seed, features, width):
    rng = np.random.default_rng(seed)
    n = features + width
    return [rng.normal(0, n**-.5, (n, 2*width)), np.zeros(2*width),
            rng.normal(0, n**-.5, (n, width)), np.zeros(width),
            rng.normal(0, .2/np.sqrt(width), (width, 2)), np.zeros(2)]


def forward(w, x):
    """x has dimensions (observations, steps, features)."""
    gate, bg, wc, bc, out, bo = w
    h = np.zeros((len(x), out.shape[0]))
    cache = []
    for xt in x.transpose(1, 0, 2):
        a = np.concatenate([xt, h], axis=1)
        z, r = np.split(1 / (1 + np.exp(-(a @ gate + bg))), 2, axis=1)
        b = np.concatenate([xt, r * h], axis=1)
        c = np.tanh(b @ wc + bc)
        cache.append((h, a, z, r, b, c))
        h = h + z * (c - h)
    return h @ out + bo, (cache, h)


def backward(w, memo, grad):
    gate, bg, wc, bc, out, bo = w
    layers, h = memo
    g = [np.zeros_like(v) for v in w]
    g[4] = h.T @ grad
    g[5] = grad.sum(0)
    dh = grad @ out.T
    m = h.shape[1]
    for prev, a, z, r, b, c in reversed(layers):
        dz = dh * (c - prev)
        dc = dh * z * (1 - c*c)
        g[2] += b.T @ dc
        g[3] += dc.sum(0)
        drh = dc @ wc[-m:].T
        dp = np.concatenate([dz * z * (1-z), drh * prev * r * (1-r)], axis=1)
        g[0] += a.T @ dp
        g[1] += dp.sum(0)
        dh = dh*(1-z) + drh*r + dp @ gate[-m:].T
    return g


def train(x, residuals, seed, width=6, steps=40, lr=.02, l2=.01, delta=1.):
    """Full-batch Adam, robust pseudo-Huber loss, L2 on weights."""
    w = init(seed, x.shape[-1], width)
    m = [np.zeros_like(v) for v in w]
    v = [np.zeros_like(a) for a in w]
    for t in range(1, steps+1):
        p, cache = forward(w, x)
        e = p - residuals
        grad = e / (residuals.size * np.sqrt(1 + (e / delta)**2))
        for i, g in enumerate(backward(w, cache, grad)):
            if i % 2 == 0:
                g += l2 * w[i]
            m[i] = .9*m[i] + .1*g
            v[i] = .999*v[i] + .001*g*g
            w[i] -= lr * (m[i] / (1-.9**t)) / (np.sqrt(v[i] / (1-.999**t)) + 1e-8)
    return w
