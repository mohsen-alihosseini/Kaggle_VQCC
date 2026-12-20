"""GF(2^12) of the DQI task (modulus x^12+x^6+x^4+x+1 = 0x1053, alpha = x, recovered from recorded inputs) and a
kickmix-free mirror of the verifier's shot sampler, for local classical analysis (kickmix.so needs Python 3.13)."""
from __future__ import annotations

import json
import math

import numpy as np

DEG, POLY, ORDER = 12, 0x1053, 4095
M, N, R = 4095, 70, 2016

ANTILOG = np.zeros(ORDER, np.int64)
x = 1
for k in range(ORDER):
    ANTILOG[k] = x
    x <<= 1
    if x & 0x1000:
        x ^= POLY
LOG = np.full(ORDER + 1, -1, np.int64)
LOG[ANTILOG] = np.arange(ORDER)
assert len(set(ANTILOG.tolist())) == ORDER


def mul(a, b):
    if a == 0 or b == 0:
        return 0
    return int(ANTILOG[(LOG[a] + LOG[b]) % ORDER])


def inv(a):
    return int(ANTILOG[(-LOG[a]) % ORDER])


def pw(a, e):
    if a == 0:
        return 0 if e else 1
    return int(ANTILOG[(LOG[a] * e) % ORDER])


def optimal_dqi_weights(m=M, max_errors=N // 2, degree=DEG, r=R):
    q = 1 << degree
    k = np.arange(max_errors + 1, dtype=np.float64)
    off = np.sqrt(k[1:] * (m - k[1:] + 1))
    d = (q - 2 * r) / math.sqrt(r * (q - r))
    _, vecs = np.linalg.eigh(np.diag(k * d) + np.diag(off, 1) + np.diag(off, -1))
    w = np.abs(vecs[:, -1])
    return w / np.linalg.norm(w)


def sample_shots(rng, num_shots):
    """Mirror of verify_submission_dqi.sample_shots, also returning (positions, values) per shot."""
    weight_probs = optimal_dqi_weights() ** 2
    max_value = (1 << DEG) - 1
    weights = rng.choice(len(weight_probs), size=num_shots, p=weight_probs)
    mbuc = rng.integers(0, max_value, size=(num_shots, M), endpoint=True, dtype=np.int64)
    syn = np.zeros((num_shots, N), dtype=np.int64)
    errs = [([], [])] * num_shots
    rows = np.arange(1, N + 1, dtype=np.int64)[:, None]
    for shot in np.flatnonzero(weights):
        k = int(weights[shot])
        pos = rng.choice(M, size=k, replace=False)
        vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
        exps = (LOG[vals][None, :] + rows * pos[None, :]) % ORDER
        syn[shot] = np.bitwise_xor.reduce(ANTILOG[exps], axis=1)
        errs[shot] = (pos.tolist(), vals.tolist())
    return syn, mbuc, errs


def syndromes(pos, vals):
    return [int(np.bitwise_xor.reduce([mul(v, pw(2, (i + 1) * p)) for p, v in zip(pos, vals)])) if pos else 0
            for i in range(N)]


def batch(fails_json, seed=99, batch=256):
    """The dump batch of dqi_trace_compare.py: recorded value failures first, then rng(seed) shots."""
    d = json.load(open(fails_json))
    fails = []
    for salt, s in d['salts'].items():
        fails += [f for f in s['failures'] if f['kind'] == 'value']
    fails = fails[:16]
    syn, mb, errs = sample_shots(np.random.default_rng(seed), batch)
    errs = list(errs)
    for k, f in enumerate(fails):
        syn[k] = f['syndromes']
        errs[k] = (f['positions'], f['values'])
    return syn, errs, len(fails)


# Polynomials: lists of coefficients, low degree first.
def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)]


def pscale(a, c, shift=0):
    return [0] * shift + [mul(c, x) for x in a]


def peval(a, xv):
    r = 0
    for c in reversed(a):
        r = mul(r, xv) ^ c
    return r


def bm(S):
    """Berlekamp-Massey over GF(2^12): returns (C, L, discrepancies, (C,B,L) after every step)."""
    C, B, L, m, b = [1], [1], 0, 1, 1
    ds, hist = [], []
    for n in range(len(S)):
        d = S[n]
        for i in range(1, L + 1):
            if i < len(C):
                d ^= mul(C[i], S[n - i])
        ds.append(d)
        if d == 0:
            m += 1
        elif 2 * L <= n:
            T = C[:]
            C = padd(C, pscale(B, mul(d, inv(b)), m))
            L, B, b, m = n + 1 - L, T, d, 1
        else:
            C = padd(C, pscale(B, mul(d, inv(b)), m))
            m += 1
        hist.append((C[:], B[:], L))
    while len(C) > 1 and C[-1] == 0:
        C.pop()
    return C, L, ds, hist
