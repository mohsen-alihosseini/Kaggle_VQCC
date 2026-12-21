"""Exhaustive search over sigma-invariant form sets for symmetric multiplication algorithms in F_{4^n} over F_4.

A symmetric algorithm with forms a_1..a_R exists iff every multiplication slice T_k (a symmetric n x n matrix over
F4) lies in span{a_r a_r^T} (outputs c_r are then solved linearly). This enumerates every set of R projective forms
that is a union of projective sigma-orbits (sigma: x -> x^4), of any orbit sizes, and tests the span condition.

    python brute_orbits.py --n 6 --f 1 0 0 1 1 2 --R 13
"""

from __future__ import annotations

import argparse
import itertools
import time
from collections import Counter

import numpy as np
from numba import njit

from brute_661 import I4, M4, reduce_basis, reduce_vec
from sat_orbit import frob_matrix, inv4, matmul4
from sat_rank import MUL4, tensor


@njit(cache=True)
def contains(rows, W, mul, inv):
    basis, piv = reduce_basis(rows, mul, inv)
    for k in range(W.shape[0]):
        r = reduce_vec(W[k], basis, piv, mul)
        for j in range(r.shape[0]):
            if r[j]:
                return False
    return True


def partitions(R, sizes, counts):
    """multisets of orbit sizes (each size s used at most counts[s] times) summing to R"""
    sizes = sorted(sizes, reverse=True)
    out = []

    def rec(i, rem, cur):
        if rem == 0:
            out.append(tuple(cur))
            return
        if i == len(sizes):
            return
        s = sizes[i]
        for m in range(min(counts[s], rem // s), -1, -1):
            rec(i + 1, rem - m * s, cur + [s] * m)
    rec(0, R, [])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--f", type=int, nargs="+", required=True)
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--max-combos", type=float, default=5e8)
    args = ap.parse_args()
    n, f, R = args.n, args.f, args.R
    S = frob_matrix(n, f)
    Si = inv4(S)
    T = tensor(4, n, f)
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    W = np.array([[T[i][j][k] for i, j in pairs] for k in range(n)], np.uint8)

    def norm(a):
        nz = next(x for x in a if x)
        iv = [0, 1, 3, 2][nz]
        return tuple(MUL4[iv][x] for x in a)

    forms = [co for co in itertools.product(range(4), repeat=n) if any(co) and next(x for x in co if x) == 1]
    seen, orbits = set(), []
    for a in forms:
        if a in seen:
            continue
        orb, cur = [], a
        while cur not in orb:
            orb.append(cur)
            cur = norm(matmul4([list(cur)], Si)[0])
        seen.update(orb)
        orbits.append(orb)
    sym = lambda a: np.array([MUL4[a[i]][a[j]] for i, j in pairs], np.uint8)
    by_size = {}
    for o in orbits:
        by_size.setdefault(len(o), []).append(np.array([sym(a) for a in o], np.uint8))
    cnt = {s: len(v) for s, v in by_size.items()}
    print(f"n={n}: {len(forms)} projective forms in {len(orbits)} sigma-orbits, sizes {dict(sorted(Counter(len(o) for o in orbits).items()))}")
    total_hits = 0
    for parts in partitions(R, list(cnt), cnt):
        c = Counter(parts)
        ncomb = 1
        for s, m in c.items():
            from math import comb
            ncomb *= comb(cnt[s], m)
        if ncomb > args.max_combos:
            print(f"  type {parts}: {ncomb:.3g} combinations, skipped")
            continue
        t0 = time.time()
        hits = 0
        choices = [list(itertools.combinations(range(cnt[s]), m)) for s, m in c.items()]
        sizes = list(c)
        for pick in itertools.product(*choices):
            rows = np.concatenate([by_size[s][i] for s, idxs in zip(sizes, pick) for i in idxs])
            if contains(rows, W, M4, I4):
                hits += 1
                if hits <= 3:
                    print(f"    HIT type {parts}: orbits {pick}")
        total_hits += hits
        print(f"  type {parts}: {ncomb} combinations, {hits} schemes ({time.time() - t0:.1f}s)", flush=True)
    print(f"R={R}: {total_hits} sigma-invariant symmetric form sets")


if __name__ == "__main__":
    main()
