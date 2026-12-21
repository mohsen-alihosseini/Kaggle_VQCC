"""Exact pruned search for symmetric rank-R multiplication algorithms in F_{2^n} over F_2 whose form set is invariant
under the Frobenius power phi^s (phi: x -> x^2).

Over F2 the forms are nonzero vectors a, the rank-1 symmetric matrices a a^T are written on the n(n+1)/2
upper-triangular coordinates (diagonal = a_i). A symmetric algorithm exists iff the slice space W lies in
span{a_r a_r^T}; modulo W the images must span <= R - n dims. Depth-first over orbits, pruned on that bound.

    python dfs_sym2.py --n 12 --mod 4179 --R 41 --s 1
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
from numba import njit


@njit(cache=True)
def reduce_into(basis, piv, nb, new):
    """Insert GF(2) row vectors (uint64 words) into a reduced basis; returns new count."""
    W = new.shape[1]
    for t in range(new.shape[0]):
        w = new[t].copy()
        for l in range(nb):
            c = piv[l]
            if (w[c >> 6] >> np.uint64(c & 63)) & np.uint64(1):
                for j in range(W):
                    w[j] ^= basis[l, j]
        h = -1
        for j in range(W):
            if w[j]:
                x = w[j]
                b = 0
                while not (x & np.uint64(1)):
                    x >>= np.uint64(1)
                    b += 1
                h = j * 64 + b
                break
        if h < 0:
            continue
        for l in range(nb):
            if (basis[l, h >> 6] >> np.uint64(h & 63)) & np.uint64(1):
                for j in range(W):
                    basis[l, j] ^= w[j]
        basis[nb] = w
        piv[nb] = h
        nb += 1
    return nb


@njit(cache=True)
def dfs(orb_imgs, orb_size, orb_off, R, maxdim, Wb, Wp, nW, hits, max_hits):
    no = orb_size.shape[0]
    Wd = orb_imgs.shape[1]
    maxdepth = R + 1
    cap = maxdim + 16
    bases = np.zeros((maxdepth + 1, cap, Wd), np.uint64)
    pivs = np.zeros((maxdepth + 1, cap), np.int64)
    nbs = np.zeros(maxdepth + 1, np.int64)
    terms = np.zeros(maxdepth + 1, np.int64)
    choice = np.full(maxdepth + 1, -1, np.int64)
    depth = 0
    nh = 0
    visited = 0
    while depth >= 0:
        choice[depth] += 1
        o = choice[depth]
        if o >= no:
            depth -= 1
            continue
        if terms[depth] + orb_size[o] > R:
            continue
        b = bases[depth + 1]
        p = pivs[depth + 1]
        nb = nbs[depth]
        for i in range(nb):
            b[i] = bases[depth, i]
            p[i] = pivs[depth, i]
        nb = reduce_into(b, p, nb, orb_imgs[orb_off[o]:orb_off[o] + orb_size[o]])
        visited += 1
        if nb > maxdim:
            continue
        t = terms[depth] + orb_size[o]
        if t == R:
            if nh < max_hits:
                for d in range(depth + 1):
                    hits[nh, d] = choice[d]
                hits[nh, depth + 1] = -1
            nh += 1
            continue
        nbs[depth + 1] = nb
        terms[depth + 1] = t
        choice[depth + 1] = o
        depth += 1
    return nh, visited


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--mod", type=int, required=True)
    ap.add_argument("--R", type=int, required=True)
    ap.add_argument("--s", type=int, default=1)
    args = ap.parse_args()
    n, mod, R = args.n, args.mod, args.R

    def mulmod(x, y):
        r = 0
        for i in range(n):
            if y >> i & 1:
                r ^= x << i
        for k in range(2 * n - 2, n - 1, -1):
            if r >> k & 1:
                r ^= mod << (k - n)
        return r

    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    P = len(pairs)
    Wd = (P + 63) // 64

    def pack(bits):
        v = np.zeros(Wd, np.uint64)
        for i, b in enumerate(bits):
            if b:
                v[i >> 6] |= np.uint64(1) << np.uint64(i & 63)
        return v

    # slices: (xy)_k = sum_{i,j} x_i y_j [t^i t^j]_k -> symmetric matrix, upper-triangular coords
    prod = [[mulmod(1 << i, 1 << j) for j in range(n)] for i in range(n)]
    Wrows = np.array([pack([(prod[i][j] >> k) & 1 for i, j in pairs]) for k in range(n)], np.uint64)
    Wb = np.zeros((n + 4, Wd), np.uint64)
    Wp = np.zeros(n + 4, np.int64)
    nW = reduce_into(Wb, Wp, 0, Wrows)
    assert nW == n
    # Frobenius phi^s on forms: a(x) -> a(phi^-s x). Use matrix of phi: column i = coords of t^(2i)
    def apply_phi_inv_form(a):
        # (a o phi^-1)(x) = a(phi^-1 x); compute via: form value on basis e_j is a(phi^-1(t^j))
        out = 0
        for j in range(n):
            y = phi_inv[j]
            if bin(a & y).count("1") & 1:
                out |= 1 << j
        return out
    # phi^-1(t^j) = (t^j)^(2^(n-1))
    def pw2(x, e):
        for _ in range(e):
            x = mulmod(x, x)
        return x
    phi_inv = [pw2(1 << j, (n - args.s % n) % n if False else 0) for j in range(n)]
    # phi^-s = phi^(n-s)
    phi_inv = [pw2(1 << j, (n - args.s) % n) for j in range(n)]
    seen = set()
    orbits = []
    for a in range(1, 1 << n):
        if a in seen:
            continue
        orb, cur = [], a
        while cur not in orb:
            orb.append(cur)
            cur = apply_phi_inv_form(cur)
        seen.update(orb)
        orbits.append(orb)

    def sym(a):
        return pack([((a >> i) & (a >> j)) & 1 for i, j in pairs])

    def reduce_W(v):
        w = v.copy()
        for l in range(nW):
            c = Wp[l]
            if (w[c >> 6] >> np.uint64(c & 63)) & np.uint64(1):
                w ^= Wb[l]
        return w

    imgs, size, off = [], [], []
    for o in orbits:
        off.append(len(imgs))
        size.append(len(o))
        imgs += [reduce_W(sym(a)) for a in o]
    print(f"n={n} R={R} group phi^{args.s}: {len(orbits)} orbits, sizes {dict(sorted(Counter(size).items()))}", flush=True)
    hits = np.full((200000, R + 2), -1, np.int64)
    t0 = time.time()
    nh, visited = dfs(np.array(imgs, np.uint64), np.array(size, np.int64), np.array(off, np.int64), R, R - n,
                      Wb, Wp, nW, hits, 200000)
    print(f"candidate unions with image dim <= {R - n}: {nh} (visited {visited}, {time.time() - t0:.1f}s)", flush=True)
    good = 0
    for h in hits[:min(nh, 200000)]:
        sel = [o for o in h if o >= 0]
        mats = np.array([sym(a) for o in sel for a in orbits[o]], np.uint64)
        Bb = np.zeros((len(mats) + 4, Wd), np.uint64)
        Bp = np.zeros(len(mats) + 4, np.int64)
        rk = reduce_into(Bb, Bp, 0, mats)
        test = reduce_into(Bb.copy(), Bp.copy(), rk, Wrows)
        if test == rk:
            if rk < R:
                print(f"  !! contains W with rank {rk} < {R}")
            good += 1
            if good <= 3:
                print("  SCHEME orbit sizes", [len(orbits[o]) for o in sel], "rank", rk)
    print(f"verified schemes: {good}")


if __name__ == "__main__":
    main()
