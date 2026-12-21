"""Exhaustive search for asymmetric Frobenius-invariant schemes of type n + n + 1 for F_{4^n} over F_4 (R = 2n + 1).

A scheme with pairs (a_r, b_r) exists iff the slice space W lies in span{a_r b_r^T}. Modulo W (quotient Q), the
2n + 1 rank-1 images must span <= n + 1 dims with the 2n + 1 matrices independent. For a sigma-orbit O of pairs and
a sigma-fixed pair f, Y(O, f) = span of images of O and f is sigma-invariant; two orbits O1, O2 (with the same f)
form a scheme iff the images of O2 lie in Y(O1, f), which for dim Y = n + 1 on both sides means Y(O1, f) = Y(O2, f).
So: canonicalize Y(O, f) (reduced row echelon form), hash, and verify every collision exactly. Orbits whose
Y(O, f) has dimension < n + 1 are tested directly against all others.

    python hash_661.py --n 6 --f 1 0 0 1 1 2
"""

from __future__ import annotations

import argparse
import itertools
import time
from collections import defaultdict

import numpy as np
from numba import njit, prange

from brute_661 import I4, M4, reduce_basis, reduce_vec
from sat_orbit import frob_matrix, inv4, matmul4
from sat_rank import MUL4, tensor


@njit(cache=True)
def rref(rows, mul, inv):
    """Fully reduced row echelon form over F4 (canonical for the row space)."""
    R, piv = reduce_basis(rows, mul, inv)
    return R, piv


@njit(cache=True)
def all_images(F, Wb, Wp, mul):
    nf, n = F.shape
    D = n * n
    out = np.zeros((nf, nf, D), np.uint8)
    v = np.zeros(D, np.uint8)
    for a in range(nf):
        for b in range(nf):
            for i in range(n):
                for j in range(n):
                    v[i * n + j] = mul[F[a, i], F[b, j]]
            out[a, b] = reduce_vec(v, Wb, Wp, mul)
    return out


@njit(cache=True)
def pair_orbits(nxt):
    nf = nxt.shape[0]
    seen = np.zeros((nf, nf), np.bool_)
    maxo = nf * nf
    orb_list = np.full((maxo, 8, 2), -1, np.int64)
    orb_len = np.zeros(maxo, np.int64)
    no = 0
    orb_id = np.zeros((nf, nf), np.int64)
    for a in range(nf):
        for b in range(nf):
            if seen[a, b]:
                continue
            x, y, L = a, b, 0
            while not seen[x, y]:
                seen[x, y] = True
                orb_id[x, y] = no
                orb_list[no, L, 0] = x
                orb_list[no, L, 1] = y
                L += 1
                x, y = nxt[x], nxt[y]
            orb_len[no] = L
            no += 1
    return orb_id, orb_list[:no], orb_len[:no]


@njit(cache=True)
def orbit_spans(IMG, orb_list, idx, vf, n, mul, inv):
    D = IMG.shape[2]
    canon = np.zeros((idx.shape[0], n + 1, D), np.uint8)
    dims = np.zeros(idx.shape[0], np.int64)
    rows = np.zeros((n + 1, D), np.uint8)
    for t in range(idx.shape[0]):
        o = idx[t]
        for k in range(n):
            rows[k] = IMG[orb_list[o, k, 0], orb_list[o, k, 1]]
        rows[n] = vf
        R, piv = reduce_basis(rows, mul, inv)
        dims[t] = R.shape[0]
        for i in range(R.shape[0]):
            canon[t, i] = R[i]
    return canon, dims


@njit(cache=True)
def _coord(L, H, j):
    return ((L >> j) & 1) | (((H >> j) & 1) << 1)


@njit(cache=True)
def _smul(c, L, H):
    """(L + H w) times the F4 scalar c (codes 1, w = 2, w^2 = 3), on bit planes."""
    if c == 1:
        return L, H
    if c == 2:
        return H, L ^ H
    return L ^ H, L


@njit(cache=True)
def pack_planes(IMG):
    nf = IMG.shape[0]
    D = IMG.shape[2]
    PL = np.zeros((nf, nf), np.int64)
    PH = np.zeros((nf, nf), np.int64)
    for a in range(nf):
        for b in range(nf):
            L = 0
            H = 0
            for j in range(D):
                v = IMG[a, b, j]
                if v & 1:
                    L |= 1 << j
                if v & 2:
                    H |= 1 << j
            PL[a, b] = L
            PH[a, b] = H
    return PL, PH


@njit(cache=True)
def _insert(L, H, bL, bH, bp, nb):
    """Reduce (L, H) against the semi-reduced basis; append if independent. Returns new count."""
    for l in range(nb):
        c = _coord(L, H, bp[l])
        if c:
            sL, sH = _smul(c, bL[l], bH[l])
            L ^= sL
            H ^= sH
    m = L | H
    if m == 0:
        return nb
    j = 0
    while not (m >> j) & 1:
        j += 1
    c = _coord(L, H, j)
    ci = 1 if c == 1 else (3 if c == 2 else 2)      # inverses: 1 -> 1, w -> w^2, w^2 -> w
    L, H = _smul(ci, L, H)
    bL[nb] = L
    bH[nb] = H
    bp[nb] = j
    return nb + 1


@njit(cache=True, parallel=True)
def cross_low(PL, PH, QL, QH, orb_list, low_idx, all_idx, fp0, fp1, n, out, K):
    """For each low-dim orbit O1, count orbits O2 with dim span(O1, O2, f) <= n + 1 modulo W, and keep (up to K)
    those whose 2n + 1 matrices contain W: full rank - rank modulo W == n (= dim W)."""
    nlow = low_idx.shape[0]
    counts = np.zeros(nlow, np.int64)
    hits = np.zeros(nlow, np.int64)
    fL = PL[fp0, fp1]
    fH = PH[fp0, fp1]
    for t in prange(nlow):
        o1 = low_idx[t]
        bL = np.zeros(2 * n + 4, np.int64)
        bH = np.zeros(2 * n + 4, np.int64)
        bp = np.zeros(2 * n + 4, np.int64)
        nb0 = _insert(fL, fH, bL, bH, bp, 0)
        for k in range(n):
            nb0 = _insert(PL[orb_list[o1, k, 0], orb_list[o1, k, 1]], PH[orb_list[o1, k, 0], orb_list[o1, k, 1]],
                          bL, bH, bp, nb0)
        for u in range(all_idx.shape[0]):
            o2 = all_idx[u]
            if o2 == o1:
                continue
            nb = nb0
            ok = True
            for k in range(n):
                nb = _insert(PL[orb_list[o2, k, 0], orb_list[o2, k, 1]], PH[orb_list[o2, k, 0], orb_list[o2, k, 1]],
                             bL, bH, bp, nb)
                if nb > n + 1:
                    ok = False
                    break
            if ok:
                counts[t] += 1
                cL = np.zeros(2 * n + 4, np.int64)
                cH = np.zeros(2 * n + 4, np.int64)
                cp = np.zeros(2 * n + 4, np.int64)
                r = _insert(QL[fp0, fp1], QH[fp0, fp1], cL, cH, cp, 0)
                for k in range(n):
                    r = _insert(QL[orb_list[o1, k, 0], orb_list[o1, k, 1]], QH[orb_list[o1, k, 0], orb_list[o1, k, 1]],
                                cL, cH, cp, r)
                    r = _insert(QL[orb_list[o2, k, 0], orb_list[o2, k, 1]], QH[orb_list[o2, k, 0], orb_list[o2, k, 1]],
                                cL, cH, cp, r)
                if r - nb == n:
                    if hits[t] < K:
                        out[t, hits[t]] = o2
                    hits[t] += 1
    return counts, hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--f", type=int, nargs="+", required=True)
    ap.add_argument("--all-cross", action="store_true", help="positive control: cross-check every orbit pair")
    args = ap.parse_args()
    n, f = args.n, args.f
    S = frob_matrix(n, f)
    Si = inv4(S)
    T = tensor(4, n, f)
    D = n * n
    Wm = np.array([[T[i][j][k] for i in range(n) for j in range(n)] for k in range(n)], np.uint8)
    Wb, Wp = reduce_basis(Wm, M4, I4)
    assert Wb.shape[0] == n

    def norm(a):
        nz = next(x for x in a if x)
        iv = [0, 1, 3, 2][nz]
        return tuple(MUL4[iv][x] for x in a)

    forms = [co for co in itertools.product(range(4), repeat=n) if any(co) and next(x for x in co if x) == 1]
    fid = {a: i for i, a in enumerate(forms)}
    nxt = np.array([fid[norm(matmul4([list(a)], Si)[0])] for a in forms], np.int64)
    fixed = [i for i in range(len(forms)) if nxt[i] == i]
    print(f"{len(forms)} forms, {len(fixed)} sigma-fixed", flush=True)
    F = np.array(forms, np.uint8)

    nf = len(forms)
    IMG = all_images(F, Wb, Wp, M4)                       # (nf, nf, D) images modulo W
    # orbits of pairs under sigma (numba)
    orb_id, orb_list, orb_len = pair_orbits(nxt)
    full_idx = np.nonzero(orb_len == n)[0]
    print(f"{orb_len.shape[0]} pair orbits, {full_idx.shape[0]} of size {n}", flush=True)
    fixed_pairs = [(a, b) for a in fixed for b in fixed]
    PL, PH = pack_planes(IMG)
    FULL = np.zeros_like(IMG)                             # unreduced rank-1 matrices a b^T
    for x in range(nf):
        for y in range(nf):
            FULL[x, y] = np.array([M4[F[x][i], F[y][j]] for i in range(n) for j in range(n)], np.uint8)
    QL, QH = pack_planes(FULL)
    t0 = time.time()
    found = 0
    for fp in fixed_pairs:
        vf = IMG[fp[0], fp[1]].copy()
        canon, dims = orbit_spans(IMG, orb_list, full_idx, vf, n, M4, I4)
        table = defaultdict(list)
        low = []
        for t in range(full_idx.shape[0]):
            if dims[t] == n + 1:
                table[canon[t].tobytes()].append(int(full_idx[t]))
            else:
                low.append(int(full_idx[t]))
        coll = [v for v in table.values() if len(v) > 1]
        npairs = sum(len(v) * (len(v) - 1) // 2 for v in coll)
        for grp in coll:
            for i1, i2 in itertools.combinations(grp, 2):
                mats = [tuple(orb_list[i1, k]) for k in range(n)] + [tuple(orb_list[i2, k]) for k in range(n)] + [fp]
                rows = np.array([[M4[F[x][i], F[y][j]] for i in range(n) for j in range(n)] for x, y in mats], np.uint8)
                Rb, Rp = reduce_basis(rows, M4, I4)
                ok = all(not reduce_vec(Wm[k], Rb, Rp, M4).any() for k in range(n))
                if ok:
                    found += 1
                    if found <= 3:
                        print("  SCHEME:", [(forms[x], forms[y]) for x, y in mats])
        low_a = full_idx.astype(np.int64) if args.all_cross else np.array(low, np.int64)
        K = 64
        out = np.full((low_a.shape[0], K), -1, np.int64)
        cnt, hit = cross_low(PL, PH, QL, QH, orb_list, low_a, full_idx.astype(np.int64), fp[0], fp[1], n, out, K)
        ncross = int(cnt.sum())
        print(f"   low-dim cross check: kernel hits {int(hit.sum())}")
        for t in range(low_a.shape[0]):
            for u in range(min(int(hit[t]), K)):
                i1, i2 = int(low_a[t]), int(out[t, u])
                mats = [tuple(orb_list[i1, k]) for k in range(n)] + [tuple(orb_list[i2, k]) for k in range(n)] + [fp]
                rows = np.array([[M4[F[x][i], F[y][j]] for i in range(n) for j in range(n)] for x, y in mats], np.uint8)
                Rb, Rp = reduce_basis(rows, M4, I4)
                if all(not reduce_vec(Wm[k], Rb, Rp, M4).any() for k in range(n)):
                    found += 1
                    print("  SCHEME (low-dim):", [(forms[x], forms[y]) for x, y in mats], "rank", Rb.shape[0])
        print(f"   low-dim cross check: {ncross} pairs with joint span <= {n + 1}")
        print(f"fixed pair {fp}: {len(table)} distinct Y, {len(coll)} collision groups ({npairs} orbit pairs), "
              f"{len(low)} low-dim orbits, schemes so far {found} ({time.time() - t0:.0f}s)", flush=True)
    print(f"n={n}: {found} asymmetric sigma-invariant schemes of type {n}+{n}+1")


if __name__ == "__main__":
    main()
