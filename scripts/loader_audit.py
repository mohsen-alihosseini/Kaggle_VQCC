"""Structural audit of a dfthcsos angle-loader family (angle_k_0..14.kmb + submission.npz).

Every loader is read as an XOR-AND graph: each qubit is a GF(2)-linear form over
[1, x0..x10 (selection), z0..z34 (word wires at entry), g0..g(m-1) (AND outputs)], and every
CCX adds one AND node. Values are evaluated on the points the verifier checks: every address
x < A in both directions (z = words of batch k-1 forward, batch k reverse).

Per loader it reports:
  span      ANDs whose value is in the span of everything computed before them (inputs and all
            earlier ANDs, even erased ones): recomputations a larger qubit budget could remove.
  model     internal ANDs (feed other ANDs) vs leaf products (feed outputs only); for the
            address split lb = 3 (h = x >> 3) or 4: internal ANDs that are pure functions of h,
            leaf products whose two inputs are separable A(h) + y(l), the dimension of the
            h-cache span and its annihilator V (the "C-4" hyperplane trick if dim = #blocks - 1).
  table     carriers (word bit6 ^ bit5 equal in both batches) and the separable bit-0
            "relation" wires that make a loader cheap, with the flips a non-separable wire needs.
  dead      words whose Givens rotation acts on two zero amplitudes (exactly free), and how
            many loader entries such a word could free without touching any other loader type.

    python scripts/loader_audit.py DIR [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

NX, NZ, BROT, J = 11, 35, 7, 5
ZB = 1 + NX                 # first z coordinate of a linear form
GB = ZB + NZ                # first AND coordinate


def extract(path: Path):
    import kickmix as km
    lines = [l for l in str(km.Circuit.from_file(str(path))).splitlines() if l.strip()]
    nq = 1 + max(int(t[1:]) for l in lines for t in l.split() if t[0] == "q" and t[1:].isdigit())
    q = [0] * nq
    for i in range(NX):
        q[i] = 1 << (1 + i)
    for j in range(NZ):
        q[NX + j] = 1 << (ZB + j)
    nodes = []
    for l in lines:
        t = l.split()
        op = t[0]
        if op in ("REGISTER", "APPEND_TO_REGISTER") or "if" in t:
            continue                                   # conditioned ops are phase fix-ups
        qs = [int(s[1:]) for s in t[1:] if s[0] == "q" and s[1:].isdigit()]
        if op == "X":
            q[qs[0]] ^= 1
        elif op == "CX":
            q[qs[1]] ^= q[qs[0]]
        elif op == "SWAP":
            q[qs[0]], q[qs[1]] = q[qs[1]], q[qs[0]]
        elif op == "CCX":
            nodes.append((q[qs[0]], q[qs[1]]))
            q[qs[2]] ^= 1 << (GB + len(nodes) - 1)
        elif op == "HMR":
            q[qs[0]] = 0
        elif op not in ("Z", "CZ", "CCZ", "NEG"):
            raise ValueError(f"unexpected op {op}")
    return nodes, [q[NX + j] for j in range(NZ)]


def batch_bits(words: np.ndarray, k: int) -> np.ndarray:
    if k < 0:
        return np.zeros((len(words), NZ), dtype=np.uint8)
    b = words[:, J * k:J * k + J]
    return ((b[:, :, None] >> np.arange(BROT)) & 1).reshape(len(words), NZ).astype(np.uint8)


class Basis:
    """Incremental GF(2) basis of Python-int bit vectors."""

    def __init__(self):
        self.piv: dict[int, int] = {}

    def reduce(self, v: int) -> int:
        while v:
            b = v.bit_length() - 1
            if b not in self.piv:
                return v
            v ^= self.piv[b]
        return 0

    def add(self, v: int) -> bool:
        r = self.reduce(v)
        if r:
            self.piv[r.bit_length() - 1] = r
        return bool(r)


def to_int(a: np.ndarray) -> int:
    return int.from_bytes(np.packbits(a.astype(np.uint8)[::-1]).tobytes(), "big") >> ((-len(a)) % 8)


def nullspace_gf2(M: np.ndarray) -> list[np.ndarray]:
    M = M.copy() % 2
    rows, cols = M.shape
    piv, r = [], 0
    for c in range(cols):
        p = np.nonzero(M[r:, c])[0]
        if not len(p):
            continue
        p = p[0] + r
        M[[r, p]] = M[[p, r]]
        nz = np.nonzero(M[:, c])[0]
        M[nz[nz != r]] ^= M[r]
        piv.append(c)
        r += 1
        if r == rows:
            break
    out = []
    for f in (c for c in range(cols) if c not in piv):
        v = np.zeros(cols, np.uint8)
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = M[i, f]
        out.append(v)
    return out


def audit_loader(path: Path, words: np.ndarray, k: int) -> dict:
    A = len(words)
    nodes, _ = extract(path)
    xs = np.concatenate([np.arange(A), np.arange(A)])
    zz = np.concatenate([batch_bits(words, k - 1), batch_bits(words, k)])
    vals = [np.ones(len(xs), np.uint8)] + [((xs >> i) & 1).astype(np.uint8) for i in range(NX)] \
        + [zz[:, j] for j in range(NZ)]

    def fval(f: int) -> np.ndarray:
        v = np.zeros(len(xs), np.uint8)
        i = 0
        while f:
            if f & 1:
                v ^= vals[i]
            f >>= 1
            i += 1
        return v

    span = Basis()
    for v in vals:
        span.add(to_int(v))
    inputs, redundant = [], []
    for i, (fa, fb) in enumerate(nodes):
        va, vb = fval(fa), fval(fb)
        inputs.append((va, vb))
        vals.append(va & vb)
        if not span.add(to_int(vals[-1])):
            redundant.append(i)
    used = {i for fa, fb in nodes for f in (fa, fb) for i in range(len(nodes)) if (f >> (GB + i)) & 1}
    internal = sorted(used)
    leaves = [i for i in range(len(nodes)) if i not in used]
    rep = {"ands": len(nodes), "span_redundant": len(redundant), "internal": len(internal), "leaves": len(leaves)}
    for lb in (3, 4):
        h, l = xs >> lb, xs & ((1 << lb) - 1)
        nb = int(h.max()) + 1

        def grid(v):
            g = np.full((nb, 1 << lb), 2, np.uint8)
            for hh, ll, vv in zip(h, l, v):
                if g[hh, ll] == 2:
                    g[hh, ll] = vv
                elif g[hh, ll] != vv:
                    return None                     # depends on z beyond (h, l)
            return g

        def pure_h(v):
            g = grid(v)
            if g is None:
                return None
            rows = [r[r != 2] for r in g]
            if any(len(r) and (r != r[0]).any() for r in rows):
                return None
            return np.array([r[0] if len(r) else 0 for r in rows], np.uint8)

        def separable(v):
            g = grid(v)
            if g is None:
                return False
            full = [hh for hh in range(nb) if (g[hh] != 2).all()]
            if not full:
                return False
            r0 = full[0]
            G = g[full].astype(np.int16)
            return not ((G ^ G[:, :1] ^ G[0:1, :] ^ G[0, 0]) != 0).any()

        hb = Basis()
        hv = np.arange(nb)
        for t in [np.ones(nb, np.uint8)] + [((hv >> i) & 1).astype(np.uint8) for i in range(NX - lb)]:
            hb.add(to_int(t))
        npure = 0
        for i in internal:
            f = pure_h(vals[GB + i])
            if f is not None:
                npure += 1
                hb.add(to_int(f))
        nsep = sum(separable(inputs[i][0]) and separable(inputs[i][1]) for i in leaves)
        M = np.array([[(hb.piv[p] >> c) & 1 for c in range(nb)] for p in sorted(hb.piv)], np.uint8)
        ann = [np.nonzero(v)[0] for v in nullspace_gf2(M)]
        rep[f"lb{lb}"] = {"blocks": nb, "pure_h_internal": npure, "separable_leaves": nsep,
                          "h_cache_span": len(hb.piv),
                          "annihilators": [{"size": len(V), "xor": int(np.bitwise_xor.reduce(V)) if len(V) else 0,
                                            "has_last_block": bool(nb - 1 in V)} for V in ann]}
    return rep


def table_report(words: np.ndarray) -> list[dict]:
    A = len(words)
    out = []
    for k in range(len(words[0]) // J):
        P, Q = batch_bits(words, k - 1), batch_bits(words, k)
        D = P ^ Q
        carriers = sum(int(np.array_equal(P[:, 7 * s + 6] ^ P[:, 7 * s + 5], Q[:, 7 * s + 6] ^ Q[:, 7 * s + 5]))
                       for s in range(J))
        flips = []
        for s in range(J):
            G = D[:76 * 16, 7 * s].reshape(76, 16)[5:]          # two-body blocks of lb = 4
            best = min(int(np.minimum((G ^ G[r]).sum(1), 16 - (G ^ G[r]).sum(1)).sum()) for r in range(len(G)))
            flips.append(best)
        out.append({"k": k, "carriers": carriers, "bit0_flips_to_separable_two_body": flips})
    return out


def dead_report(words: np.ndarray, edges: np.ndarray, cheap: set[int]) -> dict:
    A = len(words)
    vec = np.zeros((A, edges.max() + 1))
    vec[:, 0] = 1
    dead = np.zeros(words.shape, bool)
    for i, (p, c) in enumerate(edges):
        pv, cv = vec[:, p].copy(), vec[:, c].copy()
        dead[:, i] = (pv == 0.0) & (cv == 0.0)
        th = np.pi * words[:, i] / 64
        vec[:, p] = np.cos(th) * pv - np.sin(th) * cv
        vec[:, c] = np.sin(th) * pv + np.cos(th) * cv
    K = words.shape[1] // J
    Dd = dead.reshape(A, K, J)
    expensive = [k for k in range(K) if k not in cheap]
    free = {}
    for k in expensive:                       # chains of dead words that end at another expensive loader or the end
        n = 0
        for x in range(A):
            for j in range(J):
                m = k
                while m < K and Dd[x, m, j]:
                    if m == K - 1 or (m + 1) in expensive:
                        n += 1
                        break
                    m += 1
        free[k] = n
    return {"dead_words": int(dead.sum()), "per_batch": Dd.sum((0, 2)).tolist(), "isolated_free_entries": free}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    z = np.load(a.dir / "submission.npz")
    words = z["angle_words"].astype(np.int64)
    loaders = []
    for k in range(words.shape[1] // J):
        r = audit_loader(a.dir / f"angle_k_{k}.kmb", words, k)
        r["k"] = k
        loaders.append(r)
        lb = 3 if r["lb3"]["separable_leaves"] == r["leaves"] else 4
        c = r[f"lb{lb}"]
        print(f"k={k:2d} ANDs {r['ands']:3d}  in-span {r['span_redundant']}  internal {r['internal']:3d}  "
              f"leaves {r['leaves']:3d}  lb={lb}: pure-h cache {c['pure_h_internal']:3d}, h-span {c['h_cache_span']}"
              f"/{c['blocks']}, annihilators {[(v['size'], v['xor'], v['has_last_block']) for v in c['annihilators']]}")
    tab = table_report(words)
    for t in tab:
        print(f"k={t['k']:2d} carriers {t['carriers']}  bit-0 flips to separable (two-body) {t['bit0_flips_to_separable_two_body']}")
    cheap = {t["k"] for t in tab if t["k"] > 0 and max(t["bit0_flips_to_separable_two_body"]) == 0}
    dd = dead_report(words, z["tree_edges"], cheap)
    print("dead words", dd["dead_words"], "per batch", dd["per_batch"])
    print("entries of the expensive loaders freed by dead-word chains alone:", dd["isolated_free_entries"])
    if a.json:
        a.json.write_text(json.dumps({"loaders": loaders, "table": tab, "dead": dd}, indent=1))


if __name__ == "__main__":
    main()
