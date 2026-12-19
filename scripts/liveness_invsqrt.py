"""Classical value-liveness profile of an invsqrt .kmb/.kmx circuit.

The circuit is classical-reversible (X, CX, CCX, SWAP, CSWAP) plus phases (Z, CZ, CCZ, Z_POW, NEG)
and measurement-based uncomputation (HMR + classically conditioned ops). Values are simulated
bit-packed over every x in [1, max_x] with random HMR outcomes. After each op we record which
qubits are non-zero for some shot, and report the peak and which qubits at the peak are constant,
duplicates or complements of another live qubit (each is a candidate for removal).

    python scripts/liveness_invsqrt.py circuit.kmb [--max-x N]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
from pathlib import Path

import numpy as np


def load_lines(path: Path) -> list[str]:
    if path.suffix == ".kmx":
        return path.read_text().splitlines()
    import kickmix as km

    return str(km.Circuit.from_file(str(path))).splitlines()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--max-x", type=int, default=3133452)
    ap.add_argument("--width", type=int, default=22)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--exact", action="store_true", help="exact full-domain affine rank at steps with >= target live")
    ap.add_argument("--rank", action="store_true", help="also test GF(2) affine dependence on 2048 sampled shots")
    ap.add_argument("--target", type=int, default=36, help="analyse steps with at least this many live qubits")
    args = ap.parse_args()

    lines = [ln.strip() for ln in load_lines(args.circuit) if ln.strip() and not ln.startswith("#")]
    nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
    nwords = (args.max_x + 63) // 64
    xs = np.arange(1, args.max_x + 1, dtype=np.uint64)
    valid = np.zeros(nwords * 64, dtype=bool)
    valid[: args.max_x] = True
    vmask = np.packbits(valid.reshape(-1, 8)[:, ::-1]).view("<u8")  # bit i of word w = shot 64w+i

    def pack(bits: np.ndarray) -> np.ndarray:
        b = np.zeros(nwords * 64, dtype=bool)
        b[: len(bits)] = bits
        return np.packbits(b.reshape(-1, 8)[:, ::-1]).view("<u8").copy()

    q = np.zeros((nq, nwords), dtype=np.uint64)
    for i in range(args.width):
        q[i] = pack(((xs >> np.uint64(i)) & np.uint64(1)).astype(bool))
    rng = np.random.default_rng(args.seed)
    bits: dict[int, np.ndarray] = collections.defaultdict(lambda: np.zeros(nwords, dtype=np.uint64))
    cond_stack: list[np.ndarray] = []
    ALL = vmask

    def cur_mask(extra: np.ndarray | None) -> np.ndarray:
        m = ALL
        for c in cond_stack:
            m = m & c
        if extra is not None:
            m = m & extra
        return m

    live = np.array([bool(np.any(q[i])) for i in range(nq)])
    def sig(i):
        v = q[i] & ALL
        return hashlib.blake2b(v.tobytes(), digest_size=12).digest(), hashlib.blake2b((~q[i] & ALL).tobytes(), digest_size=12).digest()
    sigs = [sig(i) for i in range(nq)]
    ONES = hashlib.blake2b(ALL.tobytes(), digest_size=12).digest()
    sample_w = np.sort(np.random.default_rng(7).choice(nwords - 1, size=32, replace=False))
    redundant_at_peak = []  # (step, kind, qubit, partner)
    profile = []  # live count after each op
    peak, peak_steps = 0, []
    first_use = {}
    last_use = {}
    for step, ln in enumerate(lines):
        toks = ln.split()
        op = toks[0]
        cond = None
        if "if" in toks:
            k = toks.index("if")
            cond = bits[int(toks[k + 1][1:])]
            toks = toks[:k]
        qs = [int(t[1:]) for t in toks[1:] if t[0] == "q"]
        for i in qs:
            first_use.setdefault(i, step)
            last_use[i] = step
        changed: list[int] = []
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        if op == "PUSH_CONDITION":
            cond_stack.append(cond if cond is not None else ALL)
            continue
        if op == "POP_CONDITION":
            cond_stack.pop()
            continue
        m = cur_mask(cond)
        if op == "X":
            q[qs[0]] ^= m; changed = qs
        elif op == "CX":
            q[qs[1]] ^= q[qs[0]] & m; changed = [qs[1]]
        elif op == "CCX":
            q[qs[2]] ^= q[qs[0]] & q[qs[1]] & m; changed = [qs[2]]
        elif op == "SWAP":
            a, b = qs
            d = (q[a] ^ q[b]) & m
            q[a] ^= d; q[b] ^= d; changed = qs
        elif op == "CSWAP":
            c, a, b = qs
            d = (q[a] ^ q[b]) & q[c] & m
            q[a] ^= d; q[b] ^= d; changed = [a, b]
        elif op == "HMR":
            bidx = int(toks[2][1:])
            r = rng.integers(0, 1 << 63, size=nwords, dtype=np.uint64) ^ (rng.integers(0, 2, size=nwords, dtype=np.uint64) << np.uint64(63))
            bits[bidx] = (bits[bidx] & ~m) | (r & m)
            q[qs[0]] &= ~m; changed = qs
        elif op == "BIT_INVERT":
            bidx = int(toks[1][1:])
            bits[bidx] = bits[bidx] ^ m
        elif op in ("Z", "CZ", "CCZ", "Z_POW", "NEG"):
            pass
        else:
            raise ValueError(f"unknown op {op!r} at {step}")
        for i in changed:
            live[i] = bool(np.any(q[i] & ALL))
            sigs[i] = sig(i)
        n = int(live.sum())
        profile.append(n)
        if n > peak:
            peak, peak_steps = n, [step]
        elif n == peak:
            peak_steps.append(step)
        if n >= args.target:
            seen = {}
            found = None
            for i in range(nq):
                if not live[i]:
                    continue
                h, hc = sigs[i]
                if h == ONES:
                    found = ('const1', i, None); break
                if h in seen:
                    found = ('dup', i, seen[h]); break
                if hc in seen:
                    found = ('compl', i, seen[hc]); break
                seen[h] = i
            if args.exact:
                rows = [q[i] & ALL for i in range(nq) if live[i]] + [ALL.copy()]
                basis = []
                for r in rows:
                    r = r.copy()
                    for (pw, pb, v) in basis:
                        if r[pw] & pb:
                            r ^= v
                    nz = np.flatnonzero(r)
                    if len(nz):
                        w = nz[0]; word = int(r[w])
                        basis.append((w, np.uint64(word & -word), r))
                need = len(basis) - 1
                found = ('affine', n - need, need) if need < n else None
            elif found is None and args.rank:
                rows = [int.from_bytes((q[i][sample_w] & ALL[sample_w]).tobytes(), 'little') for i in range(nq) if live[i]]
                rows.append(int.from_bytes(ALL[sample_w].tobytes(), 'little'))
                basis = []
                for r in rows:
                    for b in basis:
                        r = min(r, r ^ b)
                    if r:
                        basis.append(r)
                if len(basis) < len(rows):
                    found = ('affine', len(rows) - len(basis), None)
            redundant_at_peak.append((step, n, found))

    print(f"qubits declared {nq} | ops {len(lines)} | peak live {peak} at {len(peak_steps)} op(s)")
    print("final live:", [i for i in range(nq) if live[i]])
    hist = collections.Counter(profile)
    print("live-count histogram (top):", sorted(hist.items(), reverse=True)[:6])
    # Peak segments
    segs = []
    for s in peak_steps:
        if segs and s == segs[-1][1] + 1:
            segs[-1][1] = s
        else:
            segs.append([s, s])
    print(f"peak segments: {len(segs)}; first few:", segs[:10])
    tot = len(redundant_at_peak); red = [r for r in redundant_at_peak if r[2]]
    print(f"steps with >= {args.target} live: {tot}; with a constant/dup/complement qubit: {len(red)}")
    print("kinds:", collections.Counter(r[2][0] for r in red))
    if args.exact:
        needs = collections.Counter(r[2][2] if r[2] else r[1] for r in redundant_at_peak)
        print("exact qubits needed (affine rank) at those steps:", sorted(needs.items(), reverse=True))
    bad = [r for r in redundant_at_peak if not r[2]]
    print("first steps WITHOUT redundancy:", [(b[0], lines[b[0]]) for b in bad[:8]])
    print("qubit first/last use:", {i: (first_use.get(i), last_use.get(i)) for i in range(args.width, nq)})


if __name__ == "__main__":
    main()
