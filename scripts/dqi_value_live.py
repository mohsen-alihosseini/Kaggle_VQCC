"""Value liveness of a DQI circuit: how many qubits hold a nonzero value at each op, on sampled inputs.

A bit-packed value simulator (numba) runs the .kmb columns directly on `--shots` inputs drawn from
the verifier's distribution (scripts/dqi_gf.py mirror; field 0x1053), with random HMR outcomes.
Phases are ignored: kickmix has no H gate, so every qubit is a definite bit on every shot.

A qubit that is 0 on every sampled shot after an op carries nothing at that moment. Relabelling the
maximal nonzero intervals of all qubits onto physical wires (interval colouring) then needs exactly
max_t live(t) wires, with no gate change: that is the value-level lower bound for this gate sequence,
below the structural bound of scripts/kmb_liveness.py (which treats every reversible uncompute as live).

Reports the profile per window (max live total / workspace / syndrome), the global peak and where it
sits, and the end-state checks (syndromes restored, workspace clean) as a sanity check.

    python scripts/dqi_value_live.py dqi.kmb --shots 2048 --window 20000 --out live.npz
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmb_liveness import columns  # noqa: E402
import dqi_gf as G  # noqa: E402


@njit(cache=True)
def _rng(s):
    s ^= (s << np.uint64(13)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s ^= s >> np.uint64(7)
    s ^= (s << np.uint64(17)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return s


@njit(cache=True)
def simulate(g, c2, c3, c4, c5, c6, c7, c8, c9, q, bits, is_syn, window, seed, snap_ops, snaps):
    nq, W = q.shape
    n = len(g)
    nwin = (n + window - 1) // window
    win_tot = np.zeros(nwin, np.int32)
    win_ws = np.zeros(nwin, np.int32)
    win_syn_min = np.full(nwin, 1 << 30, np.int32)
    win_tot_min = np.full(nwin, 1 << 30, np.int32)
    nz = np.zeros(nq, np.bool_)
    tot = 0
    ws = 0
    for i in range(nq):
        for w in range(W):
            if q[i, w] != 0:
                nz[i] = True
                break
        if nz[i]:
            tot += 1
            if not is_syn[i]:
                ws += 1
    stack = np.zeros((64, W), np.uint64)
    depth = 0
    m = np.empty(W, np.uint64)
    allone = np.uint64(0xFFFFFFFFFFFFFFFF)
    p2 = p5 = p7 = p8 = p9 = 0
    s = np.uint64(seed) | np.uint64(1)
    peak = -1
    peak_op = -1
    peak_nz = np.zeros(nq, np.bool_)
    touched = np.empty(3, np.int64)
    si = 0
    nsnap = len(snap_ops)
    for k in range(n):
        while si < nsnap and snap_ops[si] == k:
            snaps[si] = q
            si += 1
        op = g[k]
        base = op & 127
        cond = op >= 128
        cb = -1
        if cond:
            cb = c9[p9]
            p9 += 1
        if base == 1:  # PUSH / POP
            if cond:
                for w in range(W):
                    stack[depth, w] = bits[cb, w] if depth == 0 else (bits[cb, w] & stack[depth - 1, w])
                depth += 1
            else:
                depth -= 1
            continue
        # active mask
        for w in range(W):
            mm = allone if depth == 0 else stack[depth - 1, w]
            if cb >= 0:
                mm &= bits[cb, w]
            m[w] = mm
        cat = base >> 4
        nt = 0
        if cat == 1 or cat == 5:
            a = c7[p7]
            p7 += 1
            if base == 17:  # X
                for w in range(W):
                    q[a, w] ^= m[w]
                touched[0] = a
                nt = 1
            elif base == 18:  # R
                for w in range(W):
                    q[a, w] &= ~m[w]
                touched[0] = a
                nt = 1
            elif base == 80:  # HMR
                b = c8[p8]
                p8 += 1
                for w in range(W):
                    s = _rng(s)
                    bits[b, w] = (bits[b, w] & ~m[w]) | (s & m[w])
                    q[a, w] &= ~m[w]
                touched[0] = a
                nt = 1
        elif cat == 2:
            a = c5[p5]
            b = c6[p5]
            p5 += 1
            if base == 33:  # CX
                for w in range(W):
                    q[b, w] ^= q[a, w] & m[w]
                touched[0] = b
                nt = 1
            elif base == 34:  # SWAP
                for w in range(W):
                    d = (q[a, w] ^ q[b, w]) & m[w]
                    q[a, w] ^= d
                    q[b, w] ^= d
                touched[0] = a
                touched[1] = b
                nt = 2
        elif cat == 3:
            a = c2[p2]
            b = c3[p2]
            c = c4[p2]
            p2 += 1
            if base == 49:  # CCX
                for w in range(W):
                    q[c, w] ^= q[a, w] & q[b, w] & m[w]
                touched[0] = c
                nt = 1
            elif base == 50:  # CSWAP
                for w in range(W):
                    d = (q[b, w] ^ q[c, w]) & q[a, w] & m[w]
                    q[b, w] ^= d
                    q[c, w] ^= d
                touched[0] = b
                touched[1] = c
                nt = 2
        elif cat == 4:  # BIT_STORE0 (64), BIT_STORE1 (65), BIT_INVERT (66)
            b = c8[p8]
            p8 += 1
            if base == 64:
                for w in range(W):
                    bits[b, w] &= ~m[w]
            elif base == 65:
                for w in range(W):
                    bits[b, w] |= m[w]
            else:
                for w in range(W):
                    bits[b, w] ^= m[w]
        for t in range(nt):
            i = touched[t]
            z = True
            for w in range(W):
                if q[i, w] != 0:
                    z = False
                    break
            now = not z
            if now != nz[i]:
                nz[i] = now
                dlt = 1 if now else -1
                tot += dlt
                if not is_syn[i]:
                    ws += dlt
        wi = k // window
        if tot > win_tot[wi]:
            win_tot[wi] = tot
        if tot < win_tot_min[wi]:
            win_tot_min[wi] = tot
        if ws > win_ws[wi]:
            win_ws[wi] = ws
        sv = tot - ws
        if sv < win_syn_min[wi]:
            win_syn_min[wi] = sv
        if tot > peak:
            peak = tot
            peak_op = k
            peak_nz[:] = nz
    return win_tot, win_tot_min, win_ws, win_syn_min, peak, peak_op, peak_nz


def pack(vals: np.ndarray, W: int) -> np.ndarray:
    """vals: (shots,) bool -> (W,) uint64, shot s at word s//64 bit s%64."""
    full = np.zeros(W * 64, bool)
    full[: len(vals)] = vals
    return np.packbits(full.reshape(W, 64)[:, ::-1], axis=1).view(">u8").astype(np.uint64).ravel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--shots", type=int, default=2048)
    ap.add_argument("--window", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--snap-from", type=Path, help="profile .npz: snapshot the state inside its hot windows")
    ap.add_argument("--snap-min", type=int, default=900, help="hot = window max live >= this")
    ap.add_argument("--snaps", type=int, default=2000)
    ap.add_argument("--snap-out", type=Path)
    args = ap.parse_args()
    t0 = time.perf_counter()
    import kickmix as km

    circ = km.Circuit.from_file(str(args.circuit))
    nq, nb = circ.num_qubits, circ.num_bits
    regs = {name: [int(str(e)[1:]) for e in reg] for name, reg in circ.register_data.items()}
    del circ
    S = [regs[f"S{i}"] for i in range(G.N)]
    E = [regs[f"E{j}"] for j in range(G.M)]
    is_syn = np.zeros(nq, bool)
    for r in S:
        is_syn[r] = True
    print(f"{args.circuit.name}: {nq} qubits ({int(is_syn.sum())} syndrome), {nb} bits; loaded in "
          f"{time.perf_counter() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(args.seed)
    syn, mbuc, _ = G.sample_shots(rng, args.shots)
    W = (args.shots + 63) // 64
    q = np.zeros((nq, W), np.uint64)
    bits = np.zeros((nb, W), np.uint64)
    for i, r in enumerate(S):
        for b, qi in enumerate(r):
            q[qi] = pack(((syn[:, i] >> b) & 1).astype(bool), W)
    for j, r in enumerate(E):
        for b, bi in enumerate(r):
            bits[bi] = pack(((mbuc[:, j] >> b) & 1).astype(bool), W)
    q0 = q[is_syn].copy()

    cols = columns(args.circuit.read_bytes())
    g = np.ascontiguousarray(cols[1])
    get = lambda t: np.ascontiguousarray(cols.get(t, np.zeros(0, "<u4")).astype(np.int64))  # noqa: E731
    t1 = time.perf_counter()
    snap_ops = np.zeros(0, np.int64)
    if args.snap_from:
        prof = np.load(args.snap_from)
        pw = int(prof["window"])
        hot = np.flatnonzero(prof["win_tot"] >= args.snap_min)
        rs = np.random.default_rng(1)
        pick = np.sort(rs.choice(hot, size=min(args.snaps, len(hot)), replace=False))
        snap_ops = (pick * pw + rs.integers(0, pw, size=len(pick))).astype(np.int64)
        snap_ops = np.concatenate([[0], snap_ops])
    snaps = np.zeros((len(snap_ops), nq, W), np.uint64)
    res = simulate(g, get(2), get(3), get(4), get(5), get(6), get(7), get(8), get(9), q, bits, is_syn,
                   args.window, args.seed, snap_ops, snaps)
    win_tot, win_tot_min, win_ws, win_syn_min, peak, peak_op, peak_nz = res
    print(f"simulated {len(g):,} ops x {args.shots} shots in {time.perf_counter() - t1:.0f}s", flush=True)
    restored = bool(np.array_equal(q[is_syn], q0))
    bad_shots = int(np.unpackbits((np.bitwise_or.reduce(q[is_syn] ^ q0, axis=0)).view(np.uint8)).sum())
    ws_clean = not np.any(q[~is_syn])
    out = {
        "circuit": args.circuit.name, "ops": int(len(g)), "shots": args.shots, "num_qubits": int(nq),
        "syndrome_restored_all_shots": restored, "shots_with_syndrome_change": bad_shots,
        "workspace_clean": bool(ws_clean),
        "peak_live_total": int(peak), "peak_op": int(peak_op),
        "peak_live_workspace": int(win_ws.max()), "peak_window_ops": int(args.window),
        "min_live_syndrome": int(win_syn_min.min()),
        "windows_at_peak_total": int((win_tot == peak).sum()),
        "live_total_hist_top": {int(k): int(c) for k, c in zip(*np.unique(win_tot, return_counts=True))
                                if k >= peak - 8},
        "peak_live_qubits_zero_syndrome": int(((~peak_nz) & is_syn).sum()),
        "peak_live_qubits_zero_workspace": int(((~peak_nz) & ~is_syn).sum()),
    }
    print(json.dumps(out, indent=1))
    if len(snap_ops) and args.snap_out:
        np.savez(args.snap_out, snap_ops=snap_ops, snaps=snaps, is_syn=is_syn)
    if args.out:
        np.savez(args.out, win_tot=win_tot, win_tot_min=win_tot_min, win_ws=win_ws, win_syn_min=win_syn_min,
                 peak_nz=peak_nz, is_syn=is_syn, window=args.window)


if __name__ == "__main__":
    main()
