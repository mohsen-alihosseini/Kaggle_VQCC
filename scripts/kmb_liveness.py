"""Structural qubit-liveness profile of a kickmix .kmb circuit, read straight from its columns.

A workspace qubit is live from its first touch after a reset until the next reset that is surely
executed (an `R`, or an `HMR` outside every PUSH_CONDITION block and without `if`). Register qubits
(DQI syndromes, the invsqrt `x`) are live throughout. If the peak number of live workspace
segments is below the workspace size, relabelling segments (interval colouring) lowers
`num_qubits` with no gate change. Reversible uncomputation is not seen as a reset, so the peak
is an upper bound on what relabelling needs.

kmb layout (this kickmix): 104-byte header, registers, then (tag, nbytes, data) columns.
Column 1 = opcodes (bit 7 = classically conditioned); qubit operands: col 2-4 (3-qubit ops),
col 5-6 (2-qubit ops), col 7 (1-qubit ops and HMR); col 8 = bit operands (HMR, BIT_INVERT);
col 9 = condition bits; col 10 = Z_POW angles. Opcodes: NEG 0, POP/PUSH_CONDITION 1/129,
Z 16, X 17, R 18, Z_POW 19, CZ 32, CX 33, SWAP 34, CCZ 48, CCX 49, CSWAP 50, BIT_INVERT 66, HMR 80.

    python scripts/kmb_liveness.py dqi.kmb [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

NAMES = {0: "NEG", 1: "COND", 16: "Z", 17: "X", 18: "R", 19: "Z_POW", 32: "CZ", 33: "CX", 34: "SWAP",
         48: "CCZ", 49: "CCX", 50: "CSWAP", 66: "BIT_INVERT", 80: "HMR"}


def columns(raw: bytes) -> dict[int, np.ndarray]:
    nreg = struct.unpack_from("<I", raw, 28)[0]
    i = 104
    for _ in range(nreg):
        i += 16 + struct.unpack_from("<Q", raw, i + 8)[0]
    cols = {}
    while i < len(raw):
        tag, n = struct.unpack_from("<QQ", raw, i)
        i += 16
        cols[tag] = np.frombuffer(raw, dtype=np.uint8 if tag == 1 else "<u4", count=n if tag == 1 else n // 4, offset=i)
        i += n
    return cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    t0 = time.perf_counter()
    import kickmix as km

    circ = km.Circuit.from_file(str(args.circuit))
    nq = circ.num_qubits
    fixed = sorted({int(str(e)[1:]) for reg in circ.register_data.values() for e in reg if isinstance(e, km.q)})
    del circ
    raw = args.circuit.read_bytes()
    cols = columns(raw)
    g = cols[1]
    n = len(g)
    base = g & 127
    cat = base >> 4
    print(f"{n:,} ops, num_qubits {nq}, register qubits {len(fixed)}; op mix:",
          {NAMES.get(int(b), int(b)): int(c) for b, c in zip(*np.unique(base, return_counts=True))}, flush=True)

    push = g == 129
    pop = g == 1
    depth = np.cumsum(push.astype(np.int32) - pop.astype(np.int32))
    depth_before = depth - push  # depth in force for the op itself (PUSH counts after)
    if depth.min() < 0 or depth[-1] != 0:
        raise SystemExit("unbalanced condition blocks")

    ev_op, ev_q = [], []
    one = np.flatnonzero((cat == 1) | (cat == 5))
    assert len(one) == len(cols[7]), (len(one), len(cols[7]))
    ev_op.append(one); ev_q.append(cols[7].astype(np.int64))
    two = np.flatnonzero(cat == 2)
    assert len(two) == len(cols[5]) == len(cols[6])
    ev_op += [two, two]; ev_q += [cols[5].astype(np.int64), cols[6].astype(np.int64)]
    three = np.flatnonzero(cat == 3)
    assert len(three) == len(cols[2]) == len(cols[3]) == len(cols[4])
    ev_op += [three] * 3; ev_q += [cols[2].astype(np.int64), cols[3].astype(np.int64), cols[4].astype(np.int64)]
    ev_op = np.concatenate(ev_op)
    ev_q = np.concatenate(ev_q)
    sure = (depth_before == 0) & (g < 128)
    is_reset = ((base[ev_op] == 80) | (base[ev_op] == 18)) & sure[ev_op]
    order = np.lexsort((ev_op, ev_q))
    ev_op, ev_q, is_reset = ev_op[order], ev_q[order], is_reset[order]
    print(f"{len(ev_op):,} qubit touches, {int(is_reset.sum()):,} sure resets ({time.perf_counter() - t0:.0f}s)", flush=True)

    work = ~np.isin(ev_q, np.array(fixed, dtype=np.int64))
    ev_op, ev_q, is_reset = ev_op[work], ev_q[work], is_reset[work]
    new_q = np.r_[True, ev_q[1:] != ev_q[:-1]]
    prev_reset = np.r_[False, is_reset[:-1]]
    seg_start = new_q | (prev_reset & ~new_q)
    last_of_q = np.r_[ev_q[1:] != ev_q[:-1], True]
    seg_end = is_reset | last_of_q
    starts = ev_op[seg_start]
    ends = ev_op[seg_end]
    sq = ev_q[seg_start]
    assert len(starts) == len(ends)
    diff = np.zeros(n + 1, np.int64)
    np.add.at(diff, starts, 1)
    np.add.at(diff, ends + 1, -1)
    live = np.cumsum(diff[:-1])
    peak = int(live.max())
    at_peak = np.flatnonzero(live == peak)
    nwork = nq - len(fixed)
    used = np.unique(ev_q)
    hist = {int(k): int(c) for k, c in zip(*np.unique(live, return_counts=True)) if k >= peak - 6}
    runs = np.split(at_peak, np.flatnonzero(np.diff(at_peak) != 1) + 1)
    per_q = {int(q): int(c) for q, c in zip(*np.unique(sq, return_counts=True))}
    out = {
        "circuit": str(args.circuit), "ops": int(n), "num_qubits": int(nq), "register_qubits": len(fixed),
        "workspace_qubits": int(nwork), "workspace_touched": int(len(used)), "segments": int(len(starts)),
        "peak_live_workspace": peak, "ops_at_peak": int(len(at_peak)), "peak_runs": len(runs),
        "first_peak_runs": [[int(r[0]), int(r[-1])] for r in runs[:10]],
        "live_histogram_top": hist, "q_after_relabel": int(len(fixed) + peak),
        "segments_per_qubit_min_max": [min(per_q.values()), max(per_q.values())],
        "seconds": time.perf_counter() - t0,
    }
    print(json.dumps(out, indent=1))
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
