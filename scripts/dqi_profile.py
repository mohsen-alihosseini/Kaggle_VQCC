"""Where do the DQI circuit's Toffolis go?

static    : Toffoli-like ops (CCZ, CCX, CSWAP) per op bucket, split into sure ones and conditioned ones
            (inside a PUSH_CONDITION block or with `if`).
positions : for every MBUC register E_j, the first and last op that reads one of its bits as a condition,
            i.e. where the circuit handles codeword position j, and how many ops do.
dynamic   : the circuit run in consecutive segments (scripts/kmb_segments.py) on shots drawn like the
            verifier's (same sampler, fixed seed); mean executed Toffolis per segment, so a loop shows its
            per-shot cost. The run is checked like the verifier (syndromes restored, ancillas clean, phase).

    python dqi_profile.py dqi.kmb --bucket 1000000 --seg 250000 --shots 256 --json prof.json
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import time

import numpy as np

import kickmix as km
from kmb_segments import Segmenter
from dqi import verify_submission_dqi as V

TOF = (48, 49, 50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("--bucket", type=int, default=1_000_000)
    ap.add_argument("--seg", type=int, default=250_000, help="ops per dynamic segment (0: skip)")
    ap.add_argument("--shots", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--json", default="dqi_profile.json")
    args = ap.parse_args()
    t0 = time.perf_counter()
    out: dict = {"circuit": args.circuit}

    seg = Segmenter(args.circuit)
    ops = seg.ops
    n = len(ops)
    base = ops & 127
    cond = (seg.depth_before > 0) | (ops >= 128)
    ti = np.flatnonzero(np.isin(base, TOF))
    B = args.bucket
    nb = (n + B - 1) // B
    sure_b = np.bincount(ti[~cond[ti]] // B, minlength=nb)
    cond_b = np.bincount(ti[cond[ti]] // B, minlength=nb)
    out["ops"] = int(n)
    out["static_toffoli"] = {"sure": int(len(ti) - cond[ti].sum()), "conditioned": int(cond[ti].sum())}
    out["bucket"] = B
    out["static_sure_per_bucket"] = sure_b.tolist()
    out["static_cond_per_bucket"] = cond_b.tolist()
    print(f"{n:,} ops; static Toffoli-like {len(ti):,} ({out['static_toffoli']}) [{time.perf_counter() - t0:.0f}s]", flush=True)

    circ = km.Circuit.from_file(args.circuit)
    spec = V.ProblemSpecDQI.benchmark_instance()
    regs = circ.register_data
    nbits = struct.unpack_from("<I", seg.raw, 24)[0]
    bitj = np.full(max(nbits, 1) + 1, -1, np.int64)
    for j in range(spec.m):
        for b in regs[f"E{j}"]:
            k = int(re.findall(r"\d+", str(b))[-1])
            if k >= len(bitj):
                bitj = np.concatenate([bitj, np.full(k + 1 - len(bitj), -1, np.int64)])
            bitj[k] = j
    off9, n9 = seg.cols.get(9, (0, 0))
    c9 = np.frombuffer(seg.raw, "<u4", n9 // 4, off9).astype(np.int64)
    cop = np.flatnonzero(ops >= 128)
    assert len(cop) == len(c9), (len(cop), len(c9))
    jj = np.where(c9 < len(bitj), bitj[np.minimum(c9, len(bitj) - 1)], -1)
    m = spec.m
    first = np.full(m, -1, np.int64)
    last = np.full(m, -1, np.int64)
    cnt = np.zeros(m, np.int64)
    sel = jj >= 0
    if sel.any():
        o, j = cop[sel], jj[sel]
        first_tmp = np.full(m, np.iinfo(np.int64).max, np.int64)
        np.minimum.at(first_tmp, j, o)
        np.maximum.at(last, j, o)
        np.add.at(cnt, j, 1)
        first = np.where(cnt > 0, first_tmp, -1)
    out["conditions_total"] = int(len(c9))
    out["conditions_on_E"] = int(sel.sum())
    out["E_first_op"] = first.tolist()
    out["E_last_op"] = last.tolist()
    out["E_condition_ops"] = cnt.tolist()
    nonE = c9[~sel]
    out["non_E_condition_bits_distinct"] = int(len(np.unique(nonE)))
    print(f"conditions {len(c9):,}, on E bits {int(sel.sum()):,}; non-E condition bits {out['non_E_condition_bits_distinct']}", flush=True)
    if (cnt > 0).any():
        f = first[cnt > 0]
        print("E_j first-op range", int(f.min()), int(f.max()), "| E0..E5 first/last:",
              [(int(first[j]), int(last[j]), int(cnt[j])) for j in range(6)], flush=True)
        order = np.argsort(first[cnt > 0])
        print("positions in order of first use (first 12):", np.flatnonzero(cnt > 0)[order][:12].tolist(), flush=True)
        d = np.diff(np.sort(f))
        print("gap between consecutive positions' first ops: median", float(np.median(d)), "min", int(d.min()), "max", int(d.max()), flush=True)

    if args.seg > 0:
        tables = V.FieldTables(km.GF2Field(spec.degree))
        wp = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
        rng = np.random.default_rng(args.seed)
        syn, mbuc, phases = V.sample_shots(spec, tables, rng, args.shots, wp)
        s_q, e_b, anc = V.validate_registers(circ, spec)
        s_arr, e_arr = km.array(s_q), km.array(e_b)
        sim = km.Simulator(batch_size=args.shots, debug_print=False, counting_operations=True, seed=args.seed)
        sim.use_same_registers_as(circ)
        inp = V.to_bits(syn, spec.degree)
        sim.write_across_shots(s_arr, inp)
        sim.write_across_shots(e_arr, V.to_bits(mbuc, spec.degree))
        del circ
        cuts = seg.boundaries(args.seg)
        rows = []
        prev = 0
        for a, b in zip(cuts[:-1], cuts[1:]):
            sim.do(seg.segment(a, b))
            tl = int(sim.operation_statistics().num_toffoli_like)
            k = ti[(ti >= a) & (ti < b)]
            rows.append([int(a), int(b), (tl - prev) / args.shots, int((~cond[k]).sum()), int(cond[k].sum())])
            prev = tl
            if len(rows) % 50 == 0:
                print(f"  segment {len(rows)}/{len(cuts) - 1} at op {b:,}: mean T so far {tl / args.shots:,.1f} [{time.perf_counter() - t0:.0f}s]", flush=True)
        pf = sim.read_phase_flipped_across_shots()
        diff = sim.read_across_shots(s_arr) ^ inp
        junk = sim.read_across_shots(anc) if len(anc) else np.zeros((0, args.shots), bool)
        val_err = diff.any(axis=0) | junk.any(axis=0)
        ph_err = (pf ^ phases) & ~val_err
        out["dynamic"] = {"shots": args.shots, "seed": args.seed, "mean_T": prev / args.shots,
                          "value_errors": int(val_err.sum()), "phase_errors": int(ph_err.sum()),
                          "segments": rows}
        print(f"dynamic: mean T {prev / args.shots:,.2f}, value errors {int(val_err.sum())}, phase errors {int(ph_err.sum())}", flush=True)
    out["seconds"] = time.perf_counter() - t0
    with open(args.json, "w") as fh:
        json.dump(out, fh)
    print("wrote", args.json, f"[{out['seconds']:.0f}s]")


if __name__ == "__main__":
    main()
