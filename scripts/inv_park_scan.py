"""Can the invsqrt circuit run on one qubit fewer? Search for values to park during the peak.

The peak (36 value-live qubits) must drop by one at every peak step. A qubit q that is live but idle
(untouched) across a peak run holds a fixed value v(x, m) there. Parking q over its idle window
(s, e): measure it with HMR right after its last touch s (outcome b) and, before its next touch e,
recompute v into it and apply `Z q if b` (the MBUC phase of the early measurement is (-1)^(b v),
and q = v again at that point). Parking costs the recompute only. Free special cases:
  * early measure: the next touch of q is its own HMR/R, so nothing is recomputed;
  * late compute: q was |0> before s and s is the op that wrote v (CX/CCX into q), so that op
    moves to the recompute point (net cost = recompute - original).

Recompute point e' lies after the last peak run covered and before e, at a non-peak step outside
condition blocks. Recompute tests (all on the full domain, one HMR draw; re-checked with a second):
  affine : v in span{1, live values at e'}                                     -> 0 Toffoli
  pair   : v + f_a f_b in that span, a, b live at e'                           -> 1 Toffoli
  orig   : v = v_old + L1 L2 from q's defining CCX at w, with L1, L2, v_old in that span -> 1 Toffoli
Classical bits are not used (conservative).

    python inv_park_scan.py invsqrt.kmx --json park.json
"""
from __future__ import annotations

import argparse
import collections
import json
import time

import numpy as np

from kmx_sim import State, affine_basis, load_lines, pack_bool, parse


def popcount64(x: int) -> int:
    return bin(x).count("1")


def run_sim(lines, xs, width, seed, hook=None):
    """Replays the circuit on inputs `xs`; returns (live mask after each op, condition depth before each op)."""
    st = State(lines, len(xs), width, seed)
    for i in range(width):
        st.q[i] = pack_bool(((xs >> np.uint64(i)) & np.uint64(1)).astype(bool), st.nwords)
    nq = st.nq
    live = 0
    for i in range(nq):
        if np.any(st.q[i] & st.ALL):
            live |= 1 << i
    masks = np.zeros(len(lines), dtype=object)
    depth = np.zeros(len(lines), dtype=np.int32)
    d = 0
    for step, ln in enumerate(lines):
        op, toks, qs, cond = parse(ln)
        depth[step] = d
        if op == "PUSH_CONDITION":
            d += 1
        elif op == "POP_CONDITION":
            d -= 1
        m = None if op in ("PUSH_CONDITION", "POP_CONDITION", "APPEND_TO_REGISTER", "REGISTER") else st.mask(cond)
        if hook is not None and m is not None:
            hook(step, op, qs, st, "pre")
        st.apply(op, toks, qs, cond, m)
        if op in ("X", "CX", "CCX", "SWAP", "CSWAP", "HMR"):
            for i in qs:
                if np.any(st.q[i] & st.ALL):
                    live |= 1 << i
                else:
                    live &= ~(1 << i)
        masks[step] = live
        if hook is not None and m is not None:
            hook(step, op, qs, st, "post")
    return masks, depth, nq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("--max-x", type=int, default=3133452)
    ap.add_argument("--width", type=int, default=22)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seed2", type=int, default=2)
    ap.add_argument("--options", type=int, default=4, help="recompute points tested per window")
    ap.add_argument("--sample", type=int, default=8192, help="random x for the candidate search (exact re-check after)")
    ap.add_argument("--json", default="park.json")
    args = ap.parse_args()
    t0 = time.perf_counter()
    lines = load_lines(args.circuit)
    parsed = [parse(ln) for ln in lines]
    full_xs = np.arange(1, args.max_x + 1, dtype=np.uint64)
    rs = np.random.default_rng(12345)
    samp_xs = np.unique(np.concatenate([np.arange(1, 1025, dtype=np.uint64),
                                        rs.integers(1, args.max_x + 1, size=args.sample).astype(np.uint64),
                                        np.array([args.max_x], dtype=np.uint64)]))
    masks, depth, nq = run_sim(lines, full_xs, args.width, args.seed)
    cnt = np.array([popcount64(int(m)) for m in masks])
    P = int(cnt.max())
    peak = np.flatnonzero(cnt == P)
    runs = np.split(peak, np.flatnonzero(np.diff(peak) != 1) + 1)
    runs = [(int(r[0]), int(r[-1])) for r in runs]
    print(f"{len(lines)} ops, {nq} qubits declared, peak {P} at {len(peak)} steps in {len(runs)} runs "
          f"[{time.perf_counter() - t0:.0f}s]", flush=True)

    touches = collections.defaultdict(list)
    for step, (op, toks, qs, cond) in enumerate(parsed):
        if op in ("APPEND_TO_REGISTER", "REGISTER"):
            continue
        for i in qs:
            touches[i].append(step)
    tarr = {i: np.array(v) for i, v in touches.items()}

    def window(i, a, b):
        """Idle window of qubit i around steps [a, b]: (s, e) with s < a, e > b, or None if touched."""
        t = tarr.get(i, np.array([], dtype=int))
        k = np.searchsorted(t, a)
        if k < len(t) and t[k] <= b:
            return None
        s = int(t[k - 1]) if k > 0 else -1
        e = int(t[k]) if k < len(t) else len(lines)
        return s, e

    groups = {}
    uncovered = []
    for ri, (a, b) in enumerate(runs):
        live_all = int(masks[a])
        for st_ in range(a, b + 1):
            live_all &= int(masks[st_])
        found = False
        for i in range(nq):
            if not (live_all >> i) & 1:
                continue
            w = window(i, a, b)
            if w is None:
                continue
            found = True
            groups.setdefault((i, w[0], w[1]), []).append(ri)
        if not found:
            uncovered.append(ri)
    print(f"idle candidates: {len(groups)} windows; runs with no idle live qubit: {len(uncovered)} "
          f"(steps {sum(runs[r][1] - runs[r][0] + 1 for r in uncovered)})", flush=True)

    # recompute points per window
    req = collections.defaultdict(list)  # step e' -> [(gid, kind)]
    defs = {}  # gid -> defining op step w (CCX into q at or before s)
    info = []
    for gid, ((i, s, e), rl) in enumerate(sorted(groups.items())):
        g = dict(qubit=i, s=s, e=e, runs=rl, steps=sum(runs[r][1] - runs[r][0] + 1 for r in rl))
        g["e_op"] = lines[e] if e < len(lines) else "END"
        g["s_op"] = lines[s] if s >= 0 else "START"
        e_tok = parsed[e][0] if e < len(lines) else "END"
        g["early_measure"] = bool(e_tok in ("HMR", "R") and parsed[e][2][0] == i and parsed[e][3] is None
                                  and depth[e] == 0)
        g["early_measure_conditional"] = bool(e_tok in ("HMR", "R") and parsed[e][2][0] == i and not g["early_measure"])
        s_tok = parsed[s][0] if s >= 0 else "START"
        g["fresh"] = bool(s >= 0 and s_tok in ("CX", "CCX") and parsed[s][2][-1] == i and s > 0
                          and not (int(masks[s - 1]) >> i) & 1)
        if s >= 0 and s_tok == "CCX" and parsed[s][2][-1] == i:
            defs[gid] = s
        last_run_end = max(runs[r][1] for r in rl)
        opts = []
        for st_ in range(e - 1, last_run_end, -1):  # latest first, then earlier ones
            if depth[st_ + 1 if st_ + 1 < len(lines) else st_] == 0 and cnt[st_] < P:
                opts.append(st_)
                if len(opts) >= args.options:
                    break
        # also the earliest point after the last covered run
        for st_ in range(last_run_end + 1, e):
            if cnt[st_] < P and (st_ + 1 >= len(lines) or depth[st_ + 1] == 0):
                if st_ not in opts:
                    opts.append(st_)
                break
        g["recompute_points"] = opts
        for st_ in opts:
            req[st_].append(gid)
        info.append(g)
    print(f"recompute points to test: {len(req)} [{time.perf_counter() - t0:.0f}s]", flush=True)

    def tests_at(st, step, gids, defsnap, results, tag, plan=None):
        live = int(masks[step])
        for gid in gids:
            if plan is not None and (gid, step) not in plan:
                continue
            g = info[gid]
            i = g["qubit"]
            v = st.q[i] & st.ALL
            others = [j for j in range(nq) if (live >> j) & 1 and j != i]
            rows = [st.q[j] & st.ALL for j in others] + [st.ALL.copy()]
            basis = affine_basis(rows)

            def red(vec):
                r = vec.copy()
                for pw, pb, bv in basis:
                    if r[pw] & pb:
                        r ^= bv
                return r
            rv = red(v)
            res = {}
            if not np.any(rv):
                res["affine"] = True
            elif plan is not None:
                key = rv.tobytes()
                for a, b in plan[(gid, step)].get("pair", []):
                    if red(st.q[a] & st.q[b] & st.ALL).tobytes() == key:
                        res.setdefault("pair", []).append([a, b])
                if plan[(gid, step)].get("orig") and gid in defsnap:
                    L1, L2, vold = defsnap[gid]
                    if not np.any(red(L1)) and not np.any(red(L2)) and not np.any(red(vold)):
                        res["orig"] = True
            else:
                key = rv.tobytes()
                pairs = []
                for x_ in range(len(others)):
                    for y_ in range(x_ + 1, len(others)):
                        a, b = others[x_], others[y_]
                        if red(st.q[a] & st.q[b] & st.ALL).tobytes() == key:
                            pairs.append([a, b])
                            if len(pairs) >= 3:
                                break
                    if len(pairs) >= 3:
                        break
                if pairs:
                    res["pair"] = pairs
                if gid in defsnap:
                    L1, L2, vold = defsnap[gid]
                    if not np.any(red(L1)) and not np.any(red(L2)) and not np.any(red(vold)):
                        res["orig"] = True
            results.setdefault(gid, {})[f"{tag}@{step}"] = res

    def replay(seed, tag, results, xs, plan=None):
        defsnap = {}
        wanted = collections.defaultdict(list)
        for gid, w in defs.items():
            wanted[w].append(gid)

        def hook(step, op, qs, st, phase):
            if phase == "pre" and step in wanted:
                for gid in wanted[step]:
                    c1, c2, tq = parsed[step][2]
                    defsnap[gid] = (st.q[c1] & st.ALL, st.q[c2] & st.ALL, st.q[tq] & st.ALL)
            if phase == "post" and step in req:
                tests_at(st, step, req[step], defsnap, results, tag, plan)
        run_sim(lines, xs, args.width, seed, hook)

    # candidate search on a random sample of x, then the exact re-check on every x (two HMR draws)
    resS = {}
    replay(args.seed, "s1", resS, samp_xs)
    plan = {}
    for gid, d in resS.items():
        for k, r in d.items():
            if r:
                plan[(gid, int(k.split("@")[1]))] = r
    print(f"sample search ({len(samp_xs)} x) done: {len(plan)} candidate (window, point) pairs "
          f"[{time.perf_counter() - t0:.0f}s]", flush=True)
    res1, res2 = {}, {}
    replay(args.seed, "s1", res1, full_xs, plan)
    print(f"exact check seed {args.seed} done [{time.perf_counter() - t0:.0f}s]", flush=True)
    replay(args.seed2, "s2", res2, full_xs, plan)
    print(f"exact check seed {args.seed2} done [{time.perf_counter() - t0:.0f}s]", flush=True)

    for gid, g in enumerate(info):
        best = None
        for st_ in g["recompute_points"]:
            a = res1.get(gid, {}).get(f"s1@{st_}", {})
            b = res2.get(gid, {}).get(f"s2@{st_}", {})
            c = None
            if a.get("affine") and b.get("affine"):
                c = 0
            elif (a.get("orig") and b.get("orig")) or (set(map(tuple, a.get("pair", []))) & set(map(tuple, b.get("pair", [])))):
                c = 1
            if c is not None and (best is None or c < best[0]):
                best = (c, st_)
        if g["early_measure"]:
            best = (0, "early-measure")
        g["best"] = best
        if best is not None and g["fresh"] and best[1] != "early-measure":
            g["net"] = best[0] - (1 if g["s_op"].startswith("CCX") else 0)
        g["tests"] = {k: v for k, v in res1.get(gid, {}).items() if v}
    ok = [g for g in info if g["best"] is not None]
    cov = set(r for g in ok for r in g["runs"])
    print(f"windows with a cheap recompute: {len(ok)}; peak runs covered by some: {len(cov)}/{len(runs)}; "
          f"steps covered {sum(runs[r][1] - runs[r][0] + 1 for r in cov)}/{len(peak)}", flush=True)
    for g in sorted(ok, key=lambda g: -g["steps"])[:30]:
        print(f"  q{g['qubit']} window ({g['s']}, {g['e']}) covers {len(g['runs'])} runs / {g['steps']} steps; "
              f"best {g['best']} fresh {g['fresh']} | s: {g['s_op']} | e: {g['e_op']}", flush=True)
    # greedy cover estimate
    left = set(range(len(runs)))
    chosen = []
    while left:
        cand = [(g["best"][0] - 0.001 * len(set(g["runs"]) & left), id(g), g) for g in ok if set(g["runs"]) & left]
        if not cand:
            break
        cost, _, g = min(cand, key=lambda t: (t[0], t[1]))
        chosen.append(g)
        left -= set(g["runs"])
    print(f"greedy cover: {len(chosen)} windows, total recompute Toffolis {sum(g['best'][0] for g in chosen)}, "
          f"runs left {len(left)} (steps {sum(runs[r][1] - runs[r][0] + 1 for r in left)})", flush=True)
    out = dict(peak=P, peak_steps=int(len(peak)), runs=runs, uncovered_runs=uncovered, windows=info,
               cover=[dict(qubit=g["qubit"], s=g["s"], e=g["e"], best=g["best"]) for g in chosen],
               runs_left=sorted(left), seconds=time.perf_counter() - t0)
    with open(args.json, "w") as fh:
        json.dump(out, fh, default=str)
    print("wrote", args.json, f"[{out['seconds']:.0f}s]")


if __name__ == "__main__":
    main()
