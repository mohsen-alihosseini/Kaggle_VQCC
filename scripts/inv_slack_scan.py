"""More free wires for invsqrt: measure a qubit early when its only remaining touches are sign fixes.

early_meas_scan.py frees a qubit from its last touch up to its own terminal HMR. Many qubits stay
alive past their last real use only because deferred repairs still read them: `Z q if b`
(or `CZ q a if b`) applies the phase (-1)^(b v) of the value v that q holds. If v is a quadratic
GF(2) polynomial of the other qubits at that step, `Z q if b` can be replaced by Z/CZ gates on
those qubits conditioned on b (free); for `CZ q a` the same works when v is affine. The HMR then
moves up to q's last *hard* touch (anything other than such a sign fix), its outcome bit keeps its
name, and the later repairs stay valid because v never changes in between.

This scan finds every such extension (exact GF(2) span tests on a bit-length-stratified x sample,
every outcome 0; each converted fix is rechecked on an independent sample with random outcomes),
adds the new free intervals to early_meas_scan's, and re-tests its recomputation chains: a chain is
a candidate when one wire is free at every step from the value's destruction to its recomputation.

    python inv_slack_scan.py circuit.kmb early.json [--n 2048] [--out slack.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from inv_repair_scan import WIDTH, span_test, stratified  # noqa: E402
from kmx_sim import State, load_lines, pack_bool, parse  # noqa: E402

PHASE_1 = ("Z",)
PHASE_2 = ("CZ",)


def simulate(lines, xs, zero, seed, snap_steps):
    st = State(lines, max_x=len(xs), width=WIDTH, seed=seed)
    xs = np.asarray(xs, dtype=np.uint64)
    for i in range(WIDTH):
        st.q[i] = pack_bool(((xs >> np.uint64(i)) & np.uint64(1)).astype(bool), st.nwords)
    if zero:
        class _Zero:
            def integers(self, lo, hi, size=None, dtype=None):
                return np.zeros(size, dtype=dtype)
        st.rng = _Zero()
    snaps = {}
    nz = np.zeros(len(lines), dtype=np.int64)   # bitmask of nonzero qubits *after* each step
    cur = {"m": 0}
    for step, ln in enumerate(lines):
        op, toks, qs, cond = parse(ln)
        m = None if op in ("PUSH_CONDITION", "POP_CONDITION", "APPEND_TO_REGISTER", "REGISTER") else st.mask(cond)
        if m is not None and step in snap_steps:
            snaps[step] = st.q.copy()
        st.apply(op, toks, qs, cond, m)
        if op not in ("PUSH_CONDITION", "POP_CONDITION", "APPEND_TO_REGISTER", "REGISTER", "BIT_INVERT",
                      "Z", "CZ", "CCZ", "Z_POW", "NEG"):
            mm = 0
            for i in range(st.nq):
                if st.q[i].any():
                    mm |= 1 << i
            cur["m"] = mm
        nz[step] = cur["m"]
    return snaps, nz


def affine_test(singles, targets, exclude):
    """span{1, s_i : i not excluded} membership for each target."""
    from kmx_sim import affine_basis, in_span
    nq = singles.shape[0]
    ok = np.ones(targets.shape[0], dtype=bool)
    rows = [np.full(singles.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF))]
    rows += [singles[i] for i in range(nq) if not exclude[i]]
    basis = affine_basis(rows)
    for t in range(targets.shape[0]):
        ok[t] = in_span(basis, targets[t])
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("circuit")
    ap.add_argument("early")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--cap", type=int, default=36)
    ap.add_argument("--out", default="slack.json")
    args = ap.parse_args()

    lines = load_lines(Path(args.circuit))
    n = len(lines)
    early = json.loads(Path(args.early).read_text())

    # touches per qubit, classified
    nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
    touches = [[] for _ in range(nq)]
    for s, ln in enumerate(lines):
        op, toks, qs, c = parse(ln)
        if op in ("APPEND_TO_REGISTER", "REGISTER", "PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "NEG"):
            continue
        for q in set(qs):
            touches[q].append((s, op, qs))
    in_block = np.zeros(n, dtype=bool)   # inside a PUSH_CONDITION block
    depth = 0
    for s, ln in enumerate(lines):
        if ln.startswith("PUSH_CONDITION"):
            depth += 1
        elif ln.startswith("POP_CONDITION"):
            depth -= 1
        in_block[s] = depth > 0

    # candidate extensions: walk back from each unconditional terminal HMR over soft touches
    cands = []
    for q in range(nq):
        tl = touches[q]
        for i, (h, op, qs) in enumerate(tl):
            if op != "HMR" or parse(lines[h])[3] is not None or in_block[h]:
                continue
            soft = []
            j = i - 1
            while j >= 0:
                s, o, qq = tl[j]
                if o in PHASE_1 and len(qq) == 1:
                    soft.append((s, 1))
                elif o in PHASE_2 and len(qq) == 2:
                    soft.append((s, 2))
                else:
                    break
                j -= 1
            if not soft or j < 0:
                continue
            hard = tl[j][0]
            cands.append(dict(q=q, hmr=h, hard=hard, soft=sorted(soft)))
    snap_steps = {s for c in cands for s, _ in c["soft"]}
    print(f"{len(cands)} HMRs preceded by sign-fix touches only; {len(snap_steps)} fix steps to test", flush=True)

    xs = stratified(np.random.default_rng(5), args.n)
    snaps, nz = simulate(lines, xs, True, 1, snap_steps)
    xs2 = stratified(np.random.default_rng(77), args.n)
    snaps2, _ = simulate(lines, xs2, False, 9, snap_steps)

    def convertible(c, sn):
        q = c["q"]
        for s, kind in c["soft"]:
            qm = sn[s]
            exc = np.zeros(qm.shape[0], dtype=np.bool_)
            exc[q] = True
            v = qm[q][None, :]
            if kind == 1:
                if not span_test(qm, v, exc)[0]:
                    return False
            else:
                if not affine_test(qm, v, exc)[0]:
                    return False
        return True

    ext = []
    for c in cands:
        # the longest convertible suffix of soft touches: try all, else drop the earliest ones
        soft = c["soft"]
        for k in range(len(soft)):
            cc = dict(c, soft=soft[k:])
            start = soft[k - 1][0] if k > 0 else c["hard"]
            if convertible(cc, snaps) and convertible(cc, snaps2):
                ext.append(dict(q=c["q"], hmr=c["hmr"], start=start, gain=soft[-1][0] - start,
                                fixes=[s for s, _ in cc["soft"]]))
                break
    print(f"{len(ext)} extensions, {sum(e['hmr'] - e['start'] for e in ext)} qubit-steps", flush=True)

    # liveness: nonzero (from the value sim) minus early_meas_scan's dead intervals minus extensions
    dead = np.zeros(n, dtype=np.int64)
    for q, lo, e in early["intervals"]:
        dead[lo:e] |= 1 << q
    live = np.array([bin(int(m) & ~int(d)).count("1") for m, d in zip(nz, dead)])
    dead2 = dead.copy()
    for e in ext:
        dead2[e["start"]:e["hmr"]] |= 1 << e["q"]
    live2 = np.array([bin(int(m) & ~int(d)).count("1") for m, d in zip(nz, dead2)])
    print(f"refined peak {live.max()} at {(live >= args.cap).sum()} steps -> "
          f"{live2.max()} at {(live2 >= args.cap).sum()} steps", flush=True)

    chains = early["misses"] + early["candidates"]
    found = []
    for f in chains:
        a, b = f["from_step"], f["chain"][0]
        if b <= a:
            continue
        before = int((live[a:b] >= args.cap).sum())
        after = int((live2[a:b] >= args.cap).sum())
        found.append(dict(step=f["step"], qubit=f["qubit"], from_step=a, chain0=b, tof=f["tof"],
                          cap_before=before, cap_after=after))
    found.sort(key=lambda f: (f["cap_after"], -f["tof"]))
    print("chains, fewest steps at the cap after the extension:")
    for f in found[:25]:
        print(f"  value at line {f['step'] + 1} q{f['qubit']} tof {f['tof']:.3f} window {f['from_step'] + 1}-"
              f"{f['chain0'] + 1} (span {f['chain0'] - f['from_step']}): cap steps {f['cap_before']} -> {f['cap_after']}")
    Path(args.out).write_text(json.dumps(dict(extensions=ext, chains=found), indent=0, default=int))


if __name__ == "__main__":
    main()
