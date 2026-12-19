"""Localize a DQI decoder failure by matching register states between two circuits.

Runs circuit A (fails some inputs) and circuit B (passes them) segment by segment on one batch: the recorded
failing inputs first, then random passing inputs from the verifier's sampler. After every segment it hashes the
70 syndrome registers S0..S69 (840 bits, in register order) of every shot. A checkpoint pair (i in A, j in B) is
*matched* when every passing shot has identical register contents at A_i and B_j: both circuits are then at the
same algorithmic state. The first matched pair at which a failing shot differs brackets where A goes wrong.

    python dqi_trace_compare.py A.kmb B.kmb --fails hunt.json --step 20000 --out trace.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import kickmix as km
from dqi import verify_submission_dqi as V
from kmb_segments import Segmenter

SPEC = V.ProblemSpecDQI.benchmark_instance()
BATCH = 256


def batch_inputs(fails, seed):
    tables = V.FieldTables(km.GF2Field(SPEC.degree))
    rng = np.random.default_rng(seed)
    syn, mb, ph = V.sample_shots(SPEC, tables, rng, BATCH)
    for k, f in enumerate(fails):
        syn[k] = f['syndromes']
        mb[k] = f['mbuc']
        ph[k] = sum(int(v & f['mbuc'][p]).bit_count() for p, v in zip(f['positions'], f['values'])) & 1 == 1
    return syn, mb, ph


def trace(path, step, syn, mb, ph):
    t0 = time.time()
    circuit = km.Circuit.from_file(path)
    syn_q, mb_b, anc = V.validate_registers(circuit, SPEC)
    syn_arr = km.array(syn_q)
    sg = Segmenter(path)
    cuts = sg.boundaries(step)
    sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=True, seed=4242)
    sim.use_same_registers_as(circuit)
    inp = V.to_bits(syn, SPEC.degree)
    sim.write_across_shots(syn_arr, inp)
    sim.write_across_shots(km.array(mb_b), V.to_bits(mb, SPEC.degree))
    del circuit
    hashes = np.zeros((len(cuts), BATCH), np.uint64)

    def snap(k):
        bits = sim.read_across_shots(syn_arr)                       # (840, BATCH)
        packed = np.packbits(bits, axis=0)                           # (105, BATCH)
        for s in range(BATCH):
            hashes[k, s] = int.from_bytes(hashlib.blake2b(packed[:, s].tobytes(), digest_size=8).digest(), 'little')

    snap(0)
    for k, (a, b) in enumerate(zip(cuts, cuts[1:]), start=1):
        sim.do(sg.segment(a, b))
        snap(k)
    final = sim.read_across_shots(syn_arr) ^ inp
    junk = sim.read_across_shots(anc)
    val = final.any(axis=0) | junk.any(axis=0)
    phase = (sim.read_phase_flipped_across_shots() ^ ph) & ~val
    print(f'{path}: {len(cuts) - 1} segments in {time.time() - t0:.0f}s; value fails {np.flatnonzero(val).tolist()[:12]}'
          f' phase fails {np.flatnonzero(phase).tolist()[:12]}', flush=True)
    return cuts, hashes, val, phase


def dump(path, step, syn, mb, out, lo=0):
    """Packed state of all qubits (register qubits first, in register order) after every segment from op `lo`."""
    t0 = time.time()
    circuit = km.Circuit.from_file(path)
    syn_q, mb_b, anc = V.validate_registers(circuit, SPEC)
    allq = km.array(list(syn_q) + list(anc))
    sg = Segmenter(path)
    cuts = [c for c in sg.boundaries(step) if c >= lo]
    if cuts[0] != lo:
        cuts = [lo] + cuts
    sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=True, seed=4242)
    sim.use_same_registers_as(circuit)
    sim.write_across_shots(km.array(syn_q), V.to_bits(syn, SPEC.degree))
    sim.write_across_shots(km.array(mb_b), V.to_bits(mb, SPEC.degree))
    del circuit
    if lo:
        sim.do(sg.segment(0, lo))
    states = np.zeros((len(cuts), BATCH, (len(syn_q) + len(anc) + 7) // 8), np.uint8)
    states[0] = np.packbits(sim.read_across_shots(allq), axis=0).T
    for k, (a, b) in enumerate(zip(cuts, cuts[1:]), start=1):
        sim.do(sg.segment(a, b))
        states[k] = np.packbits(sim.read_across_shots(allq), axis=0).T
    np.savez_compressed(out, cuts=np.array(cuts, np.int64), states=states,
                        anc=np.array([int(str(q)[1:]) for q in anc]), nsyn=len(syn_q))
    print(f'dumped {len(cuts)} checkpoints of {path} in {time.time() - t0:.0f}s -> {out}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('a'); ap.add_argument('b', nargs='?')
    ap.add_argument('--dump', help='write packed states of circuit A to this .npz instead of comparing')
    ap.add_argument('--lo', type=int, default=0, help='first op of the dump')
    ap.add_argument('--fails', nargs='+', required=True)
    ap.add_argument('--kinds', default='value')
    ap.add_argument('--step', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=99)
    ap.add_argument('--out', default='trace.json')
    a = ap.parse_args()
    fails = []
    for p in a.fails:
        d = json.loads(Path(p).read_text())
        for salt, s in d['salts'].items():
            fails += [dict(f, src=salt) for f in s['failures'] if f['kind'] in a.kinds.split(',')]
    fails = fails[:16]
    nf = len(fails)
    syn, mb, ph = batch_inputs(fails, a.seed)
    if a.dump:
        dump(a.a, a.step, syn, mb, a.dump, a.lo)
        return
    ca, ha, va, pa = trace(a.a, a.step, syn, mb, ph)
    cb, hb, vb, pb = trace(a.b, a.step, syn, mb, ph)
    good = np.flatnonzero(~(va | pa | vb | pb))
    good = good[good >= nf]
    # signature of a checkpoint = hash of the passing shots' register hashes
    sig_b = {}
    for j in range(len(cb)):
        sig_b.setdefault(hashlib.blake2b(hb[j, good].tobytes(), digest_size=16).digest(), []).append(j)
    matches = []
    for i in range(len(ca)):
        js = sig_b.get(hashlib.blake2b(ha[i, good].tobytes(), digest_size=16).digest())
        if js:
            agree = [bool(ha[i, f] == hb[js[0], f]) for f in range(nf)]
            matches.append(dict(a_cut=int(ca[i]), b_cuts=[int(cb[j]) for j in js[:4]], n_b=len(js), fail_agree=agree))
    print(f'{len(matches)} matched checkpoints of {len(ca)} in A ({len(good)} passing shots used)', flush=True)
    last = {f: None for f in range(nf)}
    first_bad = {f: None for f in range(nf)}
    for m in matches:
        for f, ok in enumerate(m['fail_agree']):
            if ok and first_bad[f] is None:
                last[f] = m['a_cut']
            elif not ok and first_bad[f] is None:
                first_bad[f] = m['a_cut']
    for f in range(nf):
        print(f"fail {f} ({fails[f]['src']} {fails[f]['kind']} k={fails[f]['weight']}): A value_fail={bool(va[f])} "
              f"B value_fail={bool(vb[f])}; last agreeing matched A cut {last[f]}, first disagreeing {first_bad[f]}",
              flush=True)
    Path(a.out).write_text(json.dumps(dict(a=a.a, b=a.b, step=a.step, matches=matches, last=last,
                                           first_bad=first_bad, fails=[{k: f[k] for k in ('src', 'kind', 'weight')}
                                                                       for f in fails]), indent=1))


if __name__ == '__main__':
    main()
