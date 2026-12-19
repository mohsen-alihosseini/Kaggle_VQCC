"""Find the DQI verification shots a circuit fails, with their full inputs, and replay them.

The official verifier (dqi/verify_submission_dqi.py) only counts failures. This script draws the
*same* shot stream (same seeds, same RNG call order as `sample_shots`, same simulator seeds per
batch) and records every failing shot: kind (value / phase), error weight, positions, values,
syndromes, MBUC outcomes, which syndrome registers changed and which ancillas stayed dirty.

  hunt    python dqi_failure_hunt.py hunt  dqi.kmb --salts priv-a,priv-b --out hunt.json
          (a salt "" means the public seed; results are rewritten after every salt)
  replay  python dqi_failure_hunt.py replay dqi.kmb --from hunt.json --seeds 4 --out replay.json
          every recorded failing input is simulated as a batch of 256 copies under fresh simulator
          seeds: a fraction near 1 means the input alone fails, a small one that it depends on
          the random HMR outcomes.
  weight  python dqi_failure_hunt.py weight dqi.kmb --k 35,34 --batches 40 --out weight.json
          shots of one fixed error weight (otherwise the verifier's sampler) -> failures per weight.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import kickmix as km
from dqi import verify_submission_dqi as V

SPEC = V.ProblemSpecDQI.benchmark_instance()
BATCH = V.DEFAULT_BATCH_SIZE


def sample_detail(tables, rng, num_shots, weight_probs, fixed_k=None):
    """`V.sample_shots` with identical RNG calls, also returning each shot's weight, positions, values."""
    max_value = (1 << tables.degree) - 1
    if fixed_k is None:
        weights = rng.choice(len(weight_probs), size=num_shots, p=weight_probs)
    else:
        weights = np.full(num_shots, fixed_k)
    mbuc = rng.integers(0, max_value, size=(num_shots, SPEC.m), endpoint=True, dtype=np.int64)
    syndromes = np.zeros((num_shots, SPEC.n), dtype=np.int64)
    phases = np.zeros(num_shots, dtype=bool)
    rows = np.arange(1, SPEC.n + 1, dtype=np.int64)[:, None]
    detail = [([], [])] * num_shots
    for shot in np.flatnonzero(weights):
        k = int(weights[shot])
        pos = rng.choice(SPEC.m, size=k, replace=False)
        vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
        exps = (tables.log[vals][None, :] + rows * pos[None, :]) % tables.order
        syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)
        phases[shot] = sum(int(x).bit_count() for x in vals & mbuc[shot, pos]) & 1 == 1
        detail[shot] = (pos.tolist(), vals.tolist())
    return syndromes, mbuc, phases, weights, detail


class Runner:
    def __init__(self, path: str):
        self.circuit = km.Circuit.from_file(path)
        self.hash = V._circuit_sha256(self.circuit)
        syn, mb, self.anc = V.validate_registers(self.circuit, SPEC)
        self.syn, self.mb = km.array(syn), km.array(mb)
        self.anc_ids = [int(str(q)[1:]) if str(q)[0] == 'q' else i for i, q in enumerate(self.anc)]
        self.tables = V.FieldTables(km.GF2Field(SPEC.degree))
        self.wp = V.optimal_dqi_weights(SPEC.m, SPEC.max_errors, SPEC.degree, SPEC.r) ** 2

    def simulate(self, syndromes, mbuc, phases, sim_seed):
        sim = km.Simulator(batch_size=len(syndromes), debug_print=False, counting_operations=True, seed=sim_seed)
        sim.use_same_registers_as(self.circuit)
        inp = V.to_bits(syndromes, SPEC.degree)
        sim.write_across_shots(self.syn, inp)
        sim.write_across_shots(self.mb, V.to_bits(mbuc, SPEC.degree))
        sim.do(self.circuit)
        flipped = sim.read_phase_flipped_across_shots()
        diff = sim.read_across_shots(self.syn) ^ inp
        junk = sim.read_across_shots(self.anc) if len(self.anc) else np.zeros((0, len(syndromes)), bool)
        val = diff.any(axis=0) | junk.any(axis=0)
        ph = (flipped ^ phases) & ~val
        return val, ph, diff, junk, sim.operation_statistics().num_toffoli_like

    def batch_tasks(self, salt: str, seed: int | None = None):
        base = V._initial_seed(self.hash, salt) if seed is None else seed
        starts = range(0, SPEC.num_shots, BATCH)
        seeds = np.random.SeedSequence(base, pool_size=8).generate_state(8 * len(starts), dtype=np.uint64).reshape(-1, 2, 4)
        return [(s, int.from_bytes(seeds[i, 0], 'little'), int.from_bytes(seeds[i, 1], 'little'))
                for i, s in enumerate(starts)]


def describe(r: Runner, kind, idx, syndromes, mbuc, weights, detail, diff, junk, extra):
    pos, vals = detail[idx]
    dirty = np.flatnonzero(junk[:, idx]).tolist()
    changed = sorted({b // SPEC.degree for b in np.flatnonzero(diff[:, idx]).tolist()})
    return dict(extra, kind=kind, shot=int(idx), weight=int(weights[idx]), positions=pos, values=vals,
                syndromes=syndromes[idx].tolist(), mbuc=mbuc[idx].tolist(),
                changed_syndrome_registers=changed, dirty_ancillas=len(dirty),
                dirty_ancilla_qubits=[r.anc_ids[i] for i in dirty[:64]])


def cmd_hunt(a):
    r = Runner(a.circuit)
    out = {'circuit_sha256': r.hash, 'salts': {}}
    runs = [(f'seed{x}', int(x)) for x in a.seeds.split(',')] if a.seeds else [(s, None) for s in a.salts.split(',')]
    for salt, seed in runs:
        t0 = time.time()
        tasks = r.batch_tasks(salt, seed)[:a.max_batches or None]

        def job(task):
            start, rng_seed, sim_seed = task
            rng = np.random.default_rng(rng_seed)
            syn, mb, ph, w, det = sample_detail(r.tables, rng, BATCH, r.wp)
            val, phe, diff, junk, tof = r.simulate(syn, mb, ph, sim_seed)
            fails = [describe(r, 'value', i, syn, mb, w, det, diff, junk, {'start': start, 'rng_seed': rng_seed, 'sim_seed': sim_seed})
                     for i in np.flatnonzero(val)]
            fails += [describe(r, 'phase', i, syn, mb, w, det, diff, junk, {'start': start, 'rng_seed': rng_seed, 'sim_seed': sim_seed})
                      for i in np.flatnonzero(phe)]
            return fails, np.bincount(w, minlength=SPEC.max_errors + 1).tolist(), tof

        res = V._run_parallel(job, tasks, a.workers)
        fails = [f for fl, _, _ in res for f in fl]
        wcount = np.sum([c for _, c, _ in res], axis=0).tolist()
        tof = sum(t for _, _, t in res) / (len(tasks) * BATCH)
        out['salts'][salt] = {'failures': fails, 'weight_counts': wcount, 'toffoli': tof, 'seconds': time.time() - t0}
        print(f'salt {salt!r}: {len(fails)} failures '
              f'{[(f["kind"], f["weight"], f["dirty_ancillas"], f["changed_syndrome_registers"][:6]) for f in fails]}  '
              f'T {tof:.2f}  {time.time() - t0:.0f}s', flush=True)
        Path(a.out).write_text(json.dumps(out))


def cmd_replay(a):
    r = Runner(a.circuit)
    hunt = json.loads(Path(a.from_).read_text())
    fails = [f for s in hunt['salts'].values() for f in s['failures']]
    rng = np.random.default_rng(12345)
    tasks = []
    for fi, f in enumerate(fails):
        for j in range(a.seeds):
            tasks.append((fi, j, int(rng.integers(0, 2 ** 63))))

    def job(task):
        fi, j, seed = task
        f = fails[fi]
        syn = np.tile(np.array(f['syndromes'], np.int64), (BATCH, 1))
        mb = np.tile(np.array(f['mbuc'], np.int64), (BATCH, 1))
        pos, vals = f['positions'], f['values']
        ph = np.full(BATCH, sum(int(v & f['mbuc'][p]).bit_count() for p, v in zip(pos, vals)) & 1 == 1)
        val, phe, diff, junk, _ = r.simulate(syn, mb, ph, seed)
        return fi, int(val.sum()), int(phe.sum())

    res = V._run_parallel(job, tasks, a.workers)
    summary = []
    for fi, f in enumerate(fails):
        v = sum(x[1] for x in res if x[0] == fi)
        p = sum(x[2] for x in res if x[0] == fi)
        n = a.seeds * BATCH
        summary.append({'kind': f['kind'], 'weight': f['weight'], 'copies': n, 'value_fail': v, 'phase_fail': p})
        print(f'failure {fi} ({f["kind"]}, weight {f["weight"]}): replayed {n} copies -> value {v}, phase {p}', flush=True)
    Path(a.out).write_text(json.dumps(summary, indent=1))


def cmd_weight(a):
    r = Runner(a.circuit)
    out = {}
    for k in [int(x) for x in a.k.split(',')]:
        t0 = time.time()
        ss = np.random.SeedSequence(a.seed + 1000 * k).generate_state(2 * a.batches, dtype=np.uint64).reshape(-1, 2)
        tasks = [(i, int(ss[i, 0]), int(ss[i, 1])) for i in range(a.batches)]

        def job(task):
            i, rng_seed, sim_seed = task
            rng = np.random.default_rng(rng_seed)
            syn, mb, ph, w, det = sample_detail(r.tables, rng, BATCH, r.wp, fixed_k=k)
            val, phe, diff, junk, _ = r.simulate(syn, mb, ph, sim_seed)
            fails = [describe(r, 'value', j, syn, mb, w, det, diff, junk, {'rng_seed': rng_seed, 'sim_seed': sim_seed}) for j in np.flatnonzero(val)]
            fails += [describe(r, 'phase', j, syn, mb, w, det, diff, junk, {'rng_seed': rng_seed, 'sim_seed': sim_seed}) for j in np.flatnonzero(phe)]
            return fails

        fails = [f for fl in V._run_parallel(job, tasks, a.workers) for f in fl]
        out[k] = {'shots': a.batches * BATCH, 'num_failures': len(fails),
                  'num_value': sum(f['kind'] == 'value' for f in fails), 'failures': fails[:a.max_records]}
        print(f'weight {k}: {len(fails)} failures in {a.batches * BATCH} shots '
              f'({sum(f["kind"] == "value" for f in fails)} value, {sum(f["kind"] == "phase" for f in fails)} phase)  '
              f'{time.time() - t0:.0f}s', flush=True)
        Path(a.out).write_text(json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    h = sub.add_parser('hunt'); h.add_argument('circuit'); h.add_argument('--salts', default='')
    h.add_argument('--seeds', default='', help='explicit base seeds (same inputs for every circuit), instead of salts')
    h.add_argument('--max-batches', type=int, default=0, help='only the first B batches (testing)')
    rp = sub.add_parser('replay'); rp.add_argument('circuit'); rp.add_argument('--from', dest='from_', required=True)
    rp.add_argument('--seeds', type=int, default=4)
    w = sub.add_parser('weight'); w.add_argument('circuit'); w.add_argument('--k', required=True)
    w.add_argument('--batches', type=int, default=40); w.add_argument('--seed', type=int, default=7)
    w.add_argument('--max-records', type=int, default=50, help='failing shots kept per weight in the JSON')
    for p in (h, rp, w):
        p.add_argument('--out', required=True); p.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    {'hunt': cmd_hunt, 'replay': cmd_replay, 'weight': cmd_weight}[a.cmd](a)


if __name__ == '__main__':
    main()
