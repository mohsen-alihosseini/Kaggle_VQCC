"""Attribute DQI failure classes to decoder regions.

Diffs BASE against each donor (kmb_splice.diff), grafts every donor region on its own into TARGET (kmb_splice.graft)
and replays recorded failing inputs (dqi_failure_hunt JSON) on each single-region graft, next to TARGET itself. A
region whose graft passes an input that TARGET fails, or fails one that TARGET passes, carries that failure class.

    python dqi_region_attr.py BASE TARGET --donor V27=v27.kmb:0,2 --donor OLD=old.kmb:4-17,13-17+20 \
        --fails a.json b.json --out attr.json [--keep V27[0]]

A region spec is a comma list of groups; each group ('4-17', '13+15') is grafted together.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import kmb_splice as K
import dqi_failure_hunt as H
import dqi_diff_replay as D


def expand(item: str) -> list[int]:
    """'4-6+9' -> [4, 5, 6, 9]."""
    out = []
    for part in item.split('+'):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('base')
    ap.add_argument('target')
    ap.add_argument('--donor', action='append', required=True, help='NAME=PATH[:r1,r2] (default: every region)')
    ap.add_argument('--fails', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--tmp', default='region_graft.kmb')
    ap.add_argument('--keep', default='', help='comma list of labels (e.g. V27[0]) whose graft file is kept')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--probe', type=int, default=1500, help='ops in a diff resync block')
    ap.add_argument('--step', type=int, default=40, help='stride when searching for a resync block')
    a = ap.parse_args()

    def log(m):
        print(m, flush=True)

    fails = D.load_fails(a.fails)
    keep = {x for x in a.keep.split(',') if x}
    out = {'fails': [{k: f[k] for k in ('src', 'kind', 'weight')} for f in fails], 'diffs': {}, 'rows': []}

    def save():
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=1)

    def run(label, path, extra):
        t0 = time.time()
        r = H.Runner(path)
        st = int(r.circuit.operation_statistics().num_toffoli_like)
        rows = D.replay_inputs(r, fails, a.workers)
        del r
        out['rows'].append(dict(label=label, static_toffoli=st, results=rows, **extra))
        log(f'{label}: Tmax={st} ' + ' '.join(f"{x['value_fail']}/{x['phase_fail']}" for x in rows)
            + f'  ({time.time() - t0:.0f}s)')
        save()

    run('target', a.target, {})
    t0 = time.time()
    base, target = K.Kmb(a.base), K.Kmb(a.target)
    hb, ht = base.hashes(), target.hashes()
    rt = K.diff(hb, ht, probe=a.probe, step=a.step)
    K.describe('target', rt)
    out['diffs']['target'] = rt
    log(f'base + target loaded and diffed in {time.time() - t0:.0f}s')
    for spec in a.donor:
        name, rest = spec.split('=', 1)
        path, _, regs = rest.partition(':')
        donor = K.Kmb(path)
        hd = donor.hashes()
        try:
            rd = K.diff(hb, hd, probe=a.probe, step=a.step)
        except RuntimeError as e:
            log(f'{name}: diff failed ({e})')
            out['diffs'][name] = str(e)
            save()
            continue
        K.describe(name, rd)
        out['diffs'][name] = rd
        groups = [(x, expand(x)) for x in regs.split(',')] if regs else [(str(r), [r]) for r in range(len(rd))]
        for tag, rg in groups:
            label = f'{name}[{tag}]'
            info = dict(regions=rg, base_ops=sum(rd[r][1] - rd[r][0] for r in rg),
                        donor_ops=sum(rd[r][3] - rd[r][2] for r in rg))
            try:
                rep, sha = K.graft(base, donor, target, hb, hd, ht, rd, rt, rg, a.tmp, log=log)
            except ValueError as e:
                log(f'{label}: skipped ({e})')
                out['rows'].append(dict(label=label, skipped=str(e), **info))
                save()
                continue
            if rep and all(x.get('skipped') for x in rep):
                log(f'{label}: already in target')
                out['rows'].append(dict(label=label, skipped='already in target', **info))
                save()
                continue
            run(label, a.tmp, dict(sha256=sha, graft=rep, **info))
            if label in keep:
                shutil.copy(a.tmp, f'{label.replace("[", "_").replace("]", "")}.kmb')
        del donor, hd
    if os.path.exists(a.tmp):
        os.unlink(a.tmp)


if __name__ == '__main__':
    main()
