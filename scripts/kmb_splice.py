"""Diff kickmix .kmb circuits op by op and splice rewritten regions from one lineage member into another.

  diff    python kmb_splice.py diff A.kmb B.kmb                 regions where B rewrites A
  graft   python kmb_splice.py graft BASE.kmb DONOR.kmb TARGET.kmb OUT.kmb [--regions 0,2]
          TARGET = BASE with some rewrites R_i (BASE -> TARGET) applied; DONOR = BASE with rewrites D_k applied.
          OUT = TARGET with the selected DONOR rewrites D_k added (each must touch BASE ops that TARGET left
          unchanged), e.g. BASE = d601314d, DONOR = Atakan V27 (regions 1-3), TARGET = frontier (region 2 + windows).

Ops are compared by a 64-bit hash of (opcode, every operand: qubits, bit, condition bit). Columns as in
kmb_segments.py (version-2 layout, no Z_POW angles).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time

import numpy as np

_USE = {2: (3,), 3: (3,), 4: (3,), 5: (2,), 6: (2,), 7: (1, 5), 8: (4, 5)}  # column -> op categories using it
_K = {c: np.uint64(k) for c, k in zip(range(1, 10), (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
                                                      0x27D4EB2F165667C5, 0x94D049BB133111EB, 0xBF58476D1CE4E5B9,
                                                      0xD6E8FEB86659FD93, 0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53))}


class Kmb:
    def __init__(self, path: str):
        self.path = path
        self.raw = open(path, 'rb').read()
        raw = self.raw
        self.head = raw[:104]
        self.num_qubits, self.num_bits = struct.unpack_from('<2I', raw, 20)
        nreg = struct.unpack_from('<I', raw, 28)[0]
        i = 104
        for _ in range(nreg):
            i += 16 + struct.unpack_from('<Q', raw, i + 8)[0]
        self.regs = raw[104:i]
        self.cols, self.trailer = {}, {}
        while i < len(raw):
            tag, n = struct.unpack_from('<QQ', raw, i)
            i += 16
            if tag == 1:
                self.ops = np.frombuffer(raw, np.uint8, n, i)
            elif 2 <= tag <= 9:
                self.cols[tag] = np.frombuffer(raw, '<u4', n // 4, i)
            elif tag == 10:
                assert n == 0, 'Z_POW angles not supported'
            else:
                self.trailer[tag] = raw[i:i + n]
            i += n
        self.n = len(self.ops)
        self.base = (self.ops & 127) >> 4

    def use(self, c: int) -> np.ndarray:
        if c == 9:
            return self.ops >= 128
        return np.isin(self.base, _USE[c])

    def count(self, c: int, k: int) -> int:
        """Entries of column c consumed by ops [0, k)."""
        if c == 9:
            return int(np.count_nonzero(self.ops[:k] >= 128))
        return int(np.count_nonzero(np.isin(self.base[:k], _USE[c])))

    def hashes(self) -> np.ndarray:
        h = self.ops.astype(np.uint64) * _K[1]
        for c in range(2, 10):
            mask = self.use(c)
            assert int(mask.sum()) == len(self.cols[c]), (c, int(mask.sum()), len(self.cols[c]))
            v = np.zeros(self.n, np.uint64)
            v[mask] = self.cols[c].astype(np.uint64) + np.uint64(1)
            h += v * _K[c]
            del v, mask
        return h

    def piece(self, a: int, b: int) -> dict:
        out = {1: self.ops[a:b].tobytes()}
        for c in range(2, 10):
            out[c] = self.cols[c][self.count(c, a):self.count(c, b)].tobytes()
        return out


def first_mismatch(hA, i, hB, j, chunk=1 << 23):
    n = min(len(hA) - i, len(hB) - j)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        neq = np.flatnonzero(hA[i + s:i + e] != hB[j + s:j + e])
        if len(neq):
            return s + int(neq[0])
    return n


def diff(hA, hB, probe=1500, step=40, reach=300_000, window=600_000):
    regions, i, j = [], 0, 0
    while True:
        k = first_mismatch(hA, i, hB, j)
        i, j = i + k, j + k
        if i >= len(hA) and j >= len(hB):
            return regions
        if i >= len(hA) or j >= len(hB):
            regions.append((i, len(hA), j, len(hB)))
            return regions
        found = None
        for s in range(0, reach, step):
            p = i + s
            if p + probe > len(hA):
                break
            blk = hA[p:p + probe]
            seg = hB[j:j + window]
            for c in np.flatnonzero(seg == blk[0]):
                q = j + int(c)
                if q + probe <= len(hB) and np.array_equal(hB[q:q + probe], blk):
                    found = (p, q)
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f'no resync after mismatch at A[{i}] / B[{j}]')
        p, q = found
        while p > i and q > j and hA[p - 1] == hB[q - 1]:
            p, q = p - 1, q - 1
        regions.append((i, p, j, q))
        i, j = p, q


def write(pieces, like: Kmb, out_path: str, num_bits: int):
    cols = {c: b''.join(p[c] for p in pieces) for c in range(1, 10)}
    head = bytearray(like.head)
    struct.pack_into('<I', head, 24, num_bits)
    counts = [len(cols[1]), len(cols[2]) // 4, len(cols[5]) // 4, len(cols[7]) // 4, len(cols[8]) // 4,
              len(cols[9]) // 4, 0, 0, 0]
    struct.pack_into('<9Q', head, 32, *counts)
    with open(out_path, 'wb') as f:
        f.write(head)
        f.write(like.regs)
        for tag in range(1, 10):
            f.write(struct.pack('<QQ', tag, len(cols[tag])))
            f.write(cols[tag])
        f.write(struct.pack('<QQ', 10, 0))
        for tag, data in sorted(like.trailer.items()):
            f.write(struct.pack('<QQ', tag, len(data)))
            f.write(data)


def describe(name, regs):
    for r, (a0, a1, b0, b1) in enumerate(regs):
        print(f'  {name}[{r}]: A[{a0:,}:{a1:,}] ({a1 - a0} ops) -> B[{b0:,}:{b1:,}] ({b1 - b0} ops)', flush=True)


def cmd_diff(a):
    A, B = Kmb(a.a), Kmb(a.b)
    regs = diff(A.hashes(), B.hashes(), probe=a.probe, step=a.step)
    describe('diff', regs)


def graft(base, donor, target, hb, hd, ht, rd, rt, pick, out_path, log=print):
    """Graft donor regions `pick` (indices into rd = diff(base, donor)) into target; rt = diff(base, target).
    Returns (report, sha256). Raises ValueError when a picked region overlaps a different target rewrite."""
    pieces, pos = [], 0                       # pos: next target op to copy
    report = []
    for r in pick:
        a0, a1, d0, d1 = rd[r]
        # target offset at a0 from target rewrites that end before a0; none may overlap [a0, a1)
        off, same = 0, False
        for t0_, t1_, u0, u1 in rt:
            if t1_ <= a0 and not (t0_ == a0 == t1_):
                off = (u1 - t1_)
            elif t0_ < a1 or (t0_ == a0 and t1_ == a1):
                if (t0_, t1_) == (a0, a1) and np.array_equal(ht[u0:u1], hd[d0:d1]):
                    same = True      # the target already carries this donor rewrite
                    break
                raise ValueError(f'donor region {r} {(a0, a1)} overlaps a different target rewrite {(t0_, t1_)}')
        if same:
            log(f'donor region {r}: already in target, skipped')
            report.append(dict(region=r, base=[a0, a1], donor=[d0, d1], skipped='already in target'))
            continue
        s0, s1 = a0 + off, a1 + off
        assert np.array_equal(ht[s0:s1], hb[a0:a1]), f'target ops for donor region {r} differ from base'
        assert s0 >= pos
        pieces.append(target.piece(pos, s0))
        pieces.append(donor.piece(d0, d1))
        pos = s1
        bits = donor.cols[8][donor.count(8, d0):donor.count(8, d1)]
        report.append(dict(region=r, base=[a0, a1], donor=[d0, d1], target=[s0, s1],
                           donor_bits=sorted({int(x) for x in bits})))
        log(f'graft donor region {r}: target[{s0:,}:{s1:,}] ({s1 - s0} ops) <- donor[{d0:,}:{d1:,}] '
            f'({d1 - d0} ops), {len(set(bits.tolist()))} bit ids, max {int(bits.max()) if len(bits) else -1}')
    pieces.append(target.piece(pos, target.n))
    num_bits = max(target.num_bits, donor.num_bits)
    write(pieces, target, out_path, num_bits)
    h = hashlib.sha256()
    with open(out_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return report, h.hexdigest()


def cmd_graft(a):
    t0 = time.time()
    base, donor, target = Kmb(a.base), Kmb(a.donor), Kmb(a.target)
    hb, hd, ht = base.hashes(), donor.hashes(), target.hashes()
    print(f'loaded + hashed in {time.time() - t0:.0f}s: ops base {base.n:,} donor {donor.n:,} target {target.n:,}',
          flush=True)
    rd, rt = diff(hb, hd, probe=a.probe, step=a.step), diff(hb, ht, probe=a.probe, step=a.step)
    describe('donor', rd)
    describe('target', rt)
    pick = range(len(rd)) if not a.regions else [int(x) for x in a.regions.split(',')]
    try:
        report, h = graft(base, donor, target, hb, hd, ht, rd, rt, pick, a.out, log=lambda m: print(m, flush=True))
    except ValueError as e:
        raise SystemExit(str(e))
    print(f'wrote {a.out} sha256 {h}', flush=True)
    if a.json:
        json.dump(dict(donor_regions=rd, target_regions=rt, grafts=report, sha256=h), open(a.json, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('diff'); d.add_argument('a'); d.add_argument('b')
    g = sub.add_parser('graft'); g.add_argument('base'); g.add_argument('donor'); g.add_argument('target')
    g.add_argument('out'); g.add_argument('--regions', default=''); g.add_argument('--json')
    for p in (d, g):
        p.add_argument('--probe', type=int, default=1500, help='ops in a resync block')
        p.add_argument('--step', type=int, default=40, help='stride when searching for a resync block')
    a = ap.parse_args()
    {'diff': cmd_diff, 'graft': cmd_graft}[a.cmd](a)


if __name__ == '__main__':
    main()
