"""Cut a kickmix .kmb circuit into consecutive segments that a Simulator can run one after another.

`Segmenter(path).segment(a, b)` returns a km.Circuit holding ops [a, b) with the original header fields,
registers and qubit/bit numbering, so `sim.do(seg)` for consecutive segments equals `sim.do(full)`.
Boundaries must sit outside PUSH_CONDITION blocks (`boundaries()` picks such ops near an even grid).

Layout (this kickmix, version 2): 104-byte header [magic 16 B | version, num_qubits, num_bits, num_registers (u32)
| 9 x u64 counts: ops, 3-qubit, 2-qubit, col-7, col-8, col-9, col-10, 0, 0], the registers, then (tag u64,
nbytes u64, data) columns 1..11: 1 opcodes (u8), 2-4 three-qubit operands, 5-6 two-qubit operands, 7 one-qubit
and HMR qubits, 8 bit operands (HMR, BIT_INVERT), 9 condition bits (PUSH_CONDITION and +128 ops), 10 Z_POW
angles, 11 trailer (copied).

    python kmb_segments.py circuit.kmb --check 8     # self-test: full run == segmented run on random inputs
"""
from __future__ import annotations

import argparse
import io
import struct

import numpy as np

import kickmix as km

# operand columns used by an op, by (opcode & 127) >> 4
_COLS = {0: (), 1: (7,), 2: (5, 6), 3: (2, 3, 4), 4: (8,), 5: (7, 8)}


class Segmenter:
    def __init__(self, path: str):
        self.raw = open(path, 'rb').read() if isinstance(path, str) else path
        raw = self.raw
        self.head = bytearray(raw[:104])
        nreg = struct.unpack_from('<I', raw, 28)[0]
        i = 104
        for _ in range(nreg):
            i += 16 + struct.unpack_from('<Q', raw, i + 8)[0]
        self.regs = raw[104:i]
        self.cols = {}
        while i < len(raw):
            tag, n = struct.unpack_from('<QQ', raw, i)
            i += 16
            self.cols[tag] = (i, n)
            i += n
        off, n = self.cols[1]
        self.ops = np.frombuffer(raw, np.uint8, n, off)
        base = (self.ops & 127) >> 4
        cond = self.ops >= 128
        # prefix counts of entries consumed in each column before op k (uint32; columns 2-4 and 5-6 share one)
        self.pref = {}
        for c in (2, 5, 7, 8, 9):
            if c == 9:
                use = cond
            else:
                use = np.isin(base, [cat for cat, cs in _COLS.items() if c in cs])
            pre = np.zeros(len(self.ops) + 1, np.uint32)
            np.cumsum(use, out=pre[1:], dtype=np.uint32)
            self.pref[c] = pre
            del use
        self.pref[3] = self.pref[4] = self.pref[2]
        self.pref[6] = self.pref[5]
        for c in range(2, 10):
            off, n = self.cols.get(c, (0, 0))
            assert self.pref[c][-1] * 4 == n, f'column {c}: {self.pref[c][-1]} entries vs {n} bytes'
        step = (self.ops == 129).astype(np.int8) - (self.ops == 1).astype(np.int8)
        depth = np.cumsum(step, dtype=np.int32)
        self.depth_before = np.empty(len(self.ops), np.int32)
        self.depth_before[0] = 0
        self.depth_before[1:] = depth[:-1]
        del step, depth

    def __len__(self):
        return len(self.ops)

    def boundaries(self, step: int) -> list[int]:
        """Cut points about `step` ops apart, each at an op outside every condition block."""
        out = [0]
        n = len(self.ops)
        k = step
        while k < n:
            j = k
            while j < n and self.depth_before[j] != 0:
                j += 1
            if j < n and j > out[-1]:
                out.append(j)
            k = max(j, k) + step
        out.append(n)
        return out

    def segment(self, a: int, b: int) -> km.Circuit:
        assert self.depth_before[a] == 0 and (b == len(self.ops) or self.depth_before[b] == 0)
        head = bytearray(self.head)
        p = self.pref
        nq, nb = struct.unpack_from('<2I', self.raw, 20)
        # self-cancelling padding so the segment uses the last qubit and bit id (the loader checks the header
        # counts against the highest ids used): X q_last twice, BIT_INVERT b_last twice
        pad_ops = (b'\x11\x11' if nq else b'') + (b'\x42\x42' if nb else b'')
        pad7 = struct.pack('<2I', nq - 1, nq - 1) if nq else b''
        pad8 = struct.pack('<2I', nb - 1, nb - 1) if nb else b''
        d = {c: int(p[c][b]) - int(p[c][a]) for c in (2, 5, 7, 8, 9)}
        counts = [b - a + len(pad_ops), d[2], d[5], d[7] + len(pad7) // 4, d[8] + len(pad8) // 4, d[9], 0, 0, 0]
        struct.pack_into('<9Q', head, 32, *counts)
        out = io.BytesIO()
        out.write(head)
        out.write(self.regs)
        for tag in sorted(self.cols):
            off, n = self.cols[tag]
            if tag == 1:
                data = self.raw[off + a: off + b] + pad_ops
            elif 2 <= tag <= 9:
                data = self.raw[off + 4 * int(p[tag][a]): off + 4 * int(p[tag][b])]
                data += pad7 if tag == 7 else pad8 if tag == 8 else b''
            elif tag == 10:
                assert n == 0, 'Z_POW angles not supported'
                data = b''
            else:
                data = self.raw[off: off + n]
            out.write(struct.pack('<QQ', tag, len(data)))
            out.write(data)
        out.seek(0)
        return km.Circuit.from_file(out, format='kmb')


def _check(path: str, segments: int, shots: int = 64):
    full = km.Circuit.from_file(path)
    sg = Segmenter(path)
    cuts = sg.boundaries(max(1, len(sg) // segments))
    rng = np.random.default_rng(5)
    nq = full.num_qubits
    regs = [km.q(k) for k in range(nq)]
    reg_qubits = {int(str(e)[1:]) for r in full.register_data.values() for e in r if isinstance(e, km.q)}
    inp = rng.integers(0, 2, size=(len(reg_qubits), shots)).astype(bool)
    arr_in = km.array([km.q(k) for k in sorted(reg_qubits)])

    def run(circs):
        sim = km.Simulator(batch_size=shots, debug_print=False, counting_operations=True, seed=11)
        sim.use_same_registers_as(full)
        if len(reg_qubits):
            sim.write_across_shots(arr_in, inp)
        for c in circs:
            sim.do(c)
        try:
            ph = sim.read_phase_flipped_across_shots()
        except ValueError:      # rotations present: compare per-shot phases
            ph = np.array([sim.read_shot_phase(k) for k in range(shots)])
        return sim.read_across_shots(km.array(regs)), ph, sim.operation_statistics().num_toffoli_like

    a = run([full])
    b = run([sg.segment(x, y) for x, y in zip(cuts, cuts[1:])])
    same = (a[0] == b[0]).all() and (a[1] == b[1]).all() and a[2] == b[2]
    print(f'{path}: {len(sg)} ops, {len(cuts) - 1} segments, identical={same}, toffoli {a[2]} vs {b[2]}')
    return same


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('circuit')
    ap.add_argument('--check', type=int, default=8, help='number of segments for the self-test')
    a = ap.parse_args()
    raise SystemExit(0 if _check(a.circuit, a.check) else 1)
