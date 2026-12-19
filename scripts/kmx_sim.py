"""Bit-packed classical value simulator for kickmix circuits (shared by the analysis scripts).

Every shot is one input x in [1, max_x] (bit i of word w = shot 64*w + i). Qubit values are
simulated exactly for classical gates; HMR outcomes are random per shot (seeded); phases are
ignored. `run(lines, on_op)` calls `on_op(step, op, qs, mask, state)` *before* applying each op.
"""

from __future__ import annotations

import collections
from pathlib import Path

import numpy as np


def load_lines(path: Path) -> list[str]:
    path = Path(path)
    if path.suffix == ".kmx":
        text = path.read_text()
    else:
        import kickmix as km

        text = str(km.Circuit.from_file(str(path)))
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def pack_bool(b: np.ndarray, nwords: int) -> np.ndarray:
    full = np.zeros(nwords * 64, dtype=bool)
    full[: len(b)] = b
    return np.packbits(full.reshape(-1, 8)[:, ::-1]).view("<u8").copy()


def parse(ln: str):
    toks = ln.split()
    cond = None
    if "if" in toks:
        k = toks.index("if")
        cond = int(toks[k + 1][1:])
        toks = toks[:k]
    qs = [int(t[1:]) for t in toks[1:] if t[0] == "q" and t[1:].isdigit()]
    return toks[0], toks, qs, cond


class State:
    def __init__(self, lines: list[str], max_x: int, width: int, seed: int = 1):
        self.lines = lines
        self.nq = 1 + max(int(t[1:]) for ln in lines for t in ln.split() if t[0] == "q" and t[1:].isdigit())
        self.nwords = (max_x + 63) // 64
        xs = np.arange(1, max_x + 1, dtype=np.uint64)
        self.ALL = pack_bool(np.ones(max_x, dtype=bool), self.nwords)
        self.q = np.zeros((self.nq, self.nwords), dtype=np.uint64)
        for i in range(width):
            self.q[i] = pack_bool(((xs >> np.uint64(i)) & np.uint64(1)).astype(bool), self.nwords)
        self.rng = np.random.default_rng(seed)
        self.bits: dict[int, np.ndarray] = collections.defaultdict(lambda: np.zeros(self.nwords, dtype=np.uint64))
        self.stack: list[np.ndarray] = []
        # taint[i]: value of qubit i may depend on measurement outcomes (not a pure function of x)
        self.taint = np.zeros(self.nq, dtype=bool)
        self.cond_active = False

    def mask(self, cond):
        m = self.ALL
        for c in self.stack:
            m = m & c
        if cond is not None:
            m = m & self.bits[cond]
        return m

    def frac(self, m) -> float:
        return float(np.bitwise_count(m).sum()) / float(np.bitwise_count(self.ALL).sum())

    def apply(self, op, toks, qs, cond, m):
        q = self.q
        t = self.taint
        ca = cond is not None or len(self.stack) > 0
        if op == "X":
            t[qs[0]] |= ca
        elif op == "CX":
            t[qs[1]] |= t[qs[0]] | ca
        elif op == "CCX":
            t[qs[2]] |= t[qs[0]] | t[qs[1]] | ca
        elif op == "SWAP":
            a, b = qs
            if ca:
                t[a] = t[b] = True
            else:
                t[a], t[b] = t[b], t[a]
        elif op == "CSWAP":
            c, a, b = qs
            if ca or t[c] or t[a] or t[b]:
                t[a] = t[b] = True
        elif op == "HMR":
            t[qs[0]] = ca
        if op == "PUSH_CONDITION":
            self.stack.append(self.bits[cond] if cond is not None else self.ALL)
        elif op == "POP_CONDITION":
            self.stack.pop()
        elif op == "X":
            q[qs[0]] ^= m
        elif op == "CX":
            q[qs[1]] ^= q[qs[0]] & m
        elif op == "CCX":
            q[qs[2]] ^= q[qs[0]] & q[qs[1]] & m
        elif op == "SWAP":
            a, b = qs
            d = (q[a] ^ q[b]) & m
            q[a] ^= d
            q[b] ^= d
        elif op == "CSWAP":
            c, a, b = qs
            d = (q[a] ^ q[b]) & q[c] & m
            q[a] ^= d
            q[b] ^= d
        elif op == "HMR":
            bidx = int(toks[2][1:])
            r = self.rng.integers(0, 2**63, size=self.nwords, dtype=np.uint64) ^ (
                self.rng.integers(0, 2, size=self.nwords, dtype=np.uint64) << np.uint64(63))
            self.bits[bidx] = (self.bits[bidx] & ~m) | (r & m)
            q[qs[0]] &= ~m
        elif op == "BIT_INVERT":
            bidx = int(toks[1][1:])
            self.bits[bidx] = self.bits[bidx] ^ m
        elif op in ("Z", "CZ", "CCZ", "Z_POW", "NEG", "APPEND_TO_REGISTER", "REGISTER"):
            pass
        else:
            raise ValueError(f"unknown op {op!r}")

    def run(self, on_op=None):
        for step, ln in enumerate(self.lines):
            op, toks, qs, cond = parse(ln)
            m = None if op in ("PUSH_CONDITION", "POP_CONDITION", "APPEND_TO_REGISTER", "REGISTER") else self.mask(cond)
            if on_op is not None and m is not None:
                on_op(step, op, qs, m, self)
            self.apply(op, toks, qs, cond, m)


def affine_basis(rows: list[np.ndarray]):
    """GF(2) echelon basis of packed rows: list of (word, bit, vector)."""
    basis = []
    for r in rows:
        r = r.copy()
        for pw, pb, v in basis:
            if r[pw] & pb:
                r ^= v
        nz = np.flatnonzero(r)
        if len(nz):
            w = nz[0]
            word = int(r[w])
            basis.append((w, np.uint64(word & -word), r))
    return basis


def in_span(basis, g: np.ndarray) -> bool:
    r = g.copy()
    for pw, pb, v in basis:
        if r[pw] & pb:
            r ^= v
    return not np.any(r)
