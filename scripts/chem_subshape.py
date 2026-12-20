"""Chemistry headroom test: can a cheaper (R, B, C) shape keep the frontier's accuracy margin?

Warm-starts sub-shapes from the frontier table (9,127,45) and polishes the two-body vectors u and
weights w continuously (FP32 Adam on the exact Gram form of error_2, exact FP64 checks), with the
same step budget for every shape, including the frontier shape itself as the control.
error_2 depends on the weights only through the per-group PSD matrices M_rho = sum_c w_c w_c^T,
so the sub-shape starts are exact reductions:

  C-trim  (R,B,C'<C):  rank-C' eigen-truncation of every M_rho;
  B-trim  (R,B'<B,C):  drop the B-B' vectors of each group with the smallest diag(M_rho);
  R-trim  (R'<R,B,C):  drop the groups with the smallest trace(M_rho).

Optional rounding probe (--round): takes the polished control, rounds its tree angles naively
to brot bits (6, 7, 8), refits w only, and reports error_2, to compare naive rounding noise with
the noise the shipped 7-bit table carries.

    python chem_subshape.py --table refit.npz --shapes "9,127,45 9,127,40" --steps 40000 --out res.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch


def reference(comp: Path):
    sys.path.insert(0, str(comp / "verifiers"))
    from dfthcsos.scoreinfra.reference import load_reference, load_fixed_shifts
    from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower
    ref = load_reference(comp / "verifiers" / "dfthcsos" / "FeMoCo76o113e.fcidump")
    sh = load_fixed_shifts()
    n = int(ref["orbitals"])
    S = np.asarray(symmetric_from_lower(sh["Hsym_lower"], n), dtype=np.float64)
    T = np.asarray(ref["tei"], dtype=np.float64).copy()
    d = np.arange(n)
    T[:, :, d, d] += 0.5 * S[:, :, None]
    T[d, d, :, :] += 0.5 * S[None, :, :]
    tr, tc = np.tril_indices(n)
    sc = np.where(tr == tc, 1.0, math.sqrt(2.0))
    Ts = T[tr, tc][:, tr, tc] * (sc[:, None] * sc[None, :])
    return n, 0.5 * (Ts + Ts.T), tr, tc, sc


def decode(words: np.ndarray, edges: np.ndarray, brot: int) -> np.ndarray:
    theta = np.pi * words / 2 ** (brot - 1)
    v = np.zeros((words.shape[0], words.shape[1] + 1))
    v[:, 0] = 1.0
    for t, (p, c) in enumerate(edges):
        a, b = v[:, p].copy(), v[:, c].copy()
        co, si = np.cos(theta[:, t]), np.sin(theta[:, t])
        v[:, p] = co * a - si * b
        v[:, c] = si * a + co * b
    return v


def encode(vecs: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Tree angles (theta/pi in [0, 2)) of unit vectors: the inverse of decode."""
    v = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    v = v.copy()
    th = np.zeros((v.shape[0], len(edges)))
    for t in range(len(edges) - 1, -1, -1):
        p, c = edges[t]
        a, b = v[:, p], v[:, c]
        th[:, t] = np.arctan2(b, a)
        v[:, p] = np.hypot(a, b)
        v[:, c] = 0.0
    return np.mod(th / np.pi, 2.0)


class Model:
    def __init__(self, Ts: np.ndarray, sc: np.ndarray, tr, tc, dev, k_trunc=800):
        self.dev = dev
        ev, U = np.linalg.eigh(Ts)
        o = np.argsort(ev)[::-1]
        ev, U = ev[o], U[:, o]
        self.norm_sq = float(np.sum(ev ** 2))
        self.T64 = torch.tensor(Ts, dtype=torch.float64, device=dev)
        self.VK = torch.tensor(U[:, :k_trunc] * np.sqrt(np.clip(ev[:k_trunc], 0, None))[None, :],
                               dtype=torch.float32, device=dev)
        self.tail = 1e3 * math.sqrt(float(np.sum(ev[k_trunc:] ** 2)))
        self.tr = torch.tensor(tr, device=dev)
        self.tc = torch.tensor(tc, device=dev)
        self.sc32 = torch.tensor(sc, dtype=torch.float32, device=dev)
        self.sc64 = torch.tensor(sc, dtype=torch.float64, device=dev)

    def X(self, u, w, sc):
        un = u * torch.rsqrt(torch.sum(u * u, dim=2, keepdim=True).clamp_min(1e-24))
        uu = (un[:, :, self.tr] * un[:, :, self.tc]) * sc[None, None, :]
        return torch.bmm(w.transpose(1, 2), uu).reshape(-1, uu.shape[-1])

    @torch.no_grad()
    def e2(self, u, w) -> float:
        X = self.X(u.to(self.dev).double(), w.to(self.dev).double(), self.sc64)
        G = X @ X.T
        val = torch.sum(G * G) - 2.0 * torch.sum((X @ self.T64) * X) + self.norm_sq
        return 1e3 * math.sqrt(max(float(val), 0.0))

    def polish(self, u0, w0, steps, lr_u, lr_w, tag, log, fix_u=False, eval_every=5000):
        u = torch.nn.Parameter(torch.tensor(u0, dtype=torch.float32, device=self.dev))
        w = torch.nn.Parameter(torch.tensor(w0, dtype=torch.float32, device=self.dev))
        groups = [{"params": [w], "lr": lr_w}] + ([] if fix_u else [{"params": [u], "lr": lr_u}])
        opt = torch.optim.Adam(groups)
        best = (self.e2(u, w), u.detach().double().cpu().numpy(), w.detach().double().cpu().numpy())
        hist = [(0, best[0])]
        t0 = time.perf_counter()
        for s in range(1, steps + 1):
            prog = 0.5 * (1 + math.cos(math.pi * s / steps))
            for g, lr in zip(opt.param_groups, [lr_w, lr_u]):
                g["lr"] = lr * (0.02 + 0.98 * prog)
            opt.zero_grad(set_to_none=True)
            X = self.X(u, w, self.sc32)
            G = X @ X.T
            XV = X @ self.VK
            loss = torch.sum(G * G) - 2.0 * torch.sum(XV * XV)
            loss.backward()
            opt.step()
            if s % eval_every == 0 or s == steps:
                e = self.e2(u, w)
                hist.append((s, e))
                if e < best[0]:
                    best = (e, u.detach().double().cpu().numpy(), w.detach().double().cpu().numpy())
                log(f"[{tag}] step {s:6d}: e2 {e:8.4f} mHa  best {best[0]:8.4f}  "
                    f"{1e3 * (time.perf_counter() - t0) / s:.2f} ms/step")
        return best, hist


def trim(u, w, shape):
    R, B, C = u.shape[0], u.shape[1], w.shape[2]
    R2, B2, C2 = shape
    M = np.einsum("rbc,rdc->rbd", w, w)
    if R2 < R:
        keep = np.sort(np.argsort(-np.trace(M, axis1=1, axis2=2))[:R2])
        u, w, M = u[keep], w[keep], M[keep]
    if B2 < B:
        uu, ww = [], []
        for r in range(R2):
            keep = np.sort(np.argsort(-np.diag(M[r]))[:B2])
            uu.append(u[r, keep]); ww.append(w[r, keep])
        u, w = np.stack(uu), np.stack(ww)
        M = np.einsum("rbc,rdc->rbd", w, w)
    if C2 != w.shape[2]:
        ww = np.zeros((R2, B2, C2))
        for r in range(R2):
            lam, V = np.linalg.eigh(M[r])
            lam, V = lam[::-1][:C2], V[:, ::-1][:, :C2]
            ww[r, :, :len(lam)] = V * np.sqrt(np.clip(lam, 0, None))[None, :]
        w = ww
    return u, w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--shapes", required=True, help="space-separated R,B,C")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr-u", type=float, default=4e-4)
    ap.add_argument("--lr-w", type=float, default=2e-4)
    ap.add_argument("--round", action="store_true", help="naive-rounding probe on the polished control")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    comp = Path(os.environ.get("VQCC_COMP", "/kaggle/input/google-verifiable-quantum-circuit-compilation"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = open(args.out, "a")

    def log(msg):
        print(msg, flush=True)

    def emit(rec):
        out.write(json.dumps(rec) + "\n"); out.flush(); log("RESULT " + json.dumps(rec))

    t0 = time.perf_counter()
    n, Ts, tr, tc, sc = reference(comp)
    model = Model(Ts, sc, tr, tc, dev)
    del Ts
    log(f"reference ready in {time.perf_counter() - t0:.1f}s, tail(K=800) {model.tail:.3f} mHa, device {dev}")

    z = np.load(args.table)
    words, edges, w_front = z["angle_words"], z["tree_edges"], z["W"]
    R, B, C = w_front.shape
    vecs = decode(words, edges, 7)
    u_front = vecs[n:].reshape(R, B, n)
    e_ship = model.e2(torch.tensor(u_front), torch.tensor(w_front))
    rt = decode(np.rint(encode(vecs, edges) * 64).astype(np.int64) % 128, edges, 7)
    log(f"shipped table e2 {e_ship:.6f} mHa (verifier: 20.0); max |decode(encode(v)) - v| "
        f"{np.abs(rt - vecs).max():.2e}")
    emit({"shape": [R, B, C], "kind": "shipped", "e2": e_ship})

    sys.path.insert(0, str(comp / "verifiers"))
    from dfthcsos.verify import heuristic_costs
    control = None
    for spec in args.shapes.split():
        shape = tuple(int(x) for x in spec.split(","))
        u0, w0 = trim(u_front, w_front, shape)
        e_init = model.e2(torch.tensor(u0), torch.tensor(w0))
        log(f"=== shape {shape}: start e2 {e_init:.4f} mHa")
        (e_best, ub, wb), hist = model.polish(u0, w0, args.steps, args.lr_u, args.lr_w, str(shape), log)
        h = heuristic_costs(n, *shape, 7)
        rec = {"shape": list(shape), "kind": "polish", "e2_start": e_init, "e2": e_best, "hist": hist,
               "steps": args.steps, "heur_T": h["toffoli"], "heur_Q": h["qubits"]}
        emit(rec)
        np.savez(Path(args.out).with_name(f"poly_{'_'.join(map(str, shape))}.npz"), U=ub, w=wb)
        if shape == (R, B, C):
            control = (ub, wb, e_best)

    if args.round and control is not None:
        ub, wb, e_c = control
        allv = np.concatenate([vecs[:n], ub.reshape(-1, n)])
        th = encode(allv, edges)
        for brot in (8, 7, 6):
            q = np.rint(th * 2 ** (brot - 1)).astype(np.int64) % (2 ** brot)
            uq = decode(q, edges, brot)[n:].reshape(R, B, n)
            e_raw = model.e2(torch.tensor(uq), torch.tensor(wb))
            (e_w, _, _), _ = model.polish(uq, wb, 8000, 0.0, 1e-4, f"round{brot}", log, fix_u=True,
                                          eval_every=2000)
            emit({"shape": [R, B, C], "kind": f"naive_round_{brot}", "e2_cont": e_c, "e2_raw": e_raw,
                  "e2_wrefit": e_w, "noise_mha2": e_w ** 2 - e_c ** 2})
    log(f"done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
