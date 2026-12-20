"""Lower lambda_eff of a dfthcsos factorization at fixed angle words (circuits unchanged).

Only W (the per-basis weights w) and H2_I (w_B = W_native + sum_b w) move; the loader circuits,
their angle words and every resource count stay the same, so the chemistry cost changes exactly
by the factor lambda_eff(new) / lambda_eff(old). Constraints: error_1 and error_2 may not exceed
their starting values (or --target, if lower), so the fit never moves closer to the 20 mHa gates
than the start.

Method: projected gradient. Each step moves along -grad lambda_eff projected onto the tangent
space of the two error constraints, then restores both errors to their targets with a Newton
step in the span of their gradients (torch float64, fixed eigenvector assignment, zero weights
stay zero). Every accepted point is re-scored with the official numpy evaluator
(dfthcsos.verify.evaluate_words); the output keeps the best officially-checked point.

    python scripts/chem_refit.py submission.npz --out refit.npz [--iters 200] [--report r.json]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.verify import evaluate_words, load_inputs

torch.set_default_dtype(torch.float64)


def official(params: dict, words, edges, brot: int) -> dict:
    inputs = load_inputs(params)
    return evaluate_words(inputs, words, edges, brot)


class Model:
    def __init__(self, params: dict, brot: int, device: str):
        inputs = load_inputs(params)
        ref = inputs.ref
        self.dev = device
        words, edges = params["angle_words"], params["tree_edges"]
        u = dm.reconstruct_u_vectors(np.asarray(words) / (1 << (brot - 1)), edges)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        n = u.shape[1]
        R, B, C = inputs.w.shape
        self.shape = (R, B, C)
        v1 = u[:n]
        u2 = u[n:].reshape(R, B, n)
        tei = np.asarray(ref["tei"], dtype=np.float64)
        oei = np.asarray(ref["oei"], dtype=np.float64)
        S = np.asarray(inputs.S, dtype=np.float64)
        eta = ref["electrons"]
        h1_thc = oei - 0.5 * np.einsum("prrq->pq", tei)
        self.hbase = torch.tensor(h1_thc - 0.5 * eta * S + inputs.beta_1 * np.eye(n), device=device)
        self.const_sos = float(ref["ecore"] - eta * inputs.beta_1)
        self.e_upper = float(inputs.energy_upper)
        lo, hi = np.tril_indices(n)
        off = np.where(lo != hi, math.sqrt(2.0), 1.0)
        pk = u2[:, :, lo] * u2[:, :, hi] * off  # (R, B, P)
        eye = np.eye(n)
        packS, packI = S[lo, hi] * off, eye[lo, hi] * off
        Rm = tei[lo[:, None], hi[:, None], lo[None, :], hi[None, :]] * off[:, None] * off[None, :]
        Rm += 0.5 * (np.outer(packS, packI) + np.outer(packI, packS))
        self.pk = torch.tensor(pk, device=device)
        self.R = torch.tensor(Rm, device=device)
        self.u2 = torch.tensor(u2, device=device)
        self.v1 = torch.tensor(v1, device=device)
        self.n = n
        self.perm = None
        self.alts = []  # competing assignments: (rows, perm cols, alt cols)

    def find_alts(self, E: np.ndarray, k: int = 8):
        """The k cheapest alternatives to self.perm: best matching that forbids each (j, perm[j])."""
        ov = np.abs(self.v1.detach().cpu().numpy() @ E)
        base = ov[np.arange(self.n), self.perm].sum()
        seen, alts = set(), []
        for j in range(self.n):
            t = ov.copy()
            t[j, self.perm[j]] = -1e9
            r, c = linear_sum_assignment(-t)
            alt = np.empty(self.n, dtype=np.int64)
            alt[r] = c
            rows = np.flatnonzero(alt != self.perm)
            key = tuple(rows.tolist()) + tuple(alt[rows].tolist())
            if key in seen:
                continue
            seen.add(key)
            gap = base - ov[np.arange(self.n), alt].sum()
            alts.append((gap, rows, self.perm[rows], alt[rows]))
        alts.sort(key=lambda a: a[0])
        self.alts = [(torch.tensor(r, device=self.dev), torch.tensor(p, device=self.dev), torch.tensor(a, device=self.dev))
                     for _, r, p, a in alts[:k]]
        return [(float(g), r.tolist(), a.tolist()) for g, r, _, a in alts[:k]]

    def metrics(self, w: torch.Tensor, Wn: torch.Tensor, fix_perm: bool = True):
        x = torch.einsum("rbk,rbc->rck", self.pk, w).reshape(-1, self.pk.shape[-1])
        res = x.T @ x - self.R
        e2 = torch.sqrt(torch.sum(res * res))
        a = torch.einsum("rbc,rc->rb", w, Wn)
        h1p = self.hbase - torch.einsum("rb,rbp,rbq->pq", a, self.u2, self.u2)
        lam, E = torch.linalg.eigh(h1p)
        if self.perm is None or not fix_perm:
            ov = np.abs((self.v1 @ E).detach().cpu().numpy())
            rows, cols = linear_sum_assignment(-ov)
            perm = np.empty(self.n, dtype=np.int64)
            perm[rows] = cols
            if self.perm is None:
                self.perm = perm
            elif not np.array_equal(perm, self.perm):
                return None
        ovt = torch.abs(self.v1 @ E)
        gaps = torch.stack([ovt[r, p].sum() - ovt[r, a].sum() for r, p, a in self.alts]) if self.alts else None
        lm = lam[torch.tensor(self.perm, device=self.dev)]
        rebuilt = torch.einsum("j,jp,jq->pq", lm, self.v1, self.v1)
        e1 = torch.sqrt(torch.sum((rebuilt - h1p) ** 2))
        wB = Wn + w.sum(1)
        Lam = torch.sum(torch.abs(lam)) + 0.25 * torch.sum((torch.abs(w).sum(1) + torch.abs(wB)) ** 2)
        e_sos = self.const_sos - (torch.sum(torch.abs(lam)) - torch.sum(lam)) - 0.5 * torch.sum(Wn ** 2)
        gap = self.e_upper - e_sos
        leff = torch.sqrt(gap * (2 * Lam - gap))
        return dict(leff=leff, e1=e1, e2=e2, Lam=Lam, gap=gap, gaps=gaps, E=E)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=Path("refit.json"))
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--target", type=float, default=None, help="cap both errors at this value")
    ap.add_argument("--gap-floor", type=float, default=1e-6, help="assignment gaps may not fall below min(start, this)")
    ap.add_argument("--gap-abs", action="store_true", help="bound every gap by --gap-floor itself")
    ap.add_argument("--alts", type=int, default=12)
    ap.add_argument("--err-margin", type=float, default=None, help="errors may rise to 0.02 - this")
    ap.add_argument("--egap-margin", type=float, default=None, help="keep E_gap >= floor + this (default: start value)")
    ap.add_argument("--official-every", type=int, default=10)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(args.npz, allow_pickle=False) as z:
        params = {k: np.array(z[k]) for k in z.files}
    words, edges = params["angle_words"], params["tree_edges"]
    t0 = time.time()
    base = official(params, words, edges, args.brot)
    print("official start:", {k: base[k] for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")}, flush=True)
    model = Model(params, args.brot, dev)
    w0 = np.asarray(params["W"], dtype=np.float64)
    Wn0 = np.asarray(params["H2_I"], dtype=np.float64) - w0.sum(1)
    mask = torch.tensor(w0 != 0, device=dev)
    w = torch.tensor(w0, device=dev)
    Wn = torch.tensor(Wn0, device=dev)
    m0 = model.metrics(w, Wn)
    alts = model.find_alts(m0["E"].detach().cpu().numpy(), k=args.alts)
    print("closest competing assignments (gap, rows, alt cols):")
    for g, r, a in alts:
        print(f"   {g:.6e}  rows {r}  -> {a}")
    m0 = model.metrics(w, Wn)
    print(f"torch start: leff {m0['leff'].item():.15f} e1 {m0['e1'].item():.15e} e2 {m0['e2'].item():.15e} "
          f"(official leff {base['lambda_eff']:.15f}); device {dev}", flush=True)
    t1 = min(base["error_1"], args.target or 1.0)
    t2 = min(base["error_2"], args.target or 1.0)
    if args.err_margin is not None:
        t1 = t2 = 0.02 - args.err_margin
    print(f"error targets {t1:.18f} {t2:.18f}", flush=True)
    gap0 = 3.914898 + args.egap_margin if args.egap_margin is not None else base["E_gap"]
    offg = m0["gap"].item() - base["E_gap"]
    print(f"E_gap start {base['E_gap']:.15f}, floor 3.914898, kept >= {gap0:.15f}", flush=True)
    off1 = m0["e1"].item() - base["error_1"]
    off2 = m0["e2"].item() - base["error_2"]
    gbound = torch.minimum(m0["gaps"].detach(), torch.tensor(args.gap_floor, device=dev))
    if args.gap_abs:
        gbound = torch.full_like(gbound, args.gap_floor)
    print("gap bounds:", [f"{v:.3e}" for v in gbound.tolist()], flush=True)
    R, B, C = model.shape
    nW = R * B * C

    def unflat(v):
        return v[:nW].reshape(R, B, C), v[nW:].reshape(R, C)

    def cons(m):
        """Residuals: equality e1, e2 (zero at target); gaps as g - bound (must stay >= 0)."""
        return (torch.stack([m["e1"] - (t1 + off1 - 2e-15), m["e2"] - (t2 + off2 - 2e-15),
                             (gap0 + offg + 2e-14) - m["gap"]]), m["gaps"] - gbound)

    def grads(w, Wn):
        w = w.clone().requires_grad_(True)
        Wn = Wn.clone().requires_grad_(True)
        m = model.metrics(w, Wn)
        outs = [m["leff"], m["e1"], m["e2"], -m["gap"]] + list(m["gaps"])
        G = []
        for o in outs:
            gw, gW = torch.autograd.grad(o, (w, Wn), retain_graph=True, allow_unused=True)
            gw = torch.zeros_like(w) if gw is None else gw
            gW = torch.zeros_like(Wn) if gW is None else gW
            G.append(torch.cat([(gw * mask).reshape(-1), gW.reshape(-1)]))
        return {k: (v.detach() if torch.is_tensor(v) else v) for k, v in m.items()}, torch.stack(G)

    def restore(w, Wn, A, act_gaps):
        """Newton on e1, e2 (to target) and active gaps (to bound + tiny)."""
        for _ in range(6):
            m = model.metrics(w, Wn)
            if m is None:
                return None
            eq, gp = cons(m)
            r = torch.cat([eq + 3e-15, gp[act_gaps] - 1e-12]) if len(act_gaps) else eq + 3e-15
            if torch.all(eq <= 0) and torch.all(eq > -1e-13) and torch.all(gp >= 0):
                return w, Wn, m
            nu = torch.linalg.lstsq(A @ A.T, -r.unsqueeze(1)).solution.squeeze(1)
            dw, dW = unflat(A.T @ nu)
            w, Wn = w + dw * mask, Wn + dW
        m = model.metrics(w, Wn)
        if m is None:
            return None
        eq, gp = cons(m)
        return (w, Wn, m) if torch.all(eq <= 0) and torch.all(gp >= 0) else None

    best = dict(leff=base["lambda_eff"], w=w0.copy(), Wn=Wn0.copy(), metrics=base)
    step = 1e-7
    history = []
    for it in range(args.iters):
        m, G = grads(w, Wn)
        if not torch.all(torch.isfinite(G)):
            print(f"it {it}: non-finite gradient; stop")
            break
        gf, Ge, Gg = G[0], G[1:4], G[4:]
        _, gp = cons(m)
        act = (gp < 1e-8).nonzero().flatten().tolist()
        A = torch.cat([Ge, Gg[act]]) if act else Ge
        coef = torch.linalg.lstsq(A @ A.T, (A @ gf).unsqueeze(1)).solution.squeeze(1)
        d = -(gf - A.T @ coef)
        dn = torch.linalg.norm(d)
        if not torch.isfinite(dn) or dn == 0:
            print(f"it {it}: zero projected gradient; stop")
            break
        d = d / dn
        accepted = None
        while step > 1e-15:
            dw, dW = unflat(d * step)
            res = restore(w + dw * mask, Wn + dW, A, act)
            if res is not None and res[2]["leff"] < m["leff"]:
                accepted = res
                step *= 2.0
                break
            step *= 0.25
        if accepted is None:
            print(f"it {it}: no descent step (active gaps {act}); stop")
            break
        w, Wn, m2 = accepted
        history.append(dict(it=it, leff=float(m2["leff"]), step=step, act=act))
        if it % args.official_every == 0 or it == args.iters - 1:
            wn, Wnn = w.detach().cpu().numpy(), Wn.detach().cpu().numpy()
            trial = dict(params, W=wn, H2_I=Wnn + wn.sum(1))
            o = official(trial, words, edges, args.brot)
            ok = (o["gap_in_domain"] and o["error_1"] <= t1 + 1e-15 and o["error_2"] <= t2 + 1e-15
                  and o["Lambda"] > 49.0 and o["E_gap"] >= gap0 - 1e-15 and o["E_gap"] > 3.914898)
            print(f"it {it}: torch leff {m2['leff'].item():.15f} e1 {m2['e1'].item():.12e} | official leff "
                  f"{o['lambda_eff']:.15f} e1 {o['error_1']:.15e} e2 {o['error_2']:.15e} Egap {o['E_gap']:.15f} ok {ok} step {step:.2e} "
                  f"act {act} min gap {float(m2['gaps'].min()):.3e} gain {base['lambda_eff'] - o['lambda_eff']:.3e} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            if ok and o["lambda_eff"] < best["leff"]:
                best = dict(leff=o["lambda_eff"], w=wn.copy(), Wn=Wnn.copy(), metrics=o)
                np.savez(args.out, **trial)
            np.savez("refit_last.npz", **trial)
            if not ok and o["error_1"] > t1 + 1e-12:
                print("   official e1 disagrees with the model (assignment changed?); stop")
                break
    out = dict(params, W=best["w"], H2_I=best["Wn"] + best["w"].sum(1))
    np.savez(args.out, **out)
    chk = official(out, words, edges, args.brot)
    rel = chk["lambda_eff"] / base["lambda_eff"]
    print(f"saved: official lambda_eff {chk['lambda_eff']:.15f} e1 {chk['error_1']:.15e} e2 {chk['error_2']:.15e} "
          f"vs start {base['lambda_eff']:.15f}: ratio {rel:.15f}; score factor {rel ** (-1 / 3):.15f}")
    args.report.write_text(json.dumps(dict(start=base, best=chk, ratio=rel, alts=alts, history=history),
                                      indent=1, default=float))


if __name__ == "__main__":
    main()
