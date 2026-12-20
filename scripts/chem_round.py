"""Chemistry rounding test: how much error does rounding a continuous table to 7-bit words cost?

Starts from a continuous two-body fit (U, w) of a shape (R, B, C) (e.g. a `poly_*.npz` of
chem_subshape.py), keeps the frontier's 76 one-body words and tree, and rounds the 75 angle
columns of the R*B two-body rows batch by batch (J = 5, batches 0..14 in order):

  1. round the 5 columns of the batch, then hold them fixed;
  2. heal: Adam on the still-free angles and on w for --heal steps;
  3. after the last batch, polish w alone, then a local search on the words
     (moves of +-1 word, +-2 where the code fixes the low bit), accepted on the exact FP64 error_2.

`--coded` imposes the frontier's loader code: in batches 2-4, 6, 8-10, 12-14 the low bit of
every word satisfies lsb(word[a, c]) = lsb(word[a, c - 5]) ^ alpha_c[a >> 4] ^ beta_c[a & 15]
over all 1,219 addresses, with beta_c and alpha_c[0..4] fixed by the frontier's one-body words
and alpha_c[h >= 5] chosen per column (min weighted rounding cost). Without it the words are
plain nearest-grid 7-bit.

Reports exact error_2 after each phase and noise = e2^2 - e2_cont^2 (mHa^2).

    python chem_round.py --frontier refit.npz --start poly_9_127_40.npz [--coded] --out res.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from chem_subshape import Model, decode, encode, reference

CODED = {2, 3, 4, 6, 8, 9, 10, 12, 13, 14}


def decode_t(f: torch.Tensor, edges) -> torch.Tensor:
    th = math.pi * f
    co, si = torch.cos(th), torch.sin(th)
    n = f.shape[1] + 1
    cols = [torch.ones_like(f[:, 0])] + [torch.zeros_like(f[:, 0]) for _ in range(n - 1)]
    for t, (p, c) in enumerate(edges):
        a, b = cols[p], cols[c]
        cols[p] = co[:, t] * a - si[:, t] * b
        cols[c] = si[:, t] * a + co[:, t] * b
    return torch.stack(cols, 1)


def frontier_code(words: np.ndarray):
    """alpha (77,) and beta (16,) of every coded column, from the frontier table (exact)."""
    A = words.shape[0]
    a = np.arange(A)
    codes = {}
    for k in CODED:
        for j in range(5):
            c = 5 * k + j
            d = (words[:, c] ^ words[:, c - 5]) & 1
            beta = d[:16].copy()
            alpha = np.array([d[16 * h] ^ beta[0] for h in range((A + 15) // 16)])
            assert np.all(d == (alpha[a >> 4] ^ beta[a & 15])), f"column {c} is not coded"
            codes[c] = (alpha, beta)
    return codes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontier", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--coded", action="store_true")
    ap.add_argument("--polish", type=int, default=20000, help="continuous polish steps before rounding")
    ap.add_argument("--heal", type=int, default=1500)
    ap.add_argument("--ls-seconds", type=float, default=600)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    comp = Path(os.environ.get("VQCC_COMP", "/kaggle/input/google-verifiable-quantum-circuit-compilation"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    out = open(args.out, "a")

    def log(m):
        print(f"[{args.tag} {time.perf_counter() - t0:6.0f}s] {m}", flush=True)

    def emit(rec):
        rec = {"tag": args.tag, "coded": args.coded, **rec}
        out.write(json.dumps(rec) + "\n"); out.flush(); log("RESULT " + json.dumps(rec))

    n, Ts, tr, tc, sc = reference(comp)
    model = Model(Ts, sc, tr, tc, dev)
    del Ts
    fz = np.load(args.frontier)
    fwords, edges = fz["angle_words"], fz["tree_edges"]
    edges_l = [tuple(map(int, e)) for e in edges]
    codes = frontier_code(fwords) if args.coded else {}
    st = np.load(args.start)
    U, w = st["U"], st["w"]
    R, B, C = w.shape
    rows = R * B
    A = n + rows
    log(f"shape {(R, B, C)}, start e2 {model.e2(torch.tensor(U), torch.tensor(w)):.4f} mHa, coded={args.coded}")

    if args.polish:
        (e_c, U, w), _ = model.polish(U, w, args.polish, 2e-4, 1e-4, "polish", log)
    else:
        e_c = model.e2(torch.tensor(U), torch.tensor(w))
    emit({"phase": "continuous", "e2": e_c})

    f0 = encode(U.reshape(rows, n), edges)                      # theta/pi in [0, 2)
    f_free = torch.nn.Parameter(torch.tensor(f0, dtype=torch.float32, device=dev))
    w_p = torch.nn.Parameter(torch.tensor(w, dtype=torch.float32, device=dev))
    fixed = torch.zeros((rows, 75), dtype=torch.bool, device=dev)
    fval = torch.zeros((rows, 75), dtype=torch.float32, device=dev)
    words = np.zeros((rows, 75), np.int64)
    imp = np.einsum("rbc,rbc->rb", w, w).reshape(rows)            # diag(M_rho): rounding weight per row
    a_two = np.arange(n, A)

    def loss_fn(f, wt):
        u = decode_t(f, edges_l).reshape(R, B, n)
        X = model.X(u, wt, model.sc32)
        G = X @ X.T
        XV = X @ model.VK
        return torch.sum(G * G) - 2.0 * torch.sum(XV * XV)

    def cur_f():
        return torch.where(fixed, fval, f_free)

    def exact(words_np, w_np):
        u = decode(words_np, edges, 7)[:, :].reshape(R, B, n)
        return model.e2(torch.tensor(u), torch.tensor(w_np))

    for k in range(15):
        cs = list(range(5 * k, 5 * k + 5))
        y = (cur_f()[:, cs].detach().cpu().numpy() * 64.0) % 128.0   # target in word units
        for jj, c in enumerate(cs):
            yc = y[:, jj]
            if c in codes:
                alpha_f, beta = codes[c]
                full_prev = np.concatenate([fwords[:, c - 5][:n], words[:, c - 5]])
                prev_lsb = full_prev & 1
                alpha = alpha_f.copy()
                l = np.arange(A) & 15
                h = np.arange(A) >> 4
                best = {}
                for av in (0, 1):
                    par = (prev_lsb ^ av ^ beta[l])[n:]
                    v = 2 * np.round((yc - par) / 2.0) + par
                    d = (yc - v + 64) % 128 - 64
                    best[av] = (imp * d * d, v.astype(np.int64) % 128)
                hh = h[n:]
                for hv in range(5, int(h.max()) + 1):
                    m = hh == hv
                    if m.any():
                        alpha[hv] = 0 if best[0][0][m].sum() <= best[1][0][m].sum() else 1
                par = (prev_lsb ^ alpha[h] ^ beta[l])[n:]
                v = 2 * np.round((yc - par) / 2.0) + par
                words[:, c] = v.astype(np.int64) % 128
            else:
                words[:, c] = np.round(yc).astype(np.int64) % 128
        with torch.no_grad():
            fval[:, cs] = torch.tensor(words[:, cs] / 64.0, dtype=torch.float32, device=dev)
            fixed[:, cs] = True
        opt = torch.optim.Adam([{"params": [f_free], "lr": 2e-4}, {"params": [w_p], "lr": 1e-4}])
        steps = args.heal if k < 14 else 0
        for s in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(cur_f(), w_p)
            loss.backward()
            f_free.grad[fixed] = 0
            opt.step()
        if k % 3 == 2 or k == 14:
            uu = decode_t(cur_f().detach().double(), edges_l).reshape(R, B, n)
            log(f"batch {k} fixed: e2 (fixed + free) {model.e2(uu, w_p.detach()):.4f} mHa")

    w_np = w_p.detach().double().cpu().numpy()
    e_seq = exact(words, w_np)
    emit({"phase": "sequential", "e2": e_seq, "noise": e_seq ** 2 - e_c ** 2})
    u_q = decode(words, edges, 7).reshape(R, B, n)
    (e_w, _, w_np), _ = model.polish(u_q, w_np, 6000, 0.0, 1e-4, "w-polish", log, fix_u=True, eval_every=2000)
    emit({"phase": "w_polish", "e2": e_w, "noise": e_w ** 2 - e_c ** 2})

    # Local search on the words, exact FP64 acceptance.
    step = np.full(75, 2 if args.coded else 1)
    if args.coded:
        step[:5] = 1                                              # batch 0 feeds an uncoded batch
    step_t = torch.tensor(step / 64.0, dtype=torch.float32, device=dev)
    cur = e_w
    tls = time.perf_counter()
    rounds = acc = 0
    while time.perf_counter() - tls < args.ls_seconds:
        rounds += 1
        f = torch.tensor(words / 64.0, dtype=torch.float32, device=dev, requires_grad=True)
        wt = torch.tensor(w_np, dtype=torch.float32, device=dev)
        loss_fn(f, wt).backward()
        g = f.grad
        gain = (g.abs() * step_t[None, :])                        # first-order decrease of a move
        best_c = torch.argmax(gain, dim=1)                        # one move per row
        gbest = gain[torch.arange(rows, device=dev), best_c]
        order = torch.argsort(gbest, descending=True)[:512].cpu().numpy()
        bc = best_c.cpu().numpy()
        sign = -torch.sign(g[torch.arange(rows, device=dev), best_c]).cpu().numpy().astype(np.int64)
        improved = False
        for kk in (512, 128, 32, 8, 2, 1):
            sel = order[:kk]
            trial = words.copy()
            trial[sel, bc[sel]] = (trial[sel, bc[sel]] + sign[sel] * step[bc[sel]]) % 128
            e = exact(trial, w_np)
            if e < cur:
                words, cur, improved = trial, e, True
                acc += kk
                break
        if not improved or rounds % 25 == 0:
            u_q = decode(words, edges, 7).reshape(R, B, n)
            (e2w, _, w_np), _ = model.polish(u_q, w_np, 800, 0.0, 5e-5, "ls-w", lambda m: None,
                                             fix_u=True, eval_every=800)
            if e2w < cur:
                cur = e2w
            elif not improved:
                break
        if rounds % 20 == 0:
            log(f"local search round {rounds}: e2 {cur:.4f} mHa, {acc} moves accepted")
    emit({"phase": "local_search", "e2": cur, "noise": cur ** 2 - e_c ** 2, "rounds": rounds, "moves": acc})
    np.savez(Path(args.out).with_name(f"round_{args.tag}.npz"), words=words, w=w_np)
    log("done")


if __name__ == "__main__":
    main()
