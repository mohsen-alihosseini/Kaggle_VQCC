import glob
import hashlib
import json
import math
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

t0 = time.time()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'PyTorch {torch.__version__} | device={device}')
if device.type == 'cuda':
    print('  GPU:', torch.cuda.get_device_name(0))

# Locate competition root & dfthcsos verifier
comp_root = '/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation'
if not os.path.isdir(comp_root):
    comp_root = '/kaggle/input/google-verifiable-quantum-circuit-compilation'
dft_hits = glob.glob(os.path.join(comp_root, '**', 'dfthcsos', 'verify.py'), recursive=True)
assert dft_hits, 'Could not find dfthcsos/verify.py'
verifiers_dir = str(Path(dft_hits[0]).parent.parent)
sys.path.insert(0, verifiers_dir)

from dfthcsos.scoreinfra.reference import load_reference, load_fixed_shifts
from dfthcsos.scoreinfra.dfthc_math import symmetric_from_lower

# Load frontier submission.npz
zips = [
    p for p in sorted(glob.glob('/kaggle/input/**/submission.zip', recursive=True))
    if 'google-verifiable-quantum-circuit-compilation' not in p
]
assert zips, 'Attach mohsenavr/vqcc-sub032-build'
src_zip = zips[0]
work = '/tmp/qat_v6'
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work, exist_ok=True)
with zipfile.ZipFile(src_zip, 'r') as zf:
    zf.extract('dfthcsos/submission.npz', work)
npz_path = os.path.join(work, 'dfthcsos', 'submission.npz')
d = np.load(npz_path)
print(f'Loaded {npz_path} sha={hashlib.sha256(open(npz_path, "rb").read()).hexdigest()[:8]}')

AW_ALL = d['angle_words'].astype(np.int64)   # (1219, 75)
EDGES = d['tree_edges'].astype(np.int64)     # (75, 2)
U0 = d['U'].astype(np.float64)               # (9, 127, 76)
W0 = d['W'].astype(np.float64)               # (9, 127, 45)
H2_I0 = d['H2_I'].astype(np.float64)         # (9, 45)
R, B, C0 = W0.shape
N_ORB = U0.shape[2]
N_ROWS = R * B
N_EDGES = len(EDGES)
BROT = 7
SC = math.pi / (1 << (BROT - 1))  # pi / 64 (exact match to verify.py)
AW_H1 = AW_ALL[:N_ORB].copy()
AW_U0 = AW_ALL[N_ORB:].copy()
assert AW_U0.shape == (N_ROWS, N_EDGES)
EDGES_L = [(int(p), int(q)) for p, q in EDGES]

# Exact shifted two-body target Ts (2926 x 2926)
fcidump_path = Path(dft_hits[0]).parent / 'FeMoCo76o113e.fcidump'
ref = load_reference(fcidump_path)
sh = load_fixed_shifts()
n = int(ref['orbitals'])
assert n == N_ORB
S = np.asarray(symmetric_from_lower(sh['Hsym_lower'], n), dtype=np.float64)
T = np.asarray(ref['tei'], dtype=np.float64).copy()
diag = np.arange(n)
T[:, :, diag, diag] += 0.5 * S[:, :, None]
T[diag, diag, :, :] += 0.5 * S[None, :, :]
tr, tc = np.tril_indices(n)
sc_np = np.where(tr == tc, 1.0, math.sqrt(2.0))
Ts = T[tr, tc][:, tr, tc] * (sc_np[:, None] * sc_np[None, :])
Ts = 0.5 * (Ts + Ts.T)
N_SYM = Ts.shape[0]

ev, U_eig = np.linalg.eigh(Ts)
order = np.argsort(ev)[::-1]
ev, U_eig = ev[order], U_eig[:, order]
K_TRUNC = 800
NORM_SQ = float(np.sum(ev ** 2))
T64 = torch.tensor(Ts, dtype=torch.float64, device=device)
VK = torch.tensor(
    U_eig[:, :K_TRUNC] * np.sqrt(np.clip(ev[:K_TRUNC], 0.0, None))[None, :],
    dtype=torch.float32,
    device=device,
)
tr_t = torch.tensor(tr, device=device)
tc_t = torch.tensor(tc, device=device)
sc32_t = torch.tensor(sc_np, dtype=torch.float32, device=device)
sc64_t = torch.tensor(sc_np, dtype=torch.float64, device=device)

# Precompute cos/sin lookup table for all 128 integer words (exact FP64 & FP32)
WORD_THETA = np.arange(128, dtype=np.float64) * SC
COS64 = torch.tensor(np.cos(WORD_THETA), dtype=torch.float64, device=device)
SIN64 = torch.tensor(np.sin(WORD_THETA), dtype=torch.float64, device=device)

def decode_batch_t64(aw_t):
    """aw_t: (M, 75) int64 tensor -> (M, 76) FP64 unit vectors."""
    M = aw_t.shape[0]
    v = torch.zeros((M, N_ORB), dtype=torch.float64, device=device)
    v[:, 0] = 1.0
    cs = COS64[aw_t]
    sn = SIN64[aw_t]
    for e_i, (p, q) in enumerate(EDGES_L):
        co = cs[:, e_i]
        si = sn[:, e_i]
        vp = v[:, p].clone()
        vq = v[:, q].clone()
        v[:, p] = co * vp - si * vq
        v[:, q] = si * vp + co * vq
    return v

def build_uu_t64(u_t):
    """u_t: (..., N_ORB) FP64 -> (..., N_SYM) FP64 scaled symmetric outer product."""
    return (u_t[..., tr_t] * u_t[..., tc_t]) * sc64_t

def build_X_t64(U_t, W_t):
    """U_t: (R, B, N_ORB), W_t: (R, B, C) -> (R, C, N_SYM)."""
    uu = build_uu_t64(U_t)
    return torch.bmm(W_t.transpose(1, 2), uu)

@torch.no_grad()
def exact_e2_from_E(E64):
    return 1e3 * math.sqrt(max(float(torch.sum(E64 * E64).item()), 0.0))

@torch.no_grad()
def exact_e2_from_aw(aw_t, W_t):
    U = decode_batch_t64(aw_t.view(-1)).view(R, B, N_ORB) if aw_t.dim() == 1 else decode_batch_t64(aw_t).view(R, B, N_ORB)
    X = build_X_t64(U, W_t).reshape(-1, N_SYM)
    E = X.T @ X - T64
    return exact_e2_from_E(E)

def trim_C(W_np, C_tgt):
    M = np.einsum('rbc,rdc->rbd', W_np, W_np)
    ww = np.zeros((R, B, C_tgt), dtype=np.float64)
    for r in range(R):
        lam, V = np.linalg.eigh(M[r])
        lam, V = lam[::-1][:C_tgt], V[:, ::-1][:, :C_tgt]
        ww[r, :, :len(lam)] = V * np.sqrt(np.clip(lam, 0.0, None))[None, :]
    return ww

# Sanity checks: exact Givens + exact rank-1 delta formula!
AW0_t = torch.tensor(AW_U0, dtype=torch.int64, device=device)
W0_t = torch.tensor(W0, dtype=torch.float64, device=device)
U0_chk = decode_batch_t64(AW0_t).view(R, B, N_ORB)
u_err = float(torch.max(torch.abs(U0_chk.cpu() - torch.tensor(U0))).item())
print(f'Target Ts loaded ({Ts.shape}) | max|U_chk - U0| = {u_err:.3e}')
assert u_err < 1e-12, f'Givens decode mismatch: {u_err}'
e2_base = exact_e2_from_aw(AW0_t, W0_t)
print(f'EXACT baseline error_2(AW_U0, W0) = {e2_base:.6f} mHa (gate = 20.000 mHa)')
assert abs(e2_base - 20.0) < 0.01, f'Baseline e2 mismatch: {e2_base}'

# Verify exact rank-1 delta formula against full recompute!
with torch.no_grad():
    Xr0 = build_X_t64(U0_chk, W0_t)
    X0f = Xr0.reshape(-1, N_SYM)
    E0 = X0f.T @ X0f - T64
    f0 = float(torch.sum(E0 * E0).item())
    aw_test = AW0_t.clone()
    rb_test, e_test = 17, 23
    r_t, b_t = divmod(rb_test, B)
    uu_old = build_uu_t64(U0_chk[r_t, b_t])
    aw_test[rb_test, e_test] = (aw_test[rb_test, e_test] + 1) % 128
    u_new = decode_batch_t64(aw_test[rb_test:rb_test + 1])[0]
    uu_new = build_uu_t64(u_new)
    d_vec = uu_new - uu_old
    w_vec = W0_t[r_t, b_t]
    s_val = float(torch.dot(w_vec, w_vec).item())
    a_vec = Xr0[r_t].T @ w_vec
    Ea = E0 @ a_vec
    Ed = E0 @ d_vec
    dE = (
        4.0 * torch.dot(d_vec, Ea)
        + 2.0 * s_val * torch.dot(d_vec, Ed)
        + 2.0 * torch.dot(a_vec, a_vec) * torch.dot(d_vec, d_vec)
        + 2.0 * (torch.dot(a_vec, d_vec) ** 2)
        + 4.0 * s_val * torch.dot(a_vec, d_vec) * torch.dot(d_vec, d_vec)
        + (s_val ** 2) * (torch.dot(d_vec, d_vec) ** 2)
    ).item()
    e2_pred = 1e3 * math.sqrt(max(0.0, f0 + dE))
    e2_true = exact_e2_from_aw(aw_test, W0_t)
    print(f'Rank-1 delta self-check: pred={e2_pred:.8f}  true={e2_true:.8f}  diff={abs(e2_pred - e2_true):.2e} mHa')
    assert abs(e2_pred - e2_true) < 1e-4, 'Rank-1 formula mismatch!'

@torch.no_grad()
def refit_W_best(aw_t, W_init_t, steps=2000, lr_hi=0.004, lr_lo=0.0001):
    """Best-checkpointed Adam refit of W (in FP32, scored in exact FP64) at fixed integer angles."""
    U_fix = decode_batch_t64(aw_t).view(R, B, N_ORB)
    uu64 = build_uu_t64(U_fix)
    uu32 = uu64.float()
    W_p = W_init_t.detach().float().clone().requires_grad_(True)
    opt = torch.optim.Adam([W_p], lr=lr_hi)

    def eval_fp64(w32):
        X = torch.bmm(w32.double().transpose(1, 2), uu64).reshape(-1, N_SYM)
        G = X @ X.T
        val = torch.sum(G * G) - 2.0 * torch.sum((X @ T64) * X) + NORM_SQ
        return 1e3 * math.sqrt(max(float(val.item()), 0.0))

    best_e = eval_fp64(W_p.detach())
    best_W = W_p.detach().double().clone()
    with torch.enable_grad():
        for s in range(1, steps + 1):
            prog = 0.5 * (1.0 + math.cos(math.pi * s / steps))
            opt.param_groups[0]['lr'] = lr_lo + (lr_hi - lr_lo) * prog
            opt.zero_grad(set_to_none=True)
            X = torch.bmm(W_p.transpose(1, 2), uu32).reshape(-1, N_SYM)
            G = X @ X.T
            XV = X @ VK
            loss = torch.sum(G * G) - 2.0 * torch.sum(XV * XV)
            loss.backward()
            opt.step()
            if s % 250 == 0 or s == steps:
                e = eval_fp64(W_p.detach())
                if e < best_e:
                    best_e = e
                    best_W = W_p.detach().double().clone()
    return best_e, best_W

@torch.no_grad()
def refit_W_lbfgs_or_cg(aw_t, W_init_t, steps=4000):
    """Deeper W-refit using cosine Adam + fine polish."""
    e1, W1 = refit_W_best(aw_t, W_init_t, steps=steps, lr_hi=0.005, lr_lo=0.0002)
    e2, W2 = refit_W_best(aw_t, W1, steps=2000, lr_hi=0.0008, lr_lo=0.00002)
    return (e2, W2) if e2 < e1 else (e1, W1)

@torch.no_grad()
def exact_coord_sweep_gpu(aw_t, W_t, deltas=(-1, 1), shuffle_seed=0, max_rows=None):
    """EXACT full-tensor discrete coordinate descent across ALL 1,143 x 75 angle words using exact rank-1 E update on GPU!"""
    ts = time.time()
    aw_cur = aw_t.clone()
    U_cur = decode_batch_t64(aw_cur).view(R, B, N_ORB)
    uu_cur = build_uu_t64(U_cur)                    # (R, B, N_SYM)
    X_cur = torch.bmm(W_t.transpose(1, 2), uu_cur)  # (R, C, N_SYM)
    Xf = X_cur.reshape(-1, N_SYM)
    E = Xf.T @ Xf - T64                             # (N_SYM, N_SYM) FP64
    f_cur = float(torch.sum(E * E).item())
    e_start = 1e3 * math.sqrt(max(0.0, f_cur))

    n_d = len(deltas)
    n_cand = N_EDGES * n_d
    # Prebuild edge/delta index tensors
    e_idx = torch.arange(N_EDGES, device=device).repeat_interleave(n_d)
    d_vals = torch.tensor(deltas, dtype=torch.int64, device=device).repeat(N_EDGES)

    rng = np.random.default_rng(shuffle_seed)
    row_order = rng.permutation(N_ROWS)
    if max_rows is not None:
        row_order = row_order[:max_rows]

    accepted = 0
    for rb in row_order:
        rb = int(rb)
        r_i, b_i = divmod(rb, B)
        w_vec = W_t[r_i, b_i]                           # (C,)
        s_val = float(torch.dot(w_vec, w_vec).item())
        if s_val < 1e-18:
            continue
        a_vec = X_cur[r_i].T @ w_vec                    # (N_SYM,)
        aa = float(torch.dot(a_vec, a_vec).item())
        uu_old = uu_cur[r_i, b_i]                       # (N_SYM,)

        # Build all n_cand candidate word rows for this (r, b)
        base_row = aw_cur[rb].unsqueeze(0).expand(n_cand, N_EDGES).clone()
        base_row[torch.arange(n_cand, device=device), e_idx] = (
            base_row[torch.arange(n_cand, device=device), e_idx] + d_vals
        ) % 128

        # Batched Givens decode in FP64 -> (n_cand, N_SYM)
        u_c = decode_batch_t64(base_row)
        d_mat = build_uu_t64(u_c) - uu_old.unsqueeze(0)  # (n_cand, N_SYM)

        # Exact rank-1 Δ||E||_F^2 for ALL n_cand candidates simultaneously!
        # Use FP32 matmul? No, keep FP64 for exactness (150 x 2926 x 2926 is fast on T4!)
        Ea = E @ a_vec                                   # (N_SYM,)
        d_Ea = d_mat @ Ea                                # (n_cand,)
        Ed = d_mat @ E                                   # (n_cand, N_SYM)
        d_Ed = torch.sum(Ed * d_mat, dim=1)              # (n_cand,)
        dd = torch.sum(d_mat * d_mat, dim=1)             # (n_cand,)
        ad = d_mat @ a_vec                               # (n_cand,)

        dF = (
            4.0 * d_Ea
            + 2.0 * s_val * d_Ed
            + 2.0 * aa * dd
            + 2.0 * (ad * ad)
            + 4.0 * s_val * ad * dd
            + (s_val * s_val) * (dd * dd)
        )
        best_val, best_k = torch.min(dF, dim=0)
        best_val_f = float(best_val.item())
        if best_val_f < -1e-9:
            k = int(best_k.item())
            d_best = d_mat[k]
            aw_cur[rb] = base_row[k]
            uu_cur[r_i, b_i] = uu_old + d_best
            X_cur[r_i] = X_cur[r_i] + torch.outer(w_vec, d_best)
            # Exact rank-1 symmetric update to E
            E = E + torch.outer(a_vec, d_best) + torch.outer(d_best, a_vec) + s_val * torch.outer(d_best, d_best)
            f_cur = max(0.0, f_cur + best_val_f)
            accepted += 1

    # Recompute exact E from scratch at end of sweep to eliminate floating drift
    X_chk = torch.bmm(W_t.transpose(1, 2), uu_cur).reshape(-1, N_SYM)
    E_chk = X_chk.T @ X_chk - T64
    e_end = exact_e2_from_E(E_chk)
    print(f'      sweep(d={deltas}): {e_start:8.4f} -> {e_end:8.4f} mHa  acc={accepted:4d}/{len(row_order)}  ({time.time()-ts:.1f}s)')
    return e_end, aw_cur, accepted

def run_discrete_alt_opt(tag, C_tgt, n_outer=6, w_steps=3000):
    print(f'\n================ {tag} (C={C_tgt}, outer={n_outer}) ================')
    ts = time.time()
    W_init = torch.tensor(trim_C(W0, C_tgt), dtype=torch.float64, device=device)
    aw_cur = AW0_t.clone()
    e0 = exact_e2_from_aw(aw_cur, W_init)
    print(f'  [0] Eigen-trim start (shipped words):   {e0:9.5f} mHa')

    # Step 1: Deep W-refit FIRST on exact shipped 7-bit words!
    e_w0, W_cur = refit_W_lbfgs_or_cg(aw_cur, W_init, steps=w_steps)
    print(f'  [1] W-refit FIRST (0 word flips):       {e_w0:9.5f} mHa  ({time.time()-ts:.1f}s)')

    history = [{'round': 0, 'e2_mha': round(e_w0, 6), 'acc': 0}]
    best_e = e_w0
    best_aw = aw_cur.clone()
    best_W = W_cur.clone()

    for rnd in range(1, n_outer + 1):
        # Exact full-tensor ±1 sweep (171,450 candidates!)
        e_sw, aw_cur, acc = exact_coord_sweep_gpu(aw_cur, W_cur, deltas=(-1, 1), shuffle_seed=100 + rnd)
        # Try ±2 sweep once ±1 slows down!
        acc2 = 0
        if acc < 120:
            e_sw2, aw_cur, acc2 = exact_coord_sweep_gpu(aw_cur, W_cur, deltas=(-2, 2), shuffle_seed=200 + rnd)
            e_sw = e_sw2
        # Best-ckpt W-refit after discrete word moves
        e_wr, W_new = refit_W_best(aw_cur, W_cur, steps=2000, lr_hi=0.002, lr_lo=0.00005)
        if e_wr < e_sw:
            W_cur = W_new
            e_cur = e_wr
        else:
            e_cur = e_sw
        if e_cur < best_e:
            best_e = e_cur
            best_aw = aw_cur.clone()
            best_W = W_cur.clone()
        n_changed = int((best_aw != AW0_t).sum().item())
        print(f'  [R{rnd}] e2={e_cur:9.5f} mHa  best={best_e:9.5f}  changed_words={n_changed}  (acc={acc}+{acc2}, {time.time()-ts:.1f}s)')
        history.append({'round': rnd, 'e2_mha': round(best_e, 6), 'acc': acc + acc2, 'changed': n_changed})
        if acc + acc2 == 0:
            print('      Converged (0 improving +-1/+-2 flips).')
            break

    # Final deep W polish on best integer words
    e_fin, W_fin = refit_W_lbfgs_or_cg(best_aw, best_W, steps=4000)
    if e_fin < best_e:
        best_e, best_W = e_fin, W_fin
    n_changed = int((best_aw != AW0_t).sum().item())
    print(f'  [FINAL] C={C_tgt}: {best_e:9.5f} mHa  (changed={n_changed}/{N_ROWS*N_EDGES}, total {time.time()-ts:.1f}s)')
    return {
        'tag': tag,
        'C': C_tgt,
        'e_start': round(e0, 6),
        'e_wrefit0': round(e_w0, 6),
        'e_final': round(best_e, 6),
        'changed_words': n_changed,
        'elapsed_s': round(time.time() - ts, 1),
        'history': history,
    }, best_aw.cpu().numpy(), best_W.cpu().numpy()

results = []
saved = {}

# Experiment 1: C=44 (-1 col) — starting from ~20.55 mHa -> TARGET < 20.000 mHa!!
res44, aw44, W44 = run_discrete_alt_opt('C=44 Exact Rank-1 +-1/+-2 + W-refit', C_tgt=44, n_outer=12, w_steps=4000)
results.append(res44)
saved['C44'] = (res44['e_final'], aw44, W44)

# Experiment 2: C=40 (-5 cols) — stretch test!
res40, aw40, W40 = run_discrete_alt_opt('C=40 Exact Rank-1 +-1/+-2 + W-refit', C_tgt=40, n_outer=10, w_steps=4000)
results.append(res40)
saved['C40'] = (res40['e_final'], aw40, W40)

# Save C=44 best (and C=40 best) to /kaggle/working/
for name, (ef, aw_np, W_np) in saved.items():
    out_npz = f'/kaggle/working/qat_v6_{name}.npz'
    np.savez_compressed(
        out_npz,
        angle_words_u=aw_np,
        angle_words_h1=AW_H1,
        angle_words=np.vstack([AW_H1, aw_np]),
        tree_edges=EDGES,
        W=W_np,
        C=np.array([W_np.shape[2]], dtype=np.int64),
        e2_mha=np.array([ef], dtype=np.float64),
    )
    print(f'Saved {out_npz} (e2={ef:.6f} mHa)')

with open('/kaggle/working/qat_v6_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print('\n=== V6 SUMMARY ===')
print(json.dumps(results, indent=2))
print(f'Total elapsed: {time.time()-t0:.1f}s')
