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
comp_path = Path(comp_root)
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
assert zips, 'Attach mohsenavr/vqcc-sub032-build (or manwithacat)'
src_zip = zips[0]
work = '/tmp/qat_v5'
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
BROT = 7
SC = math.pi / (1 << (BROT - 1))  # pi / 64 (exact match to verify.py)
AW_H1 = AW_ALL[:N_ORB].copy()
AW_U0 = AW_ALL[N_ORB:].copy()     # (1143, 75)
assert AW_U0.shape == (N_ROWS, len(EDGES)), f'Unexpected AW_U0 shape {AW_U0.shape}'
print(f'Shapes: AW_ALL={AW_ALL.shape} AW_U0={AW_U0.shape} U0={U0.shape} W0={W0.shape}')

# Exact shifted two-body target Ts (2926 x 2926) from official reference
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
tail_mha = 1e3 * math.sqrt(float(np.sum(ev[K_TRUNC:] ** 2)))
tr_t = torch.tensor(tr, device=device)
tc_t = torch.tensor(tc, device=device)
sc32_t = torch.tensor(sc_np, dtype=torch.float32, device=device)
sc64_t = torch.tensor(sc_np, dtype=torch.float64, device=device)
EDGES_L = [(int(p), int(q)) for p, q in EDGES]
print(f'Target Ts loaded: {Ts.shape}, K_TRUNC={K_TRUNC}, tail={tail_mha:.3f} mHa ({time.time()-t0:.1f}s)')

# Exact Givens decoders (NP FP64 & Torch GPU)
def decode_np(aw_words):
    theta = (aw_words.astype(np.float64)) * SC
    v = np.zeros((aw_words.shape[0], N_ORB), dtype=np.float64)
    v[:, 0] = 1.0
    for t, (p, c) in enumerate(EDGES_L):
        a, b = v[:, p].copy(), v[:, c].copy()
        co, si = np.cos(theta[:, t]), np.sin(theta[:, t])
        v[:, p] = co * a - si * b
        v[:, c] = si * a + co * b
    return v.reshape(R, B, N_ORB)

def givens_torch(aw_f):
    theta = aw_f * SC
    cs = torch.cos(theta)
    sn = torch.sin(theta)
    v = torch.zeros((N_ROWS, N_ORB), dtype=aw_f.dtype, device=aw_f.device)
    v[:, 0] = 1.0
    for t, (p, c) in enumerate(EDGES_L):
        co, si = cs[:, t], sn[:, t]
        a, b = v[:, p], v[:, c]
        new_p = co * a - si * b
        new_c = si * a + co * b
        v = v.clone()
        v[:, p] = new_p
        v[:, c] = new_c
    return v.view(R, B, N_ORB)

def build_X_t(U_t, W_t, sc_t):
    uu = (U_t[:, :, tr_t] * U_t[:, :, tc_t]) * sc_t[None, None, :]
    return torch.bmm(W_t.transpose(1, 2), uu).reshape(-1, uu.shape[-1])

@torch.no_grad()
def exact_e2_mha(U_t, W_t):
    X = build_X_t(U_t.double(), W_t.double(), sc64_t)
    G = X @ X.T
    val = torch.sum(G * G) - 2.0 * torch.sum((X @ T64) * X) + NORM_SQ
    return 1e3 * math.sqrt(max(float(val.item()), 0.0))

@torch.no_grad()
def exact_e2_from_aw(aw_int, W_np):
    U_np = decode_np(aw_int)
    U_t = torch.tensor(U_np, dtype=torch.float64, device=device)
    W_t = torch.tensor(W_np, dtype=torch.float64, device=device)
    return exact_e2_mha(U_t, W_t)

def fast_loss_t(aw_f, W_t):
    U_t = givens_torch(aw_f)
    X = build_X_t(U_t, W_t, sc32_t)
    G = X @ X.T
    XV = X @ VK
    return torch.sum(G * G) - 2.0 * torch.sum(XV * XV)

def trim_C(W_np, C_tgt):
    M = np.einsum('rbc,rdc->rbd', W_np, W_np)
    ww = np.zeros((R, B, C_tgt), dtype=np.float64)
    for r in range(R):
        lam, V = np.linalg.eigh(M[r])
        lam, V = lam[::-1][:C_tgt], V[:, ::-1][:, :C_tgt]
        ww[r, :, :len(lam)] = V * np.sqrt(np.clip(lam, 0.0, None))[None, :]
    return ww

# Sanity check exact baseline
U_chk = decode_np(AW_U0)
print(f'Exact Givens max|U_chk - U0| = {np.max(np.abs(U_chk - U0)):.3e}')
e2_base = exact_e2_from_aw(AW_U0, W0)
print(f'EXACT baseline error_2(AW_U0, W0) = {e2_base:.6f} mHa (gate = 20.000 mHa)')

def refit_W_best(aw_fixed_t, W_init_np, steps=1500, lr_hi=0.004, lr_lo=0.0002):
    """Best-checkpointed Adam refit of W at fixed integer angles."""
    with torch.no_grad():
        U_fix = givens_torch(aw_fixed_t).detach()
        uu32 = (U_fix[:, :, tr_t] * U_fix[:, :, tc_t]) * sc32_t[None, None, :]
        U_fix64 = U_fix.double()
    W_p = torch.tensor(W_init_np, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([W_p], lr=lr_hi)
    best_e = exact_e2_mha(U_fix64, W_p.detach())
    best_W = W_p.detach().double().cpu().numpy().copy()
    for s in range(1, steps + 1):
        prog = 0.5 * (1.0 + math.cos(math.pi * s / steps))
        opt.param_groups[0]['lr'] = lr_lo + (lr_hi - lr_lo) * prog
        opt.zero_grad(set_to_none=True)
        X = torch.bmm(W_p.transpose(1, 2), uu32).reshape(-1, uu32.shape[-1])
        G = X @ X.T
        XV = X @ VK
        loss = torch.sum(G * G) - 2.0 * torch.sum(XV * XV)
        loss.backward()
        opt.step()
        if s % 250 == 0 or s == steps:
            e = exact_e2_mha(U_fix64, W_p.detach())
            if e < best_e:
                best_e = e
                best_W = W_p.detach().double().cpu().numpy().copy()
    return best_e, best_W

def polish_pm1_gpu(aw_int, W_np, n_passes=2, top_k=4500):
    """2-pass sensitivity-ordered +-1 integer polish using exact FP64 check."""
    aw_cur = (aw_int % 128).copy()
    W_t64 = torch.tensor(W_np, dtype=torch.float64, device=device)
    cur_e = exact_e2_from_aw(aw_cur, W_np)
    total_acc = 0
    for p in range(n_passes):
        # Compute gradient sensitivities at current integer point
        aw_s = torch.tensor(aw_cur, dtype=torch.float32, device=device, requires_grad=True)
        W_s = torch.tensor(W_np, dtype=torch.float32, device=device)
        loss = fast_loss_t(aw_s, W_s)
        loss.backward()
        g = aw_s.grad.detach().cpu().numpy()
        sens = np.abs(g).ravel()
        idxs = np.argsort(sens)[::-1][:top_k]
        acc = 0
        for fi in idxs:
            r_i, c_i = divmod(int(fi), len(EDGES_L))
            orig = int(aw_cur[r_i, c_i])
            # Try gradient-descent direction first
            d_order = (-1, 1) if g[r_i, c_i] > 0 else (1, -1)
            for dlt in d_order:
                nv = (orig + dlt) % 128
                aw_cur[r_i, c_i] = nv
                ev = exact_e2_from_aw(aw_cur, W_np)
                if ev < cur_e - 1e-6:
                    cur_e = ev
                    orig = nv
                    acc += 1
                    break
                else:
                    aw_cur[r_i, c_i] = orig
        total_acc += acc
        print(f'      pm1 pass {p+1}/{n_passes}: e2={cur_e:.4f} mHa  acc={acc}')
        if acc == 0:
            break
    return cur_e, aw_cur, total_acc

def run_qat_v5(tag, C_tgt, warmup_steps=8000, n_rounds=12, heal_steps=300,
               lr_aw_warm=0.04, lr_w_warm=0.01, lr_aw_heal=0.015, lr_w_heal=0.004,
               reg_q=0.0, use_grad_round=True):
    print(f'\n================ {tag} (C={C_tgt}, warm={warmup_steps}, rounds={n_rounds}, heal={heal_steps}) ================')
    ts = time.time()
    W_init = trim_C(W0, C_tgt)
    e_start = exact_e2_from_aw(AW_U0, W_init)
    print(f'  [0] Eigen-trim start (shipped words):   {e_start:9.4f} mHa')

    aw_p = torch.tensor(AW_U0.astype(np.float32), dtype=torch.float32, device=device, requires_grad=True)
    W_p = torch.tensor(W_init.astype(np.float32), dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([
        {'params': [aw_p], 'lr': lr_aw_warm},
        {'params': [W_p], 'lr': lr_w_warm},
    ])

    # Stage 1: Long cosine continuous warm-up
    best_cont = e_start
    best_cont_aw = AW_U0.astype(np.float32).copy()
    best_cont_W = W_init.copy()
    for s in range(1, warmup_steps + 1):
        prog = 0.5 * (1.0 + math.cos(math.pi * s / warmup_steps))
        opt.param_groups[0]['lr'] = 0.001 + (lr_aw_warm - 0.001) * prog
        opt.param_groups[1]['lr'] = 0.0003 + (lr_w_warm - 0.0003) * prog
        opt.zero_grad(set_to_none=True)
        loss = fast_loss_t(aw_p, W_p)
        if reg_q > 0.0:
            frac = s / warmup_steps
            loss = loss + (reg_q * frac) * torch.mean((aw_p - torch.round(aw_p)) ** 2)
        loss.backward()
        opt.step()
        if s in (1, 1000, 2500, 5000, warmup_steps):
            with torch.no_grad():
                ec = exact_e2_mha(givens_torch(aw_p), W_p)
            if ec < best_cont:
                best_cont = ec
                best_cont_aw = aw_p.detach().cpu().numpy().copy()
                best_cont_W = W_p.detach().double().cpu().numpy().copy()
            print(f'      warm {s:5d}/{warmup_steps}: e2_cont={ec:8.4f} mHa  best={best_cont:8.4f}  ({time.time()-ts:.1f}s)')

    # Start locking from best continuous checkpoint
    with torch.no_grad():
        aw_p.copy_(torch.tensor(best_cont_aw, dtype=torch.float32, device=device))
        W_p.copy_(torch.tensor(best_cont_W, dtype=torch.float32, device=device))
    e_naive_round = exact_e2_from_aw(np.rint(best_cont_aw).astype(np.int64) % 128, best_cont_W)
    print(f'  [1] Continuous best:                    {best_cont:9.4f} mHa  (naive round={e_naive_round:.3f} mHa)')

    # Stage 2: 12-round progressive gradient-guided sensitivity-ordered locking
    n_total = N_ROWS * len(EDGES_L)
    locked = torch.zeros((N_ROWS, len(EDGES_L)), dtype=torch.bool, device=device)
    locked_vals = torch.zeros((N_ROWS, len(EDGES_L)), dtype=torch.float32, device=device)

    for rnd in range(1, n_rounds + 1):
        # Compute gradient sensitivities on remaining unlocked coords
        opt.zero_grad(set_to_none=True)
        loss = fast_loss_t(aw_p, W_p)
        loss.backward()
        with torch.no_grad():
            g = aw_p.grad.detach()
            sens = g.abs()
            sens_masked = torch.where(locked, torch.tensor(-1.0, device=device), sens)
            flat_free = (~locked).sum().item()
            if rnd == n_rounds:
                k_lock = int(flat_free)
            else:
                # Lock 1/remaining_rounds of free coords (most sensitive first!)
                rem_rounds = n_rounds - rnd + 1
                k_lock = max(1, int(math.ceil(flat_free / rem_rounds)))
            _, top_idx = torch.topk(sens_masked.view(-1), k=k_lock)
            aw_flat = aw_p.view(-1)
            g_flat = g.view(-1)
            lv_flat = locked_vals.view(-1)
            lk_flat = locked.view(-1)

            if use_grad_round:
                # Gradient-guided floor vs ceil within fractional interval
                x = aw_flat[top_idx]
                gv = g_flat[top_idx]
                near = torch.round(x)
                fl = torch.floor(x)
                ce = torch.ceil(x)
                # Prefer descent direction if coord is meaningfully fractional (> 0.15 from int)
                dist = (x - near).abs()
                choose_grad = torch.where(gv > 0, fl, ce)
                snapped = torch.where(dist > 0.15, choose_grad, near)
            else:
                snapped = torch.round(aw_flat[top_idx])

            lv_flat[top_idx] = snapped
            lk_flat[top_idx] = True
            aw_flat[top_idx] = snapped

        # Heal unlocked coordinates + W with cosine decay
        if rnd < n_rounds and heal_steps > 0:
            h_opt = torch.optim.Adam([
                {'params': [aw_p], 'lr': lr_aw_heal},
                {'params': [W_p], 'lr': lr_w_heal},
            ])
            for hs in range(1, heal_steps + 1):
                prog = 0.5 * (1.0 + math.cos(math.pi * hs / heal_steps))
                h_opt.param_groups[0]['lr'] = 0.001 + (lr_aw_heal - 0.001) * prog
                h_opt.param_groups[1]['lr'] = 0.0003 + (lr_w_heal - 0.0003) * prog
                h_opt.zero_grad(set_to_none=True)
                loss = fast_loss_t(aw_p, W_p)
                loss.backward()
                # Zero grads on locked coordinates
                aw_p.grad.masked_fill_(locked, 0.0)
                h_opt.step()
                with torch.no_grad():
                    aw_p.copy_(torch.where(locked, locked_vals, aw_p))

        with torch.no_grad():
            e_r = exact_e2_mha(givens_torch(aw_p), W_p)
        n_lk = int(locked.sum().item())
        print(f'      lock {rnd:2d}/{n_rounds} ({n_lk:5d}/{n_total}): e2={e_r:8.4f} mHa  ({time.time()-ts:.1f}s)')

    aw_int = (torch.round(locked_vals).long().cpu().numpy() % 128).astype(np.int64)
    W_cur = W_p.detach().double().cpu().numpy().copy()
    e_locked = exact_e2_from_aw(aw_int, W_cur)
    print(f'  [2] All locked (overhead {e_locked-best_cont:+.3f}):     {e_locked:9.4f} mHa')

    # Stage 3: Best-checkpointed W refit (fixes v4 C=40 overshoot!)
    aw_fix_t = torch.tensor(aw_int, dtype=torch.float32, device=device)
    e_w1, W_w1 = refit_W_best(aw_fix_t, W_cur, steps=1500, lr_hi=0.003, lr_lo=0.0002)
    print(f'  [3] Best-ckpt W-refit 1:                {e_w1:9.4f} mHa')

    # Stage 4: 2-pass gradient-guided +-1 polish + final best-ckpt W refit
    e_p1, aw_p1, acc1 = polish_pm1_gpu(aw_int, W_w1, n_passes=2, top_k=4500)
    aw_fix_t2 = torch.tensor(aw_p1, dtype=torch.float32, device=device)
    e_final, W_final = refit_W_best(aw_fix_t2, W_w1, steps=1500, lr_hi=0.002, lr_lo=0.0001)
    if e_p1 < e_final:
        e_final, W_final = e_p1, W_w1
    print(f'  [4] Final (pm1 + W-refit 2):            {e_final:9.4f} mHa  (acc={acc1}, total {time.time()-ts:.1f}s)')

    return {
        'tag': tag,
        'C': C_tgt,
        'e_start': round(e_start, 4),
        'e_cont': round(best_cont, 4),
        'e_naive_round': round(e_naive_round, 4),
        'e_locked': round(e_locked, 4),
        'lock_overhead': round(e_locked - best_cont, 4),
        'e_wrefit1': round(e_w1, 4),
        'e_pm1': round(e_p1, 4),
        'e_final': round(e_final, 4),
        'acc_pm1': acc1,
        'elapsed_s': round(time.time() - ts, 1),
    }, aw_p1, W_final

results = []
best_all = None

# Experiment 1: C=44 (-1 col)
res44, aw44, W44 = run_qat_v5('C=44 grad-lock 12r', C_tgt=44, warmup_steps=8000, n_rounds=12, heal_steps=300)
results.append(res44)
best_all = (res44['e_final'], 44, aw44, W44)

# Experiment 2: C=40 (-5 cols)
res40, aw40, W40 = run_qat_v5('C=40 grad-lock 12r', C_tgt=40, warmup_steps=8000, n_rounds=12, heal_steps=300)
results.append(res40)
if res40['e_final'] < best_all[0]:
    best_all = (res40['e_final'], 40, aw40, W40)

# Save best candidate + JSON summary
np.savez_compressed(
    '/kaggle/working/qat_v5_best.npz',
    angle_words_u=best_all[2],
    angle_words_h1=AW_H1,
    angle_words=np.vstack([AW_H1, best_all[2]]),
    tree_edges=EDGES,
    W=best_all[3],
    C=np.array([best_all[1]], dtype=np.int64),
    e2_mha=np.array([best_all[0]], dtype=np.float64),
)
with open('/kaggle/working/qat_v5_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print('\n=== V5 SUMMARY ===')
print(json.dumps(results, indent=2))
print(f'Saved /kaggle/working/qat_v5_best.npz (best C={best_all[1]}, e2={best_all[0]:.4f} mHa)')
print(f'Total elapsed: {time.time()-t0:.1f}s')
