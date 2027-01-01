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
work = '/tmp/qat_v10'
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
R, B, C0 = W0.shape
N_ORB = U0.shape[2]
N_ROWS = R * B
N_EDGES = len(EDGES)
BROT = 7
SC = math.pi / (1 << (BROT - 1))  # pi / 64 (exact match to verify.py)
AW_H1 = AW_ALL[:N_ORB].copy()
AW_U0 = AW_ALL[N_ORB:].copy()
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

WORD_THETA = np.arange(128, dtype=np.float64) * SC
COS64 = torch.tensor(np.cos(WORD_THETA), dtype=torch.float64, device=device)
SIN64 = torch.tensor(np.sin(WORD_THETA), dtype=torch.float64, device=device)

def decode_int_t64(aw_t):
    M = aw_t.shape[0]
    v = torch.zeros((M, N_ORB), dtype=torch.float64, device=device)
    v[:, 0] = 1.0
    cs = COS64[aw_t]
    sn = SIN64[aw_t]
    for e_i, (p, q) in enumerate(EDGES_L):
        co, si = cs[:, e_i], sn[:, e_i]
        vp, vq = v[:, p].clone(), v[:, q].clone()
        v[:, p] = co * vp - si * vq
        v[:, q] = si * vp + co * vq
    return v

def givens_cont_torch(aw_f):
    theta = aw_f * SC
    cs = torch.cos(theta)
    sn = torch.sin(theta)
    v = torch.zeros((N_ROWS, N_ORB), dtype=aw_f.dtype, device=aw_f.device)
    v[:, 0] = 1.0
    for e_i, (p, q) in enumerate(EDGES_L):
        co, si = cs[:, e_i], sn[:, e_i]
        vp, vq = v[:, p], v[:, q]
        new_p = co * vp - si * vq
        new_q = si * vp + co * vq
        v = v.clone()
        v[:, p] = new_p
        v[:, q] = new_q
    return v.view(R, B, N_ORB)

def encode_np_words(vecs_np):
    """Exact inverse Givens tree encoding: unit vectors -> continuous angle words in [0, 128)."""
    v = vecs_np / np.linalg.norm(vecs_np, axis=1, keepdims=True)
    v = v.copy()
    th = np.zeros((v.shape[0], N_EDGES), dtype=np.float64)
    for t in range(N_EDGES - 1, -1, -1):
        p, c = EDGES_L[t]
        a, b = v[:, p], v[:, c]
        th[:, t] = np.arctan2(b, a)
        v[:, p] = np.hypot(a, b)
        v[:, c] = 0.0
    return np.mod(th / np.pi, 2.0) * 64.0

def decode_cont_np(aw_f_np):
    th = aw_f_np * SC
    v = np.zeros((aw_f_np.shape[0], N_ORB), dtype=np.float64)
    v[:, 0] = 1.0
    for t, (p, c) in enumerate(EDGES_L):
        a, b = v[:, p].copy(), v[:, c].copy()
        co, si = np.cos(th[:, t]), np.sin(th[:, t])
        v[:, p] = co * a - si * b
        v[:, c] = si * a + co * b
    return v

def build_uu_t64(u_t):
    return (u_t[..., tr_t] * u_t[..., tc_t]) * sc64_t

def build_X_t32(U_t, W_t):
    un = U_t * torch.rsqrt(torch.sum(U_t * U_t, dim=2, keepdim=True).clamp_min(1e-24))
    uu = (un[:, :, tr_t] * un[:, :, tc_t]) * sc32_t[None, None, :]
    return torch.bmm(W_t.transpose(1, 2), uu).reshape(-1, N_SYM)

@torch.no_grad()
def exact_e2_from_UW(U_t, W_t):
    ud = U_t.double()
    un = ud * torch.rsqrt(torch.sum(ud * ud, dim=2, keepdim=True).clamp_min(1e-24))
    uu = build_uu_t64(un)
    X = torch.bmm(W_t.double().transpose(1, 2), uu).reshape(-1, N_SYM)
    G = X @ X.T
    val = torch.sum(G * G) - 2.0 * torch.sum((X @ T64) * X) + NORM_SQ
    return 1e3 * math.sqrt(max(float(val.item()), 0.0))

@torch.no_grad()
def exact_e2_from_E(E64):
    return 1e3 * math.sqrt(max(float(torch.sum(E64 * E64).item()), 0.0))

@torch.no_grad()
def exact_e2_from_aw(aw_t, W_t):
    U = decode_int_t64(aw_t).view(R, B, N_ORB)
    uu = build_uu_t64(U)
    X = torch.bmm(W_t.double().transpose(1, 2), uu).reshape(-1, N_SYM)
    return exact_e2_from_E(X.T @ X - T64)

def trim_C(W_np, C_tgt):
    M = np.einsum('rbc,rdc->rbd', W_np, W_np)
    ww = np.zeros((R, B, C_tgt), dtype=np.float64)
    for r in range(R):
        lam, V = np.linalg.eigh(M[r])
        lam, V = lam[::-1][:C_tgt], V[:, ::-1][:, :C_tgt]
        ww[r, :, :len(lam)] = V * np.sqrt(np.clip(lam, 0.0, None))[None, :]
    return ww

# Sanity checks
AW0_t = torch.tensor(AW_U0, dtype=torch.int64, device=device)
W0_t = torch.tensor(W0, dtype=torch.float64, device=device)
U0_chk = decode_int_t64(AW0_t).view(R, B, N_ORB)
u_err = float(torch.max(torch.abs(U0_chk.cpu() - torch.tensor(U0))).item())
assert u_err < 1e-12
e2_base = exact_e2_from_aw(AW0_t, W0_t)
print(f'Target Ts loaded | max|U_chk - U0| = {u_err:.3e} | EXACT base e2 = {e2_base:.6f} mHa')
assert abs(e2_base - 20.0) < 0.01

@torch.no_grad()
def refit_W_best(aw_t, W_init_t, steps=3000, lr_hi=0.004, lr_lo=0.00005):
    U_fix = decode_int_t64(aw_t).view(R, B, N_ORB)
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
def score_cands_dF(cands_aw, uu_old, a_vec, s_val, aa, Ea, E):
    u_c = decode_int_t64(cands_aw)
    d_mat = build_uu_t64(u_c) - uu_old.unsqueeze(0)
    d_Ea = d_mat @ Ea
    Ed = d_mat @ E
    d_Ed = torch.sum(Ed * d_mat, dim=1)
    dd = torch.sum(d_mat * d_mat, dim=1)
    ad = d_mat @ a_vec
    dF = (
        4.0 * d_Ea
        + 2.0 * s_val * d_Ed
        + 2.0 * aa * dd
        + 2.0 * (ad * ad)
        + 4.0 * s_val * ad * dd
        + (s_val * s_val) * (dd * dd)
    )
    return dF, d_mat

@torch.no_grad()
def exact_single_sweep(aw_t, W_t, deltas=(-1, 1), shuffle_seed=0):
    ts = time.time()
    aw_cur = aw_t.clone()
    U_cur = decode_int_t64(aw_cur).view(R, B, N_ORB)
    uu_cur = build_uu_t64(U_cur)
    X_cur = torch.bmm(W_t.transpose(1, 2), uu_cur)
    Xf = X_cur.reshape(-1, N_SYM)
    E = Xf.T @ Xf - T64
    e_start = exact_e2_from_E(E)
    n_d = len(deltas)
    n_cand = N_EDGES * n_d
    e_idx = torch.arange(N_EDGES, device=device).repeat_interleave(n_d)
    d_vals = torch.tensor(deltas, dtype=torch.int64, device=device).repeat(N_EDGES)
    row_idx = torch.arange(n_cand, device=device)
    rng = np.random.default_rng(shuffle_seed)
    acc = 0
    for rb in rng.permutation(N_ROWS):
        rb = int(rb)
        r_i, b_i = divmod(rb, B)
        w_vec = W_t[r_i, b_i]
        s_val = float(torch.dot(w_vec, w_vec).item())
        if s_val < 1e-18:
            continue
        a_vec = X_cur[r_i].T @ w_vec
        aa = float(torch.dot(a_vec, a_vec).item())
        uu_old = uu_cur[r_i, b_i]
        Ea = E @ a_vec
        cands = aw_cur[rb].unsqueeze(0).expand(n_cand, N_EDGES).clone()
        cands[row_idx, e_idx] = (cands[row_idx, e_idx] + d_vals) % 128
        dF, d_mat = score_cands_dF(cands, uu_old, a_vec, s_val, aa, Ea, E)
        best_val, best_k = torch.min(dF, dim=0)
        if float(best_val.item()) < -1e-9:
            k = int(best_k.item())
            d_best = d_mat[k]
            aw_cur[rb] = cands[k]
            uu_cur[r_i, b_i] = uu_old + d_best
            X_cur[r_i] = X_cur[r_i] + torch.outer(w_vec, d_best)
            E = E + torch.outer(a_vec, d_best) + torch.outer(d_best, a_vec) + s_val * torch.outer(d_best, d_best)
            acc += 1
    X_chk = torch.bmm(W_t.transpose(1, 2), uu_cur).reshape(-1, N_SYM)
    e_end = exact_e2_from_E(X_chk.T @ X_chk - T64)
    print(f'      1w(d={deltas}): {e_start:9.5f} -> {e_end:9.5f} mHa  acc={acc:4d}/{N_ROWS}  ({time.time()-ts:.1f}s)')
    return e_end, aw_cur, acc

@torch.no_grad()
def exact_pair_sweep(aw_t, W_t, top_e=14, shuffle_seed=0):
    ts = time.time()
    aw_cur = aw_t.clone()
    U_cur = decode_int_t64(aw_cur).view(R, B, N_ORB)
    uu_cur = build_uu_t64(U_cur)
    X_cur = torch.bmm(W_t.transpose(1, 2), uu_cur)
    Xf = X_cur.reshape(-1, N_SYM)
    E = Xf.T @ Xf - T64
    e_start = exact_e2_from_E(E)
    e1_idx = torch.arange(N_EDGES, device=device).repeat_interleave(2)
    d1_vals = torch.tensor([-1, 1], dtype=torch.int64, device=device).repeat(N_EDGES)
    r1_idx = torch.arange(N_EDGES * 2, device=device)
    p_i, p_j, pd_i, pd_j = [], [], [], []
    for a in range(top_e):
        for b in range(a + 1, top_e):
            for da in (-1, 1):
                for db in (-1, 1):
                    p_i.append(a); p_j.append(b); pd_i.append(da); pd_j.append(db)
    p_i_t = torch.tensor(p_i, dtype=torch.long, device=device)
    p_j_t = torch.tensor(p_j, dtype=torch.long, device=device)
    pd_i_t = torch.tensor(pd_i, dtype=torch.int64, device=device)
    pd_j_t = torch.tensor(pd_j, dtype=torch.int64, device=device)
    n_pairs = len(p_i)
    rp_idx = torch.arange(n_pairs, device=device)
    rng = np.random.default_rng(shuffle_seed)
    acc = 0
    for rb in rng.permutation(N_ROWS):
        rb = int(rb)
        r_i, b_i = divmod(rb, B)
        w_vec = W_t[r_i, b_i]
        s_val = float(torch.dot(w_vec, w_vec).item())
        if s_val < 1e-18:
            continue
        a_vec = X_cur[r_i].T @ w_vec
        aa = float(torch.dot(a_vec, a_vec).item())
        uu_old = uu_cur[r_i, b_i]
        Ea = E @ a_vec
        c1 = aw_cur[rb].unsqueeze(0).expand(N_EDGES * 2, N_EDGES).clone()
        c1[r1_idx, e1_idx] = (c1[r1_idx, e1_idx] + d1_vals) % 128
        dF1, d1_mat = score_cands_dF(c1, uu_old, a_vec, s_val, aa, Ea, E)
        edge_best_dF = dF1.view(N_EDGES, 2).min(dim=1).values
        _, top_edges = torch.topk(-edge_best_dF, k=top_e)
        ei_g, ej_g = top_edges[p_i_t], top_edges[p_j_t]
        cp = aw_cur[rb].unsqueeze(0).expand(n_pairs, N_EDGES).clone()
        cp[rp_idx, ei_g] = (cp[rp_idx, ei_g] + pd_i_t) % 128
        cp[rp_idx, ej_g] = (cp[rp_idx, ej_g] + pd_j_t) % 128
        dFp, dp_mat = score_cands_dF(cp, uu_old, a_vec, s_val, aa, Ea, E)
        best_val, best_k = torch.min(dFp, dim=0)
        best_1_val, best_1_k = torch.min(dF1, dim=0)
        if float(best_val.item()) < min(-1e-9, float(best_1_val.item()) - 1e-11):
            k = int(best_k.item())
            d_best = dp_mat[k]
            aw_cur[rb] = cp[k]
            uu_cur[r_i, b_i] = uu_old + d_best
            X_cur[r_i] = X_cur[r_i] + torch.outer(w_vec, d_best)
            E = E + torch.outer(a_vec, d_best) + torch.outer(d_best, a_vec) + s_val * torch.outer(d_best, d_best)
            acc += 1
        elif float(best_1_val.item()) < -1e-9:
            k = int(best_1_k.item())
            d_best = d1_mat[k]
            aw_cur[rb] = c1[k]
            uu_cur[r_i, b_i] = uu_old + d_best
            X_cur[r_i] = X_cur[r_i] + torch.outer(w_vec, d_best)
            E = E + torch.outer(a_vec, d_best) + torch.outer(d_best, a_vec) + s_val * torch.outer(d_best, d_best)
            acc += 1
    X_chk = torch.bmm(W_t.transpose(1, 2), uu_cur).reshape(-1, N_SYM)
    e_end = exact_e2_from_E(X_chk.T @ X_chk - T64)
    print(f'      2w(top={top_e}, {n_pairs} pairs): {e_start:9.5f} -> {e_end:9.5f} mHa  acc={acc:4d}/{N_ROWS}  ({time.time()-ts:.1f}s)')
    return e_end, aw_cur, acc

# ============ STAGE 1: GLOBAL CONTINUOUS C=44 IN UNIT-VECTOR SPACE U (15k steps) ============
C_TGT = 44
CONT_STEPS = 15000
print(f'\n================ STAGE 1: GLOBAL CONTINUOUS C={C_TGT} IN U-SPACE ({CONT_STEPS} steps) ================')
W_init = trim_C(W0, C_TGT)
U_p = torch.tensor(U0, dtype=torch.float32, device=device, requires_grad=True)
W_p = torch.tensor(W_init, dtype=torch.float32, device=device, requires_grad=True)
opt_c = torch.optim.Adam([{'params': [U_p], 'lr': 0.002}, {'params': [W_p], 'lr': 0.005}])
best_cont_e = exact_e2_from_UW(U_p.detach(), W_p.detach())
best_U_np = U_p.detach().double().cpu().numpy().copy()
best_W_np = W_p.detach().double().cpu().numpy().copy()
print(f'  step     0: e2_cont = {best_cont_e:9.4f} mHa')
for s in range(1, CONT_STEPS + 1):
    prog = 0.5 * (1.0 + math.cos(math.pi * s / CONT_STEPS))
    opt_c.param_groups[0]['lr'] = 0.002 * (0.02 + 0.98 * prog)
    opt_c.param_groups[1]['lr'] = 0.005 * (0.02 + 0.98 * prog)
    opt_c.zero_grad(set_to_none=True)
    X = build_X_t32(U_p, W_p)
    G = X @ X.T
    XV = X @ VK
    loss = torch.sum(G * G) - 2.0 * torch.sum(XV * XV)
    loss.backward()
    opt_c.step()
    if s in (2500, 5000, 10000, CONT_STEPS):
        ec = exact_e2_from_UW(U_p.detach(), W_p.detach())
        if ec < best_cont_e:
            best_cont_e = ec
            best_U_np = U_p.detach().double().cpu().numpy().copy()
            best_W_np = W_p.detach().double().cpu().numpy().copy()
        print(f'  step {s:5d}: e2_cont = {ec:9.4f} mHa  best={best_cont_e:9.4f}  ({time.time()-t0:.1f}s)')

# Exact inverse Givens encode U_cont -> aw_cont in [0, 128)
U_flat = best_U_np.reshape(N_ROWS, N_ORB)
U_flat = U_flat / np.linalg.norm(U_flat, axis=1, keepdims=True)
aw_cont_np = encode_np_words(U_flat)
enc_err = np.max(np.abs(decode_cont_np(aw_cont_np) - U_flat))
print(f'Exact inverse Givens encode check: max|decode(aw_cont) - U_cont| = {enc_err:.3e}')
assert enc_err < 1e-10

# ============ STAGE 2: 12-ROUND PROGRESSIVE SENSITIVITY LOCKING (SAFE lr_aw=0.001!) ============
N_ROUNDS = 12
HEAL_STEPS = 250
print(f'\n================ STAGE 2: {N_ROUNDS}-ROUND GRAD-LOCK (SAFE lr_aw=0.001, heal={HEAL_STEPS}) ================')
aw_p = torch.tensor(aw_cont_np, dtype=torch.float32, device=device, requires_grad=True)
W_lp = torch.tensor(best_W_np, dtype=torch.float32, device=device, requires_grad=True)
locked = torch.zeros((N_ROWS, N_EDGES), dtype=torch.bool, device=device)
locked_vals = torch.zeros((N_ROWS, N_EDGES), dtype=torch.float32, device=device)

for rnd in range(1, N_ROUNDS + 1):
    # Sensitivity gradient at current point
    if aw_p.grad is not None:
        aw_p.grad.zero_()
    U_t = givens_cont_torch(aw_p)
    X = build_X_t32(U_t, W_lp)
    G = X @ X.T
    XV = X @ VK
    loss = torch.sum(G * G) - 2.0 * torch.sum(XV * XV)
    loss.backward()
    with torch.no_grad():
        g = aw_p.grad.detach()
        sens = torch.where(locked, torch.tensor(-1.0, device=device), g.abs())
        n_free = int((~locked).sum().item())
        k_lock = n_free if rnd == N_ROUNDS else max(1, int(math.ceil(n_free / (N_ROUNDS - rnd + 1))))
        _, top_idx = torch.topk(sens.view(-1), k=k_lock)
        af = aw_p.view(-1)
        gf = g.view(-1)
        lf = locked_vals.view(-1)
        kf = locked.view(-1)
        x = af[top_idx]
        near = torch.round(x)
        choose_g = torch.where(gf[top_idx] > 0, torch.floor(x), torch.ceil(x))
        snapped = torch.where((x - near).abs() > 0.15, choose_g, near)
        lf[top_idx] = snapped
        kf[top_idx] = True
        af[top_idx] = snapped

    if rnd < N_ROUNDS and HEAL_STEPS > 0:
        h_opt = torch.optim.Adam([{'params': [aw_p], 'lr': 0.001}, {'params': [W_lp], 'lr': 0.002}])
        for hs in range(1, HEAL_STEPS + 1):
            prog = 0.5 * (1.0 + math.cos(math.pi * hs / HEAL_STEPS))
            h_opt.param_groups[0]['lr'] = 0.0001 + 0.0009 * prog
            h_opt.param_groups[1]['lr'] = 0.0002 + 0.0018 * prog
            h_opt.zero_grad(set_to_none=True)
            U_t = givens_cont_torch(aw_p)
            X = build_X_t32(U_t, W_lp)
            G = X @ X.T
            XV = X @ VK
            loss = torch.sum(G * G) - 2.0 * torch.sum(XV * XV)
            loss.backward()
            aw_p.grad.masked_fill_(locked, 0.0)
            h_opt.step()
            with torch.no_grad():
                aw_p.copy_(torch.where(locked, locked_vals, aw_p))

    with torch.no_grad():
        er = exact_e2_from_UW(givens_cont_torch(aw_p), W_lp)
    print(f'      lock {rnd:2d}/{N_ROUNDS} ({int(locked.sum().item()):5d}/{N_ROWS*N_EDGES}): e2={er:9.4f} mHa  ({time.time()-t0:.1f}s)')

aw_cur = (torch.round(locked_vals).long() % 128).to(device)
W_cur = W_lp.detach().double().clone()
e_locked = exact_e2_from_aw(aw_cur, W_cur)
e_w0, W_cur = refit_W_best(aw_cur, W_cur, steps=3500, lr_hi=0.003, lr_lo=0.00005)
print(f'  [Locked] e2={e_locked:.5f} mHa  |  [W-refit 0] e2={e_w0:.5f} mHa')

# ============ STAGE 3: EXACT GPU RANK-1 +-1 + HAMMING-2 PAIR-MOVES + W-REFIT ============
print('\n================ STAGE 3: EXACT GPU RANK-1 1w + 2w + W-REFIT ================')
best_e = e_w0
best_aw = aw_cur.clone()
best_W = W_cur.clone()
history = [{'stage': 'cont_best', 'e2_mha': round(best_cont_e, 6)}, {'stage': 'locked', 'e2_mha': round(e_locked, 6)}, {'stage': 'wrefit0', 'e2_mha': round(e_w0, 6)}]

for rnd in range(1, 5):
    e_1, aw_cur, acc_1 = exact_single_sweep(aw_cur, W_cur, deltas=(-1, 1), shuffle_seed=600 + rnd)
    e_p, aw_cur, acc_p = exact_pair_sweep(aw_cur, W_cur, top_e=14, shuffle_seed=700 + rnd)
    e_wr, W_new = refit_W_best(aw_cur, W_cur, steps=2500, lr_hi=0.002, lr_lo=0.00003)
    if e_wr < e_p:
        W_cur, e_cur = W_new, e_wr
    else:
        e_cur = e_p
    if e_cur < best_e:
        best_e, best_aw, best_W = e_cur, aw_cur.clone(), W_cur.clone()
    print(f'  [R{rnd}] e2={e_cur:9.5f} mHa  best={best_e:9.5f}  (acc={acc_1}+{acc_p}, {time.time()-t0:.1f}s)')
    history.append({'round': rnd, 'e2_mha': round(best_e, 6), 'acc_1': acc_1, 'acc_p': acc_p})

out_npz = '/kaggle/working/qat_v10_C44.npz'
np.savez_compressed(
    out_npz,
    angle_words_u=best_aw.cpu().numpy(),
    angle_words_h1=AW_H1,
    angle_words=np.vstack([AW_H1, best_aw.cpu().numpy()]),
    tree_edges=EDGES,
    W=best_W.cpu().numpy(),
    C=np.array([C_TGT], dtype=np.int64),
    e2_mha=np.array([best_e], dtype=np.float64),
)
summary = {
    'C': C_TGT,
    'e_cont': round(best_cont_e, 6),
    'e_locked': round(e_locked, 6),
    'e_wrefit0': round(e_w0, 6),
    'e_final': round(best_e, 6),
    'passed_20mHa': bool(best_e < 20.0),
    'elapsed_s': round(time.time() - t0, 1),
    'history': history,
}
with open('/kaggle/working/qat_v10_results.json', 'w') as f:
    json.dump(summary, f, indent=2)

print('\n=== V10 SUMMARY ===')
print(json.dumps(summary, indent=2))
print(f'Saved {out_npz} (e2={best_e:.6f} mHa)')
