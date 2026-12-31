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
work = '/tmp/qat_v9'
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
sc64_t = torch.tensor(sc_np, dtype=torch.float64, device=device)

WORD_THETA = np.arange(128, dtype=np.float64) * SC
COS64 = torch.tensor(np.cos(WORD_THETA), dtype=torch.float64, device=device)
SIN64 = torch.tensor(np.sin(WORD_THETA), dtype=torch.float64, device=device)

def decode_batch_t64(aw_t):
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
    return (u_t[..., tr_t] * u_t[..., tc_t]) * sc64_t

def build_X_t64(U_t, W_t):
    return torch.bmm(W_t.transpose(1, 2), build_uu_t64(U_t))

@torch.no_grad()
def exact_e2_from_E(E64):
    return 1e3 * math.sqrt(max(float(torch.sum(E64 * E64).item()), 0.0))

@torch.no_grad()
def exact_e2_from_aw(aw_t, W_t):
    U = decode_batch_t64(aw_t).view(R, B, N_ORB)
    X = build_X_t64(U, W_t).reshape(-1, N_SYM)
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
U0_chk = decode_batch_t64(AW0_t).view(R, B, N_ORB)
u_err = float(torch.max(torch.abs(U0_chk.cpu() - torch.tensor(U0))).item())
print(f'Target Ts loaded ({Ts.shape}) | max|U_chk - U0| = {u_err:.3e}')
assert u_err < 1e-12
e2_base = exact_e2_from_aw(AW0_t, W0_t)
print(f'EXACT baseline error_2(AW_U0, W0) = {e2_base:.6f} mHa (gate = 20.000 mHa)')
assert abs(e2_base - 20.0) < 0.01

@torch.no_grad()
def refit_W_best(aw_t, W_init_t, steps=2500, lr_hi=0.003, lr_lo=0.00005):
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
def score_cands_dF(cands_aw, uu_old, a_vec, s_val, aa, Ea, E):
    u_c = decode_batch_t64(cands_aw)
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
    U_cur = decode_batch_t64(aw_cur).view(R, B, N_ORB)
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
    """EXACT intra-row Hamming-2 pair-move sweep across ALL 1,143 rows on GPU!
    For each row: rank top `top_e` edges by 1-word |dF| sensitivity, then evaluate ALL
    C(top_e, 2) * 4 = 364 exact joint (+-1, +-1) moves via exact rank-1 Δ||E||_F^2!
    """
    ts = time.time()
    aw_cur = aw_t.clone()
    U_cur = decode_batch_t64(aw_cur).view(R, B, N_ORB)
    uu_cur = build_uu_t64(U_cur)
    X_cur = torch.bmm(W_t.transpose(1, 2), uu_cur)
    Xf = X_cur.reshape(-1, N_SYM)
    E = Xf.T @ Xf - T64
    e_start = exact_e2_from_E(E)

    # Prebuild 1-word (+-1) index tensors for edge sensitivity ranking
    e1_idx = torch.arange(N_EDGES, device=device).repeat_interleave(2)
    d1_vals = torch.tensor([-1, 1], dtype=torch.int64, device=device).repeat(N_EDGES)
    r1_idx = torch.arange(N_EDGES * 2, device=device)

    # Prebuild local pair combinations inside [0..top_e-1]
    p_i, p_j, pd_i, pd_j = [], [], [], []
    for a in range(top_e):
        for b in range(a + 1, top_e):
            for da in (-1, 1):
                for db in (-1, 1):
                    p_i.append(a); p_j.append(b)
                    pd_i.append(da); pd_j.append(db)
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

        # 1. Rank edges by exact 1-word |dF| asymmetry/effect (edges with best min dF)
        c1 = aw_cur[rb].unsqueeze(0).expand(N_EDGES * 2, N_EDGES).clone()
        c1[r1_idx, e1_idx] = (c1[r1_idx, e1_idx] + d1_vals) % 128
        dF1, d1_mat = score_cands_dF(c1, uu_old, a_vec, s_val, aa, Ea, E)
        # Rank edges by smallest (most negative or closest-to-zero) 1-word dF!
        edge_best_dF = dF1.view(N_EDGES, 2).min(dim=1).values
        _, top_edges = torch.topk(-edge_best_dF, k=top_e)

        # 2. Build all n_pairs exact 2-word candidates on top_edges
        ei_g = top_edges[p_i_t]
        ej_g = top_edges[p_j_t]
        cp = aw_cur[rb].unsqueeze(0).expand(n_pairs, N_EDGES).clone()
        cp[rp_idx, ei_g] = (cp[rp_idx, ei_g] + pd_i_t) % 128
        cp[rp_idx, ej_g] = (cp[rp_idx, ej_g] + pd_j_t) % 128
        dFp, dp_mat = score_cands_dF(cp, uu_old, a_vec, s_val, aa, Ea, E)

        best_val, best_k = torch.min(dFp, dim=0)
        best_1_val, best_1_k = torch.min(dF1, dim=0)

        # Accept strictly best move (2-word or 1-word!)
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

# ============ STAGE 1: LOAD qat_v6_C44.npz IF ATTACHED, ELSE FAST WARM-START ============
c44_hits = sorted(glob.glob('/kaggle/input/**/qat_v6_C44.npz', recursive=True))
if c44_hits:
    print(f'Loading warm-start {c44_hits[0]}')
    cw = np.load(c44_hits[0])
    aw_cur = torch.tensor(cw['angle_words_u'].astype(np.int64), dtype=torch.int64, device=device)
    W_cur = torch.tensor(cw['W'].astype(np.float64), dtype=torch.float64, device=device)
    e_cur = exact_e2_from_aw(aw_cur, W_cur)
    print(f'  Warm-start C=44 loaded: e2 = {e_cur:.6f} mHa')
else:
    print('No qat_v6_C44.npz attached — running fast C=44 warm-start (W-refit + 8x exact 1w sweeps)...')
    W_init = torch.tensor(trim_C(W0, 44), dtype=torch.float64, device=device)
    aw_cur = AW0_t.clone()
    e_w0, W_cur = refit_W_best(aw_cur, W_init, steps=4000, lr_hi=0.005, lr_lo=0.0001)
    print(f'  [Warm 0] W-refit FIRST: {e_w0:.6f} mHa')
    for wr in range(1, 9):
        e_sw, aw_cur, acc = exact_single_sweep(aw_cur, W_cur, deltas=(-1, 1), shuffle_seed=10 + wr)
        e_wr, W_new = refit_W_best(aw_cur, W_cur, steps=1800, lr_hi=0.002, lr_lo=0.00005)
        if e_wr < e_sw:
            W_cur, e_cur = W_new, e_wr
        else:
            e_cur = e_sw
        if acc < 40:
            break

best_e = e_cur
best_aw = aw_cur.clone()
best_W = W_cur.clone()
history = [{'stage': 'start', 'e2_mha': round(best_e, 6)}]

# ============ STAGE 2: EXACT HAMMING-2 PAIR-MOVES + WIDE +-3/+-4 + W-REFIT ============
print('\n================ STAGE 2: C=44 HAMMING-2 PAIR-MOVES + +-3/+-4 + W-REFIT ================')
for rnd in range(1, 6):
    # 1. Exact intra-row Hamming-2 pair sweep (416,052 joint 2-word moves!)
    e_p, aw_cur, acc_p = exact_pair_sweep(aw_cur, W_cur, top_e=14, shuffle_seed=300 + rnd)
    # 2. Follow with wide single-word escape sweep (+-2, +-3)
    e_w, aw_cur, acc_w = exact_single_sweep(aw_cur, W_cur, deltas=(-3, -2, 2, 3), shuffle_seed=400 + rnd)
    # 3. Clean 1w +-1 sweep
    e_1, aw_cur, acc_1 = exact_single_sweep(aw_cur, W_cur, deltas=(-1, 1), shuffle_seed=500 + rnd)
    # 4. Best-checkpointed W-refit
    e_wr, W_new = refit_W_best(aw_cur, W_cur, steps=2500, lr_hi=0.002, lr_lo=0.00002)
    if e_wr < e_1:
        W_cur, e_cur = W_new, e_wr
    else:
        e_cur = e_1
    if e_cur < best_e:
        best_e, best_aw, best_W = e_cur, aw_cur.clone(), W_cur.clone()
    n_chg = int((best_aw != AW0_t).sum().item())
    print(f'  [P{rnd}] e2={e_cur:9.5f} mHa  best={best_e:9.5f}  changed={n_chg}  (acc={acc_p}+{acc_w}+{acc_1}, {time.time()-t0:.1f}s)')
    history.append({'round': rnd, 'e2_mha': round(best_e, 6), 'acc_p': acc_p, 'acc_w': acc_w, 'acc_1': acc_1, 'changed': n_chg})
    if best_e < 20.0:
        print('  *** BREAKTHROUGH: C=44 PASSED < 20.000 mHa GATE!! ***')
    if acc_p + acc_w + acc_1 == 0:
        print('  Converged (0 improving 1w/2w/wide moves).')
        break

# Final deep W polish
e_fin, W_fin = refit_W_best(best_aw, best_W, steps=5000, lr_hi=0.002, lr_lo=0.00001)
if e_fin < best_e:
    best_e, best_W = e_fin, W_fin

n_chg = int((best_aw != AW0_t).sum().item())
out_npz = '/kaggle/working/qat_v9_C44.npz'
np.savez_compressed(
    out_npz,
    angle_words_u=best_aw.cpu().numpy(),
    angle_words_h1=AW_H1,
    angle_words=np.vstack([AW_H1, best_aw.cpu().numpy()]),
    tree_edges=EDGES,
    W=best_W.cpu().numpy(),
    C=np.array([44], dtype=np.int64),
    e2_mha=np.array([best_e], dtype=np.float64),
)
summary = {
    'C': 44,
    'e_final': round(best_e, 6),
    'passed_20mHa': bool(best_e < 20.0),
    'changed_words': n_chg,
    'elapsed_s': round(time.time() - t0, 1),
    'history': history,
}
with open('/kaggle/working/qat_v9_results.json', 'w') as f:
    json.dump(summary, f, indent=2)

print('\n=== V9 SUMMARY ===')
print(json.dumps(summary, indent=2))
print(f'Saved {out_npz} (e2={best_e:.6f} mHa)')
