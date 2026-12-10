"""
CHIN v2 (단계 v1.0 · v1.1 · v2.0) — 맥락 의존적 고차 상호작용 구위 모델. 실험용 모듈이며 운영(웹·클라우드)에는 쓰지 않는다.

제안서 : docs/proposals/CHIN_v2_구위모델_개발제안서_261210.md (실험 전 초안)
구현 범위 (2026-12-10 사용자 결정)
  - main  : 주효과만 (GAM 기준선)
  - E01   : v1.0 주효과 + 2차 저랭크 상호작용 (91쌍)
  - E02   : v1.1 + 3차 저랭크 상호작용 (364조)
  - E04a  : v2.0 E02 + 투구 내부 맥락 게이트 (게이트는 2차 이하와의 중복만 페널티로 억제, 3차 항 유지)
  - E04b  : v2.0 3차 대체형. E01 + 게이트 (게이트가 3차 이상을 맡음)
  제외 : v1.2 공유 앙상블(TabM, M=1 고정), v2.1 참조 분포, ZIB 우도
구조
  f(x) = b0 + Σ_j β_jᵀ b_j(x_j) + Σ_{j<k} Σ_r a_jk,r u_jr u_kr + Σ_{j<k<l} Σ_r a_jkl,r u_jr u_kr u_lr + Σ_{j<k} Σ_r g_jk,r(x_-jk) u_jr u_kr
  b_j : 학습 주변분포 기준으로 중심화·표준화한 고정 기저 (연속 = 3차 B-spline 7개 + 결측 표시, 회전축 = Fourier 2차, 투구손 = 대비)
  u_jr = v_jrᵀ b_j : 중심화된 기저의 선형결합이라 주변분포 곱 Q 에서 평균 0 → 2·3차 항은 하위 차수와 Q 기준 직교 (함수적 ANOVA)
  g : x_j, x_k 를 뺀 나머지 변수의 합 표현(DeepSets) → MLP → γ·tanh. 쌍별 마스크가 정확히 성립한다
  게이트의 하위 차수 중복은 학습 배치에서 [기저, 2차 곱] 위 ridge 투영 비율을 페널티로 줄인다 (제안서의 '근사 직교화 페널티')
장치 : pick_device('auto') = CUDA → MPS → CPU. 학습 텐서를 장치에 한 번만 올리고 배치는 seed 고정 Generator 로 섞는다
"""
import copy
import math
import time
from itertools import combinations

import numpy as np
import torch
from torch import nn

SPLINE, CIRC, CAT = 'spline', 'circ', 'cat'


# ---------------------------------------------------------------------------
# 장치
# ---------------------------------------------------------------------------
def pick_device(pref='auto', threads=None, log=print):
    """pref : auto | cuda | mps | cpu. auto 는 CUDA → MPS → CPU 순으로 쓸 수 있는 장치를 고른다.
    cuda · mps 를 지정했는데 쓸 수 없으면 오류. TF32 는 끈다 (유한차분 상호작용이 작아 fp32 정밀도를 유지)"""
    if threads:
        torch.set_num_threads(threads)
    has_mps = getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()
    if pref == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'--device cuda 지정했지만 CUDA 를 쓸 수 없음 (torch {torch.__version__}, CUDA 빌드 {torch.version.cuda})')
    if pref == 'mps' and not has_mps:
        raise RuntimeError('--device mps 지정했지만 MPS 를 쓸 수 없음')
    if pref in ('auto', 'cuda') and torch.cuda.is_available():
        dev = torch.device('cuda')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info()
        info = {'device': 'cuda', 'name': torch.cuda.get_device_name(0), 'mem_total_gb': round(total / 2 ** 30, 2),
                'mem_free_gb': round(free / 2 ** 30, 2), 'torch': torch.__version__, 'cuda': torch.version.cuda}
    elif pref in ('auto', 'mps') and has_mps:
        dev = torch.device('mps')
        info = {'device': 'mps', 'name': 'Apple MPS', 'torch': torch.__version__}
    else:
        dev = torch.device('cpu')
        info = {'device': 'cpu', 'name': 'CPU', 'threads': torch.get_num_threads(), 'torch': torch.__version__}
    log('장치', info)
    return dev, info


def peak_mem_gb(dev):
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if dev.type == 'cuda' else float('nan')


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 입력 : hof_net.Prep 출력 (xn 표준화 · miss · xc) → X [n,p] (범주는 0/1), M [n,p] 결측
# ---------------------------------------------------------------------------
def to_xm(xn, miss, xc):
    """수치 변수 뒤에 범주 변수(투구손 : 코드 2 = 두 번째 범주 → 1) 를 붙인다. 코드 0 = 미관측 → 결측"""
    if xc.shape[1] == 0:
        return xn.float(), miss.float()
    cx = (xc == 2).float()
    cm = (xc == 0).float()
    return torch.cat([xn.float(), cx], 1), torch.cat([miss.float(), cm], 1)


# ---------------------------------------------------------------------------
# 기저
# ---------------------------------------------------------------------------
def bspline3(x, t):
    """3차 B-spline (Cox–de Boor). x [B,q], t [q,m] (양 끝 4중 매듭) → [B,q,m-4]. 경계 밖은 경계값으로 자른다"""
    lo, hi = t[:, 3], t[:, -4]
    x = torch.minimum(torch.maximum(x, lo), hi - 1e-6 * (hi - lo))
    xe = x[..., None]
    B = ((xe >= t[:, :-1]) & (xe < t[:, 1:])).to(x.dtype)
    for k in range(1, 4):
        d1 = t[:, k:-1] - t[:, :-(k + 1)]
        d2 = t[:, k + 1:] - t[:, 1:-k]
        left = torch.where(d1 > 0, (xe - t[:, :-(k + 1)]) / d1.clamp_min(1e-12), torch.zeros_like(d1))
        right = torch.where(d2 > 0, (t[:, k + 1:] - xe) / d2.clamp_min(1e-12), torch.zeros_like(d2))
        B = left * B[..., :-1] + right * B[..., 1:]
    return B


class BasisBank(nn.Module):
    """고정 기저 (학습 파라미터 없음). kinds[j] ∈ {spline, circ, cat}, 모든 변수 d=8 차원으로 맞춤 (빈 칸 0).
    circ 는 표준화 전 각도(도)로 되돌릴 평균·표준편차가 필요하다 (circ_ms[j] = (mean, std))"""

    def __init__(self, X, M, kinds, circ_ms=None, d=8, n_inner=3, ref_rows=200_000, seed=42):
        super().__init__()
        self.kinds, self.d, self.p = list(kinds), d, len(kinds)
        self.sp_idx = [j for j, k in enumerate(kinds) if k == SPLINE]
        self.ci_idx = [j for j, k in enumerate(kinds) if k == CIRC]
        self.ca_idx = [j for j, k in enumerate(kinds) if k == CAT]
        circ_ms = circ_ms or {}
        g = np.random.default_rng(seed)
        idx = torch.from_numpy(g.choice(len(X), min(len(X), ref_rows), replace=False))
        Xr, Mr = X[idx], M[idx]
        knots = []
        for j in self.sp_idx:
            v = Xr[:, j][Mr[:, j] < 0.5].double().numpy()
            qs = np.quantile(v, [0.005] + list(np.linspace(0, 1, n_inner + 2)[1:-1]) + [0.995])
            qs = np.maximum.accumulate(qs + np.arange(len(qs)) * 1e-6)
            knots.append(np.concatenate([[qs[0]] * 3, qs, [qs[-1]] * 3]))
        self.register_buffer('knots', torch.tensor(np.array(knots), dtype=torch.float32).reshape(len(self.sp_idx), -1))
        self.register_buffer('circ_mean', torch.tensor([circ_ms.get(j, (0.0, 1.0))[0] for j in self.ci_idx], dtype=torch.float32))
        self.register_buffer('circ_std', torch.tensor([circ_ms.get(j, (0.0, 1.0))[1] for j in self.ci_idx], dtype=torch.float32))
        self.register_buffer('mu', torch.zeros(self.p, d))
        self.register_buffer('sd', torch.ones(self.p, d))
        with torch.no_grad():
            raw = self.raw(Xr.float(), Mr.float())
            mu = raw.mean(0)
            col_sd = raw.std(0)
            used = (col_sd > 1e-8).float()
            # 변수 단위 스케일 : 값 칸(결측 표시 제외)의 RMS 표준편차 하나로 나눈다.
            # 칸별로 나누면 드문 칸(결측 0.02%, 가장자리 spline)이 수십 배로 커져 3차 곱이 폭주한다. 결측 표시는 중심화만
            miss_col = torch.zeros(self.p, d, dtype=torch.bool)
            nb = self.knots.shape[1] - 4 if self.sp_idx else 0
            for j in self.sp_idx:
                miss_col[j, nb] = True
            for j in self.ci_idx:
                miss_col[j, 4] = True
            for j in self.ca_idx:
                miss_col[j, 1] = True
            val = used * (~miss_col).float()
            blk = torch.sqrt((col_sd ** 2 * val).sum(1) / val.sum(1).clamp_min(1))
            blk = torch.where(blk > 1e-8, blk, torch.ones_like(blk))
            sd = torch.where(miss_col, torch.ones_like(col_sd), blk[:, None].expand_as(col_sd))
            self.mu.copy_(mu)
            self.sd.copy_(sd)
            self.register_buffer('used', used)   # 쓰이는 칸 (빈 칸 0)

    def raw(self, X, M):
        B = X.shape[0]
        out = X.new_zeros(B, self.p, self.d)
        if self.sp_idx:
            xs, ms = X[:, self.sp_idx], M[:, self.sp_idx]
            bs = bspline3(xs, self.knots) * (1 - ms)[..., None]
            nb = bs.shape[-1]
            out[:, self.sp_idx, :nb] = bs
            out[:, self.sp_idx, nb] = ms
        if self.ci_idx:
            a = (X[:, self.ci_idx] * self.circ_std + self.circ_mean) * (math.pi / 180)
            m = M[:, self.ci_idx]
            f = torch.stack([torch.sin(a), torch.cos(a), torch.sin(2 * a), torch.cos(2 * a)], -1) * (1 - m)[..., None]
            out[:, self.ci_idx, :4] = f
            out[:, self.ci_idx, 4] = m
        if self.ca_idx:
            out[:, self.ca_idx, 0] = X[:, self.ca_idx] * (1 - M[:, self.ca_idx])
            out[:, self.ca_idx, 1] = M[:, self.ca_idx]
        return out

    def forward(self, X, M):
        """중심화·표준화된 기저 [B,p,d] (빈 칸은 0)"""
        return (self.raw(X, M) - self.mu) / self.sd * self.used


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
class CHIN(nn.Module):
    def __init__(self, basis, rank=8, use_pair=True, use_triple=True, use_gate=False, h=32, gamma=0.5, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        self.basis = basis
        p, d = basis.p, basis.d
        self.p, self.d, self.rank = p, d, rank
        self.use_pair, self.use_triple, self.use_gate, self.gamma = use_pair, use_triple, use_gate, gamma
        self.register_buffer('pairs', torch.tensor(list(combinations(range(p), 2)), dtype=torch.long))
        self.register_buffer('triples', torch.tensor(list(combinations(range(p), 3)), dtype=torch.long))
        self.bias = nn.Parameter(torch.zeros(()))
        self.main = nn.Parameter(torch.zeros(p, d))
        self.proj = nn.Parameter(torch.randn(p, d, rank) * 0.1)
        self.a2 = nn.Parameter(torch.randn(len(self.pairs), rank) * 0.01)
        self.a3 = nn.Parameter(torch.randn(len(self.triples), rank) * 0.01)
        # 게이트 : 변수 토큰 e_f = W_f b_f + id_f, 쌍 맥락 c_jk = Σ_f e_f − e_j − e_k + pair_emb_jk
        self.tok_w = nn.Parameter(torch.randn(p, d, h) / math.sqrt(d))
        self.tok_id = nn.Parameter(torch.randn(p, h) * 0.1)
        self.pair_emb = nn.Parameter(torch.randn(len(self.pairs), h) * 0.1)
        self.gate_mlp = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Linear(h, rank))
        nn.init.normal_(self.gate_mlp[-1].weight, std=1e-3)    # 0 근처에서 시작하되 전부 0 은 아님 (기울기 소멸 방지)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def gate_params(self):
        return [self.tok_w, self.tok_id, self.pair_emb] + list(self.gate_mlp.parameters())

    def gate(self, b):
        e = torch.einsum('bpd,pdh->bph', b, self.tok_w) + self.tok_id          # [B,p,h]
        s = e.sum(1, keepdim=True)
        c = s - e[:, self.pairs[:, 0]] - e[:, self.pairs[:, 1]] + self.pair_emb   # [B,91,h], x_j · x_k 제외
        return self.gamma * torch.tanh(self.gate_mlp(c))                         # [B,91,R]

    def forward(self, X, M, parts=False):
        b = self.basis(X, M)
        main = torch.einsum('bpd,pd->bp', b, self.main)
        out = {'b': b, 'main': main}
        f = self.bias + main.sum(1)
        need_u = self.use_pair or self.use_triple or self.use_gate
        if need_u:
            u = torch.einsum('bpd,pdr->bpr', b, self.proj)
            p2 = u[:, self.pairs[:, 0]] * u[:, self.pairs[:, 1]]                 # [B,91,R]
            out['p2'] = p2
        if self.use_pair:
            out['pair'] = (p2 * self.a2).sum(-1)
            f = f + out['pair'].sum(1)
        if self.use_triple:
            p3 = u[:, self.triples[:, 0]] * u[:, self.triples[:, 1]] * u[:, self.triples[:, 2]]
            out['triple'] = (p3 * self.a3).sum(-1)
            f = f + out['triple'].sum(1)
        if self.use_gate:
            g = self.gate(b)
            out['g'] = g
            out['ctx'] = (p2 * g).sum(-1).sum(1)
            f = f + out['ctx']
        out['f'] = f
        return out if parts else f


def overlap_ratio(o, ridge=1e-2):
    """게이트 항이 하위 차수(기저 = 1차, 2차 곱) 공간에 겹치는 비율 ‖P h‖² / ‖h‖² (배치 위 ridge 투영, 설계 행렬은 detach)"""
    h = o['ctx'] - o['ctx'].mean()
    A = torch.cat([o['b'].flatten(1), o['p2'].flatten(1)], 1).detach()
    A = A - A.mean(0)
    G = A.T @ A
    lam = ridge * G.diagonal().mean().clamp_min(1e-8)
    coef = torch.linalg.solve(G + lam * torch.eye(len(G), device=G.device, dtype=G.dtype), A.T @ h)
    fit = A @ coef
    return (fit ** 2).sum() / ((h ** 2).sum() + 1e-12)


def penalty(model, o, lam):
    """λ : dict(s=곡률, o2=2차, o3=3차, c=게이트 크기, o=직교화). 함수 단위 L2 (배치 평균), 고차일수록 강하게는 호출 쪽에서 지정"""
    pen = o['f'].new_zeros(())
    sp = model.basis.sp_idx
    if lam.get('s', 0) and sp:
        nb = model.basis.knots.shape[1] - 4
        w = model.main[sp, :nb]
        pen = pen + lam['s'] * (w[:, 2:] - 2 * w[:, 1:-1] + w[:, :-2]).pow(2).sum()
        if model.use_pair or model.use_triple or model.use_gate:
            v = model.proj[sp, :nb]
            pen = pen + lam['s'] * (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]).pow(2).sum()
    if 'pair' in o and lam.get('o2', 0):
        pen = pen + lam['o2'] * o['pair'].pow(2).sum(1).mean()
    if 'triple' in o and lam.get('o3', 0):
        pen = pen + lam['o3'] * o['triple'].pow(2).sum(1).mean()
    if 'ctx' in o:
        if lam.get('c', 0):
            pen = pen + lam['c'] * o['ctx'].pow(2).mean()
        if lam.get('o', 0):
            pen = pen + lam['o'] * overlap_ratio(o)
    return pen


# ---------------------------------------------------------------------------
# 학습 · 추론
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, X, M, size=16384, parts=False):
    """X, M 은 어느 장치든 됨 (조각마다 모델 장치로 이동). 반환 numpy (표준화 타깃 단위)"""
    model.eval()
    dev = next(model.parameters()).device
    fs, ps = [], {'main': [], 'pair': [], 'triple': [], 'ctx': []}
    for i in range(0, len(X), size):
        o = model(X[i:i + size].to(dev), M[i:i + size].to(dev), parts=True)
        fs.append(o['f'].double().cpu())
        if parts:
            ps['main'].append(o['main'].sum(1).double().cpu())
            for k in ('pair', 'triple'):
                if k in o:
                    ps[k].append(o[k].sum(1).double().cpu())
            if 'ctx' in o:
                ps['ctx'].append(o['ctx'].double().cpu())
    f = torch.cat(fs).numpy()
    if not parts:
        return f
    return f, {k: torch.cat(v).numpy() for k, v in ps.items() if v}


def fit(model, tr, es, lam, dev, params=None, lr=1e-3, wd=1e-4, epochs=30, patience=4, batch=1024, seed=42, clip=5.0,
        log=print, tag=''):
    """tr, es : (X, M, y_std) 텐서 (이미 dev 위). 손실 = MSE(표준화 y) + 페널티. holdout MSE 기준 early stopping (최적 가중치 복원)"""
    model.to(dev)
    params = list(params) if params is not None else [q for q in model.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    gen = torch.Generator().manual_seed(seed)
    Xtr, Mtr, ytr = tr
    n = len(Xtr)
    best, best_state, bad, hist = float('inf'), None, 0, []
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(n, generator=gen).to(dev)
        tot, cnt = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            o = model(Xtr[idx], Mtr[idx], parts=True)
            mse = (o['f'] - ytr[idx]).pow(2).mean()
            loss = mse + penalty(model, o, lam)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            tot += float(mse.detach()) * len(idx)
            cnt += len(idx)
        sync(dev)
        es_mse = float(np.mean((predict(model, es[0], es[1]) - es[2].double().cpu().numpy()) ** 2))
        dt = time.time() - t0
        hist.append({'tag': tag, 'epoch': ep + 1, 'train_mse_std': tot / cnt, 'holdout_mse_std': es_mse, 'sec': dt, 'peak_gb': peak_mem_gb(dev)})
        log(f'  {tag} ep {ep + 1:2d} train {tot / cnt:.5f} holdout {es_mse:.5f} ({dt:.1f}s)')
        if es_mse < best - 1e-6:
            best, best_state, bad = es_mse, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return best, hist


def n_params(model):
    """실제로 쓰는 파라미터 수 (꺼진 항 제외)"""
    n = model.bias.numel() + model.main.numel()
    if model.use_pair or model.use_triple or model.use_gate:
        n += model.proj.numel()
    if model.use_pair:
        n += model.a2.numel()
    if model.use_triple:
        n += model.a3.numel()
    if model.use_gate:
        n += sum(q.numel() for q in model.gate_params())
    return int(n)


# ---------------------------------------------------------------------------
# 효과 분석 : 조건부 기울기 · 유한차분 상호작용 · 지원 영역
# ---------------------------------------------------------------------------
def grad_q(model, X, M, sign=-1.0, size=8192):
    """w_j = ∂q̂/∂z_j (q̂ = sign·f, 표준화 입력 z 단위). 반환 numpy [n,p]"""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(X), size):
        x = X[i:i + size].to(dev).clone().requires_grad_(True)
        f = model(x, M[i:i + size].to(dev))
        g, = torch.autograd.grad((sign * f).sum(), x)
        out.append(g.detach().double().cpu())
    return torch.cat(out).numpy()


class Support:
    """학습 표본 kNN 거리로 국소 지원 영역 판정. 수치 변수 좌표(z)만 사용, 임계값 = 참조 내부 최근접 거리의 q 분위"""

    def __init__(self, Z_ref, dev, q=0.99, n_ref=20000, seed=42):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(Z_ref), generator=g)[:n_ref]
        self.ref = Z_ref[idx].float().to(dev)
        half = len(self.ref) // 2
        d = self.nn_dist(self.ref[:half], self.ref[half:])
        self.thr = float(torch.quantile(d, q))

    @torch.no_grad()
    def nn_dist(self, Z, ref=None, chunk=4096):
        ref = self.ref if ref is None else ref
        out = []
        for i in range(0, len(Z), chunk):
            out.append(torch.cdist(Z[i:i + chunk].to(ref.device).float(), ref).min(1).values)
        return torch.cat(out)

    def inside(self, Z):
        return (self.nn_dist(Z) <= self.thr).cpu().numpy()


@torch.no_grad()
def interactions(model, X, M, pairs, delta=0.5, support=None, num_idx=None, sign=-1.0):
    """I_jk = q(x+δe_j+δe_k) − q(x+δe_j) − q(x+δe_k) + q(x) (z 단위 δ). 네 평가점이 모두 지원 영역 안인 투구만 집계.
    반환 : 쌍별 dict(mean |I|, mean I, 지원 영역 비율)"""
    dev = next(model.parameters()).device
    X, M = X.to(dev), M.to(dev)
    num_idx = num_idx if num_idx is not None else list(range(X.shape[1]))
    f0 = sign * predict(model, X, M)
    ok0 = support.inside(X[:, num_idx]) if support else np.ones(len(X), bool)
    single, okj = {}, {}
    for j in sorted({a for pr in pairs for a in pr}):
        Xj = X.clone(); Xj[:, j] += delta
        single[j] = sign * predict(model, Xj, M)
        okj[j] = support.inside(Xj[:, num_idx]) if support else np.ones(len(X), bool)
    rows = []
    for j, k in pairs:
        Xjk = X.clone(); Xjk[:, j] += delta; Xjk[:, k] += delta
        I = sign * predict(model, Xjk, M) - single[j] - single[k] + f0
        ok = ok0 & okj[j] & okj[k] & (support.inside(Xjk[:, num_idx]) if support else True)
        rows.append({'j': j, 'k': k, 'support_share': float(ok.mean()), 'mean_abs_I': float(np.abs(I[ok]).mean()) if ok.any() else np.nan,
                     'mean_I': float(I[ok].mean()) if ok.any() else np.nan, 'sd_I': float(I[ok].std()) if ok.any() else np.nan})
    return rows
