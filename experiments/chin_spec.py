"""
CHIN v2 · v3 사양 충실 구현 라이브러리 (실험용, 운영 미사용). 기존 chin_v2.py · chin_v3.py 는 지난 결과 재현용으로 그대로 둔다.

사양 : docs/proposals/CHIN_v2_구위모델_개발제안서_261210.md · CHIN_v3_구위모델_개발제안서_261212.md (+ 논문 초안 PDF)
사양 추적표 : outputs/chin_spec/spec_trace.csv (항목 ID 를 주석에 [V3-xx] · [V2-xx] · [I-xx] 로 표시)

구성
  Basis        : 중심화 B-spline (기저 수 가변) · Fourier K 차 · 범주 대비 · 결측 표시 [V2-01]
  Rules        : 평활/hard 국소 규칙, 결측 분기, 곱측도 정확 정제, 차수별 성분 e_k, 4차 전용 [V3-11·13·16·17, I-08]
  CHINS        : E02 전역 ANOVA (조합별 rank 마스크 [V3-07]) + 규칙 + 헤드 1 (MSE) / 2 (ZIB, 상수 κ) / 3 (ZIB, 입력 의존 κ) [V3-21·22]
                 + TabM 식 공유 앙상블 (rank-one modulation, 멤버별 계수, 멤버 손실 평균) [V2-07, V3-50]
                 + v2 맥락 게이트 (item / reference / 대조군) + 고정 Q 기준 표본 위 정확 투영 잔차화 [V2-02·04·05·06·09]
  손실          : ZIB · 계층적 그룹 순위 [V3-25~29, I-04] · OOF 증류 [V3-32] · 상호작용 증류 [V3-34, I-07]
                 · 함수 L2(Q) norm 수축 Σ ω_|T| ‖F_T‖ [V3-37] · Ω_smooth [V3-38, I-06]
  Stage B      : 기저 고정 sparse group ridge (MSE) / 계수만 재적합 (ZIB, 고정 κ) [V3-35]
"""
import copy
import math
import time
from itertools import combinations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import chin_v2 as cv
import chin_v3 as c3
from chin_v2 import CAT, CIRC, SPLINE, peak_mem_gb, pick_device, sync  # noqa: F401

LIN, CIRK, CATK = c3.LIN, c3.CIRK, c3.CATK


# ---------------------------------------------------------------------------
# 기저 [V2-01] : 기저 수·Fourier 차수 가변. n_spline=7, K=2 이면 chin_v2.BasisBank 와 같다
# ---------------------------------------------------------------------------
class Basis(nn.Module):
    """chin_v2.BasisBank 와 같은 고정 기저이되 spline 기저 수 n_spline · Fourier 차수 K 를 바꿀 수 있다.
    n_spline=7, K=2 이면 BasisBank 와 수치가 같다 (단위 점검). d = max(n_spline+1, 2K+1, 2)"""

    def __init__(self, X, M, kinds, circ_ms=None, n_spline=7, fourier_k=2, ref_rows=200_000, seed=42):
        super().__init__()
        self.K, self.nb = fourier_k, n_spline
        d = max(n_spline + 1, 2 * fourier_k + 1, 2)
        self.kinds, self.d, self.p = list(kinds), d, len(kinds)
        self.sp_idx = [j for j, k in enumerate(kinds) if k == SPLINE]
        self.ci_idx = [j for j, k in enumerate(kinds) if k == CIRC]
        self.ca_idx = [j for j, k in enumerate(kinds) if k == CAT]
        circ_ms = circ_ms or {}
        g = np.random.default_rng(seed)
        idx = torch.from_numpy(g.choice(len(X), min(len(X), ref_rows), replace=False))
        Xr, Mr = X[idx], M[idx]
        n_inner = n_spline - 4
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
        self.register_buffer('used', torch.ones(self.p, d))
        with torch.no_grad():
            raw = self.raw(Xr.float(), Mr.float())
            mu, col_sd = raw.mean(0), raw.std(0)
            used = (col_sd > 1e-8).float()
            miss_col = torch.zeros(self.p, d, dtype=torch.bool)
            for j in self.sp_idx:
                miss_col[j, n_spline] = True
            for j in self.ci_idx:
                miss_col[j, 2 * fourier_k] = True
            for j in self.ca_idx:
                miss_col[j, 1] = True
            val = used * (~miss_col).float()
            blk = torch.sqrt((col_sd ** 2 * val).sum(1) / val.sum(1).clamp_min(1))
            blk = torch.where(blk > 1e-8, blk, torch.ones_like(blk))
            sd = torch.where(miss_col, torch.ones_like(col_sd), blk[:, None].expand_as(col_sd))
            self.mu.copy_(mu); self.sd.copy_(sd); self.used.copy_(used)

    def raw(self, X, M):
        B = X.shape[0]
        out = X.new_zeros(B, self.p, self.d)
        if self.sp_idx:
            xs, ms = X[:, self.sp_idx], M[:, self.sp_idx]
            bs = cv.bspline3(xs, self.knots) * (1 - ms)[..., None]
            nb = bs.shape[-1]
            out[:, self.sp_idx, :nb] = bs
            out[:, self.sp_idx, nb] = ms
        if self.ci_idx:
            a = (X[:, self.ci_idx] * self.circ_std + self.circ_mean) * (math.pi / 180)
            m = M[:, self.ci_idx]
            f = torch.stack([g(k * a) for k in range(1, self.K + 1) for g in (torch.sin, torch.cos)], -1) * (1 - m)[..., None]
            out[:, self.ci_idx, :2 * self.K] = f
            out[:, self.ci_idx, 2 * self.K] = m
        if self.ca_idx:
            out[:, self.ca_idx, 0] = X[:, self.ca_idx] * (1 - M[:, self.ca_idx])
            out[:, self.ca_idx, 1] = M[:, self.ca_idx]
        return out

    def forward(self, X, M):
        return (self.raw(X, M) - self.mu) / self.sd * self.used


def make_basis(X, M, kinds, circ_ms, n_spline=7, fourier_k=2, seed=42):
    return Basis(X, M, kinds, circ_ms=circ_ms, n_spline=n_spline, fourier_k=fourier_k, seed=seed)


# ---------------------------------------------------------------------------
# 국소 규칙 [V3-11·13·16·17, I-08]
# ---------------------------------------------------------------------------
class Rules(nn.Module):
    """rules : list of list[(feat, kind, lo, hi, miss_in)]. miss_in = 1 이면 그 변수 결측이 이 가지에 속함 (트리의 결측 방향).
    mode : soft (sigmoid 곱) · hard (지시함수) · high (정제 후 4차 이상 성분만). tau : z 단위 (회전축은 tau·sd 도)"""

    def __init__(self, rules, X_ref, M_ref, circ_ms=None, tau=0.2, d_max=5, mode='soft'):
        super().__init__()
        R = len(rules)
        self.rules = [list(r) for r in rules]
        self.tau, self.R, self.D, self.mode = float(tau), R, d_max, mode
        z = lambda *s: torch.zeros(*s)
        feat, kind = torch.zeros(R, d_max, dtype=torch.long), torch.zeros(R, d_max, dtype=torch.long)
        lo, hi, has_lo, has_hi, valid, miss_in = z(R, d_max), z(R, d_max), z(R, d_max), z(R, d_max), z(R, d_max), z(R, d_max)
        cmean, cstd = z(R, d_max), torch.ones(R, d_max)
        circ_ms = circ_ms or {}
        for r, rule in enumerate(rules):
            assert len(rule) <= d_max
            for s, it in enumerate(rule):
                j, k, a, b = it[:4]
                mi = float(it[4]) if len(it) > 4 else 0.0
                feat[r, s], kind[r, s], valid[r, s], miss_in[r, s] = j, k, 1.0, mi
                if k == CIRK:
                    cmean[r, s], cstd[r, s] = circ_ms[j]
                    lo[r, s] = 0.0 if a is None else a
                    hi[r, s] = 360.0 if b is None else b
                    has_lo[r, s], has_hi[r, s] = 1.0, 1.0
                else:
                    lo[r, s] = 0.0 if a is None else a
                    hi[r, s] = 0.0 if b is None else b
                    has_lo[r, s], has_hi[r, s] = float(a is not None), float(b is not None)
        for name, t in dict(feat=feat, kind=kind, lo=lo, hi=hi, has_lo=has_lo, has_hi=has_hi, valid=valid, miss_in=miss_in,
                            cmean=cmean, cstd=cstd).items():
            self.register_buffer(name, t)
        self.register_buffer('fac_mean', torch.ones(R, d_max))
        self.register_buffer('psi_mean', torch.zeros(R))
        with torch.no_grad():
            a = self.factors(X_ref.float(), M_ref.float())
            self.fac_mean.copy_(a.mean(0))                    # μ_mj = E_Qj[a_mj] (주변분포 = 학습 표본) [V3-16]
            self.psi_mean.copy_(self._psi(a).mean(0))

    def factors(self, X, M):
        x, m = X[:, self.feat], M[:, self.feat]
        if self.mode == 'hard':
            a_lin = torch.where(self.has_lo > 0, (x > self.lo).to(x.dtype), torch.ones_like(x)) * \
                torch.where(self.has_hi > 0, (x <= self.hi).to(x.dtype), torch.ones_like(x))
            deg = torch.remainder(x * self.cstd + self.cmean, 360.0)
            a_circ = ((deg >= self.lo) & (deg < self.hi)).to(x.dtype)
        else:
            t, sig = self.tau, torch.sigmoid
            a_lin = torch.where(self.has_lo > 0, sig((x - self.lo) / t), torch.ones_like(x)) * \
                torch.where(self.has_hi > 0, sig((self.hi - x) / t), torch.ones_like(x))
            deg = x * self.cstd + self.cmean
            td = t * self.cstd
            a_circ = sum(sig((deg + 360.0 * k - self.lo) / td) * sig((self.hi - deg - 360.0 * k) / td) for k in (-1, 0, 1))
        a_cat = (((x > self.lo) | (self.has_lo == 0)) & ((x <= self.hi) | (self.has_hi == 0))).to(x.dtype)
        a = torch.where(self.kind == LIN, a_lin, torch.where(self.kind == CIRK, a_circ, a_cat))
        a = a * (1 - m) + self.miss_in * m                       # 결측 분기 [V3-11]
        return torch.where(self.valid > 0, a, torch.ones_like(a))

    def order_terms(self, a):
        """정확 정제의 차수별 합 e_k [B,R,D+1] : Π_j (μ_j + ã_j z) 의 계수 (빈 칸 μ=1, ã=0) [V3-16]"""
        mu = torch.where(self.valid > 0, self.fac_mean, torch.ones_like(self.fac_mean))
        at = torch.where(self.valid > 0, a - self.fac_mean, torch.zeros_like(a))
        e = torch.zeros(*a.shape[:2], self.D + 1, dtype=a.dtype, device=a.device)
        e[..., 0] = 1.0
        for j in range(self.D):
            prev = e.clone()
            e = prev * mu[None, :, j, None]
            e[..., 1:] = e[..., 1:] + prev[..., :-1] * at[:, :, j, None]
        return e

    def _psi(self, a):
        if self.mode == 'high':
            return self.order_terms(a)[..., 4:].sum(-1)
        return a.prod(-1)

    def forward(self, X, M):
        return self._psi(self.factors(X, M)) - self.psi_mean

    def order(self):
        return self.valid.sum(1).long()


def rule_components(rules, a):
    """규칙별 정확 정제 성분을 부분집합 T 별로. 반환 (comp [B, n_comp], rule_of [n_comp], subsets list). 빈 집합 제외 [V3-16·37]"""
    if not hasattr(rules, '_comp_idx'):
        rr, sel, subs = [], [], []
        for r in range(rules.R):
            d = int(rules.valid[r].sum())
            fs = [int(rules.feat[r, s]) for s in range(d)]
            for k in range(4 if rules.mode == 'high' else 1, d + 1):
                for sub in combinations(range(d), k):
                    m = torch.zeros(rules.D, dtype=torch.bool)
                    m[list(sub)] = True
                    rr.append(r); sel.append(m); subs.append(tuple(sorted(fs[s] for s in sub)))
        rules._comp_idx = (torch.tensor(rr, dtype=torch.long), torch.stack(sel) if sel else torch.zeros(0, rules.D, dtype=torch.bool), subs)
    rr, sel, subs = rules._comp_idx
    rr, sel = rr.to(a.device), sel.to(a.device)
    mu = torch.where(rules.valid > 0, rules.fac_mean, torch.ones_like(rules.fac_mean))
    at = torch.where(rules.valid > 0, a - rules.fac_mean, torch.zeros_like(a))
    A = at[:, rr]                                                # [B,n_comp,D]
    Mu = mu[rr][None].expand_as(A)
    comp = torch.where(sel[None], A, Mu).prod(-1)
    return comp, rr, subs


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
class CHINS(nn.Module):
    """f[b,m,h] = bias + main + pair + triple + rule (+ ctx).  heads : 1 = MSE (표준화 y), 2 = ZIB (whiff logit, contact logit, 상수 κ),
    3 = ZIB + 입력 의존 κ (세 번째 헤드 = η_κ). members : TabM 식 공유 앙상블 멤버 수.
    rank_mask2/3 : 조합별 rank 마스크 [K,R] (E15). gate : None | 'item' | 'ref' | 'ref_global' | 'ref_random' | 'mlp' (v2)"""

    def __init__(self, basis, heads=1, rank=8, use_pair=True, use_triple=True, rules=None, members=1, gate=None, h=32, gamma=0.5,
                 ref=None, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        self.basis = basis
        p, d = basis.p, basis.d
        self.p, self.d, self.rank, self.heads, self.M = p, d, rank, heads, members
        self.use_pair, self.use_triple = use_pair, use_triple
        self.register_buffer('pairs', torch.tensor(list(combinations(range(p), 2)), dtype=torch.long))
        self.register_buffer('triples', torch.tensor(list(combinations(range(p), 3)), dtype=torch.long))
        self.register_buffer('mask2', torch.ones(len(self.pairs), rank))
        self.register_buffer('mask3', torch.ones(len(self.triples), rank))
        H, Mm = heads, members
        self.bias = nn.Parameter(torch.zeros(Mm, H))
        self.main = nn.Parameter(torch.zeros(Mm, H, p, d))
        self.proj = nn.Parameter(torch.randn(p, d, rank) * 0.1)
        self.a2 = nn.Parameter(torch.randn(Mm, H, len(self.pairs), rank) * 0.01)
        self.a3 = nn.Parameter(torch.randn(Mm, H, len(self.triples), rank) * 0.01)
        if Mm > 1:                                               # rank-one modulation W^(m) = W ⊙ (r s^T) [V2-07]
            self.mod_r = nn.Parameter(1 + 0.1 * torch.randn(Mm, p, d))
            self.mod_s = nn.Parameter(1 + 0.1 * torch.randn(Mm, p, rank))
        else:
            self.mod_r = self.mod_s = None
        self.kappa = nn.Parameter(torch.ones(Mm)) if heads == 2 else None
        self.rules = rules
        self.gamma = nn.Parameter(torch.zeros(Mm, H, rules.R)) if rules is not None else None
        self.gate_kind = gate
        if gate is not None:
            self.gamma_g = gamma
            self.tok_w = nn.Parameter(torch.randn(p, d, h) / math.sqrt(d))
            self.tok_id = nn.Parameter(torch.randn(p, h) * 0.1)
            self.pair_emb = nn.Parameter(torch.randn(len(self.pairs), h) * 0.1)
            gin = h
            self.ref = ref
            if gate in ('ref', 'ref_global', 'ref_random', 'mlp'):
                rd = ref.out_dim
                if gate == 'mlp':                                 # 같은 차원의 MLP 맥락 대조 [V2-06]
                    self.ctx_mlp = nn.Sequential(nn.Linear(p, h), nn.GELU(), nn.Linear(h, rd))
                self.ref_proj = nn.Linear(rd, h)
                gin = 2 * h
            self.gate_mlp = nn.Sequential(nn.LayerNorm(gin), nn.Linear(gin, h), nn.GELU(), nn.Linear(h, Mm * H * rank))
            nn.init.normal_(self.gate_mlp[-1].weight, std=1e-3)
            nn.init.zeros_(self.gate_mlp[-1].bias)
            self.proj_res = None                                  # FixedProjection (잔차화), 학습 루프가 주기적으로 갱신

    # ---- 구성 요소
    def u(self, b):
        if self.mod_r is None:
            return torch.einsum('bpd,pdr->bpr', b, self.proj)[:, None]          # [B,1,p,R]
        return torch.einsum('bpd,mpd,pdr,mpr->bmpr', b, self.mod_r, self.proj, self.mod_s)

    def gate(self, b, X, M, row_id=None):
        e = torch.einsum('bpd,pdh->bph', b, self.tok_w) + self.tok_id
        c = e.sum(1, keepdim=True) - e[:, self.pairs[:, 0]] - e[:, self.pairs[:, 1]] + self.pair_emb     # [B,91,h] (x_j,x_k 제외)
        if self.gate_kind in ('ref', 'ref_global', 'ref_random'):
            s, shrink = self.ref.summary(X, M, mode=self.gate_kind, row_id=row_id)                  # [B,91,rd], [B,91]
            c = torch.cat([c, self.ref_proj(s)], -1)
        elif self.gate_kind == 'mlp':
            Xm = X[:, None, :].expand(-1, len(self.pairs), -1).clone()
            Xm[:, torch.arange(len(self.pairs)), self.pairs[:, 0]] = 0
            Xm[:, torch.arange(len(self.pairs)), self.pairs[:, 1]] = 0
            c = torch.cat([c, self.ref_proj(self.ctx_mlp(Xm))], -1)
            shrink = None
        else:
            shrink = None
        g = self.gamma_g * torch.tanh(self.gate_mlp(c)).view(len(X), len(self.pairs), self.M, self.heads, self.rank)
        if shrink is not None:                                    # 이웃이 적거나 멀면 게이트 약화 [V2-04]
            g = g * shrink[:, :, None, None, None]
        return g.permute(0, 2, 3, 1, 4)                           # [B,M,H,91,R]

    def forward(self, X, M, parts=False, row_id=None):
        b = self.basis(X, M)
        main = torch.einsum('bpd,mhpd->bmhp', b, self.main)
        f = self.bias + main.sum(-1)
        out = {'b': b, 'main': main}
        need_u = self.use_pair or self.use_triple or self.gate_kind is not None
        if need_u:
            u = self.u(b)                                         # [B,M',p,R]
            p2 = u[:, :, self.pairs[:, 0]] * u[:, :, self.pairs[:, 1]] * self.mask2
            out['p2'] = p2
        if self.use_pair:
            out['pair'] = torch.einsum('bmkr,mhkr->bmhk', p2.expand(-1, self.M, -1, -1), self.a2)
            f = f + out['pair'].sum(-1)
        if self.use_triple:
            p3 = u[:, :, self.triples[:, 0]] * u[:, :, self.triples[:, 1]] * u[:, :, self.triples[:, 2]] * self.mask3
            out['triple'] = torch.einsum('bmkr,mhkr->bmhk', p3.expand(-1, self.M, -1, -1), self.a3)
            f = f + out['triple'].sum(-1)
        if self.rules is not None:
            psi = self.rules(X, M)
            out['psi'] = psi
            out['rule'] = torch.einsum('bq,mhq->bmh', psi, self.gamma)
            f = f + out['rule']
        if self.gate_kind is not None:
            g = self.gate(b, X, M, row_id)
            raw = (p2[:, :, None] * g).sum(-1).sum(-1)              # [B,M,H] 잔차화 전 맥락 항
            out['ctx_raw'] = raw
            ctx = raw - self.proj_res(b) if self.proj_res is not None else raw
            out['ctx'] = ctx
            f = f + ctx
        out['f'] = f
        return out if parts else f

    def coef_params(self):
        """Stage B 에서 다시 적합하는 계수 (기저 Φ = 기저·투영·규칙·modulation 은 고정)"""
        ps = [self.bias, self.main, self.a2, self.a3]
        if self.gamma is not None:
            ps.append(self.gamma)
        return ps


def n_params(model):
    n = 0
    for name, q in model.named_parameters():
        if name.startswith('a2') and not model.use_pair:
            continue
        if name.startswith('a3') and not model.use_triple:
            continue
        if name == 'a2':
            n += int(model.mask2.sum()) * model.M * model.heads
        elif name == 'a3':
            n += int(model.mask3.sum()) * model.M * model.heads
        else:
            n += q.numel()
    return int(n)


# ---------------------------------------------------------------------------
# v2 참조 분포 [V2-04·05·06]
# ---------------------------------------------------------------------------
class Reference(nn.Module):
    """고정 프로토타입 D0 (학습 구간 무작위 N0 구, 라벨 미사용). 쌍 (j,k) 마스크 거리 d_-jk 로 K 이웃 soft 커널 가중.
    요약 = [μ, diag(C)^½, vech(Corr_ε(C)), d_K, N_eff] (회전축은 sin/cos 공간, 상관은 수축). 자기 자신 제외 (row_id).
    mode : ref (실제 국소) · ref_global (전체 프로토타입 균등 가중 = 고정 전역 요약) · ref_random (무작위 K 이웃, 입력 해시로 결정적)"""

    def __init__(self, X_proto, M_proto, proto_rows, pairs, circ_idx, circ_ms, K=64, tau=None, shrink=0.1, eps=1e-3,
                 support_thr=None, n_eff_min=8.0, hard=False, chunk=256):
        super().__init__()
        self.hard, self.chunk = hard, chunk
        Z = self._embed(X_proto, M_proto, circ_idx, circ_ms)
        self.circ_idx, self.circ_ms = circ_idx, circ_ms
        self.register_buffer('Z', Z)                              # [N0, q]
        self.register_buffer('proto_rows', torch.as_tensor(proto_rows, dtype=torch.long))
        self.register_buffer('pairs', pairs.clone())
        q = Z.shape[1]
        self.q, self.K, self.shrink, self.eps, self.n_eff_min = q, min(K, len(Z)), shrink, eps, n_eff_min
        # 변수 j → 임베딩 열 (회전축은 sin·cos 두 열)
        p = X_proto.shape[1]
        cols = []
        for j in range(p):
            cols.append([j] if j != circ_idx else [j, p])
        self.cols = cols
        cm = torch.zeros(len(pairs), q)
        for i, (j, k) in enumerate(pairs.tolist()):
            for c in cols[j] + cols[k]:
                cm[i, c] = 1.0
        self.register_buffer('pair_cols', cm)                    # [91,q] 1 = 제외 열
        with torch.no_grad():
            d2 = torch.cdist(Z[:2048], Z) ** 2
            self.tau = float(tau) if tau else float(torch.quantile(d2[d2 > 0], 0.05))
        self.support_thr = support_thr
        iu = torch.triu_indices(q, q, 1)
        self.register_buffer('iu', iu)
        self.out_dim = 2 * q + iu.shape[1] + 2

    @staticmethod
    def _embed(X, M, circ_idx, circ_ms):
        Xc = X.clone() * (1 - M)
        mu, sd = circ_ms[circ_idx]
        a = (X[:, circ_idx] * sd + mu) * (math.pi / 180)
        Xc[:, circ_idx] = torch.sin(a) * (1 - M[:, circ_idx])
        return torch.cat([Xc, (torch.cos(a) * (1 - M[:, circ_idx]))[:, None]], 1)

    @torch.no_grad()
    def summary(self, X, M, mode='ref', row_id=None):
        """참조 요약은 학습 파라미터가 없다 (입력만의 함수) → 기울기 없이 조각별로 계산"""
        outs = [self._summary(X[i:i + self.chunk], M[i:i + self.chunk], mode, None if row_id is None else row_id[i:i + self.chunk])
                for i in range(0, len(X), self.chunk)]
        return torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])

    def _summary(self, X, M, mode='ref', row_id=None):
        Zq = self._embed(X, M, self.circ_idx, self.circ_ms)        # [B,q]
        B, P = len(Zq), len(self.pairs)
        diff2 = (Zq[:, None, :] - self.Z[None]) ** 2                # [B,N0,q]
        full = diff2.sum(-1)                                       # [B,N0]
        excl = torch.einsum('bnq,kq->bkn', diff2, self.pair_cols)  # [B,91,N0]
        d2 = (full[:, None, :] - excl).clamp_min(0)                # 쌍별 마스크 거리 (x_j,x_k 제외) [V2-04]
        if row_id is not None:                                     # 학습 시 자기 자신 제외
            selfm = (row_id[:, None] == self.proto_rows[None]).float()     # [B,N0]
            d2 = d2 + selfm[:, None, :] * 1e6
        if mode == 'ref_global':
            w = torch.full_like(d2, 1.0 / d2.shape[-1])
            idx = None
            dk = d2.mean(-1, keepdim=True).sqrt()
        else:
            if mode == 'ref_random':
                h = (Zq * 1000).round().sum(1).long().abs()         # 입력 해시 → 결정적 무작위 이웃
                gen_idx = (h[:, None] * 7919 + torch.arange(self.K, device=Zq.device)[None] * 104729) % len(self.Z)
                idx = gen_idx[:, None, :].expand(-1, P, -1)
                dsel = torch.gather(d2, 2, idx)
            else:
                dsel, idx = torch.topk(d2, self.K, dim=-1, largest=False)
            w = torch.full_like(dsel, 1.0 / dsel.shape[-1]) if self.hard else torch.softmax(-dsel / self.tau, -1)   # hard KNN = 민감도 [V2-05]
            dk = dsel.max(-1, keepdim=True).values.sqrt()
        Zn = self.Z[idx] if idx is not None else self.Z[None, None].expand(B, P, -1, -1)
        keep = 1 - self.pair_cols                                  # [91,q]
        mu = (w[..., None] * Zn).sum(-2) * keep                    # [B,91,q]
        dz = (Zn - mu[..., None, :]) * keep[None, :, None, :]
        C = torch.einsum('bpk,bpkq,bpkr->bpqr', w, dz, dz)        # [B,91,q,q]
        var = C.diagonal(dim1=-2, dim2=-1)
        sd = (var + self.eps).sqrt()
        corr = C / (sd[..., :, None] * sd[..., None, :])
        corr = (1 - self.shrink) * corr                            # 단위행렬 쪽 수축 (비대각만 사용)
        vech = corr[..., self.iu[0], self.iu[1]] * keep[:, self.iu[0]] * keep[:, self.iu[1]]
        n_eff = 1.0 / (w ** 2).sum(-1)
        s = torch.cat([mu, sd * keep, vech, dk, n_eff[..., None] / self.K], -1)
        shrink = (n_eff / self.n_eff_min).clamp(max=1.0)
        if self.support_thr is not None:                          # 먼 이웃 → 게이트 약화
            d1 = (dsel.min(-1).values if mode != 'ref_global' else d2.min(-1).values).sqrt()
            shrink = shrink * torch.sigmoid((self.support_thr - d1) / (0.1 * self.support_thr))
        return s, shrink


# ---------------------------------------------------------------------------
# v2 게이트 잔차화 : 고정 Q 기준 표본 위 하위 차수 공간 정확 투영 (블록 Gauss–Seidel backfitting) [V2-09]
# ---------------------------------------------------------------------------
class FixedProjection(nn.Module):
    """P_≤k^Q : 기저 b 의 중심화 텐서곱 공간 (상수 + 주효과 + 2차 텐서곱 (+ 3차 텐서곱)) 위 L2(Q) 투영.
    fit(b_ref, h_ref) : 기준 표본 위 블록 backfitting 으로 계수 c_T 를 수렴까지. forward(b) = Σ_T Φ_T(b) c_T [B,M,H]"""

    def __init__(self, p, d, order, out_shape, used):
        super().__init__()
        self.p, self.d, self.order, self.out_shape = p, d, order, out_shape
        self.register_buffer('pairs', torch.tensor(list(combinations(range(p), 2)), dtype=torch.long))
        self.register_buffer('triples', torch.tensor(list(combinations(range(p), 3)), dtype=torch.long))
        n_out = int(np.prod(out_shape))
        self.register_buffer('c0', torch.zeros(n_out))
        self.register_buffer('c1', torch.zeros(p, d, n_out))
        self.register_buffer('c2', torch.zeros(len(self.pairs), d, d, n_out))
        self.register_buffer('c3', torch.zeros(len(self.triples) if order >= 3 else 0, d, d, d, n_out))
        self.register_buffer('used', used.clone())
        self.info = {}

    def _blocks(self):
        yield ('c1', None)
        for i in range(len(self.pairs)):
            yield ('c2', i)
        if self.order >= 3:
            for i in range(len(self.triples)):
                yield ('c3', i)

    def _phi(self, b, kind, i):
        if kind == 'c1':
            return b.flatten(1)                                    # [N, p*d]
        if kind == 'c2':
            j, k = self.pairs[i]
            return (b[:, j, :, None] * b[:, k, None, :]).flatten(1)
        j, k, l = self.triples[i]
        return (b[:, j, :, None, None] * b[:, k, None, :, None] * b[:, l, None, None, :]).flatten(1)

    def dim(self):
        return 1 + self.p * self.d + len(self.pairs) * self.d ** 2 + (len(self.triples) * self.d ** 3 if self.order >= 3 else 0)

    @torch.no_grad()
    def fit(self, b_ref, h_ref, max_sweeps=60, tol=1e-7, ridge=1e-8, direct_max=8000):
        """b_ref [N,p,d] (Q 표본 기저), h_ref [N, n_out].
        차원 ≤ direct_max : 전체 설계 한 번에 정확 최소제곱 (블록이 서로 겹쳐 Gauss–Seidel 수렴이 느리므로).
        그 외 : 블록 backfitting, 수렴 기준 sweep 간 적합값 변화 / ‖h‖ < tol"""
        b_ref, h = b_ref.double(), h_ref.double()
        N = len(h)
        c0 = h.mean(0)
        r = h - c0
        cache = {}
        coefs = {}
        hn = float(h.norm()) + 1e-12
        sweeps, delta = 0, float('inf')
        if self.dim() <= direct_max:
            blocks = list(self._blocks())
            Phis = [self._phi(b_ref, k, i) for k, i in blocks]
            sizes = [P.shape[1] for P in Phis]
            Phi = torch.cat(Phis, 1)
            keep = Phi.abs().sum(0) > 0
            Pk = Phi[:, keep]
            Pk = Pk - Pk.mean(0)                                   # 상수는 c0 가 담당
            G = Pk.T @ Pk
            G += ridge * (G.diagonal().mean() + 1e-12) * torch.eye(len(G), dtype=G.dtype, device=G.device)
            cf = torch.cholesky_solve(Pk.T @ r, torch.linalg.cholesky(G))
            r = r - Pk @ cf
            full = torch.zeros(Phi.shape[1], cf.shape[1], dtype=cf.dtype, device=cf.device)
            full[keep] = cf
            c0 = c0 - Phi.mean(0) @ full
            off = 0
            for (k, i), sz in zip(blocks, sizes):
                coefs[(k, i)] = full[off:off + sz]; cache[(k, i)] = (torch.ones(sz, dtype=torch.bool), None); off += sz
            sweeps, delta = 0, 0.0
        for sweeps in range(sweeps + 1, (max_sweeps + 1) if not coefs else 1):
            delta = 0.0
            for kind, i in self._blocks():
                key = (kind, i)
                if key not in cache:
                    Phi = self._phi(b_ref, kind, i)
                    keep = Phi.abs().sum(0) > 0
                    Pk = Phi[:, keep]
                    G = Pk.T @ Pk
                    G += ridge * (G.diagonal().mean() + 1e-12) * torch.eye(len(G), dtype=G.dtype, device=G.device)
                    cache[key] = (keep, torch.linalg.cholesky(G))
                keep, L = cache[key]
                Phi = self._phi(b_ref, kind, i)[:, keep]
                old = coefs.get(key)
                fit_old = Phi @ old if old is not None else 0.0
                target = r + fit_old
                new = torch.cholesky_solve(Phi.T @ target, L)
                fit_new = Phi @ new
                r = target - fit_new
                coefs[key] = new
                delta = max(delta, float((fit_new - fit_old).norm()) / hn if old is not None else float(fit_new.norm()) / hn)
            if delta < tol:
                break
        # 계수 저장
        self.c0.copy_(c0.float())
        self.c1.zero_(); self.c2.zero_(); self.c3.zero_()
        for (kind, i), cf in coefs.items():
            keep = cache[(kind, i)][0]
            full = torch.zeros(len(keep), cf.shape[1], dtype=cf.dtype, device=cf.device)
            full[keep] = cf
            if kind == 'c1':
                self.c1.copy_(full.view(self.p, self.d, -1).float())
            elif kind == 'c2':
                self.c2[i] = full.view(self.d, self.d, -1).float()
            else:
                self.c3[i] = full.view(self.d, self.d, self.d, -1).float()
        resid_share = float((r ** 2).sum() / ((h - h.mean(0)) ** 2).sum().clamp_min(1e-30))
        self.info = {'method': 'direct' if self.dim() <= direct_max else 'backfit', 'dim': self.dim(),
                     'sweeps': sweeps, 'last_delta': delta, 'proj_share': 1 - resid_share}
        return self.info

    def forward(self, b):
        out = self.c0 + torch.einsum('bpd,pdo->bo', b, self.c1)
        bj, bk = b[:, self.pairs[:, 0]], b[:, self.pairs[:, 1]]
        out = out + torch.einsum('bkd,bke,kdeo->bo', bj, bk, self.c2)
        if self.order >= 3 and len(self.c3):
            t = self.triples
            out = out + torch.einsum('bkd,bke,bkf,kdefo->bo', b[:, t[:, 0]], b[:, t[:, 1]], b[:, t[:, 2]], self.c3)
        return out.view(len(b), *self.out_shape)


_KR_EIG = {}


class KernelRidgeProjection(nn.Module):
    """E04a 잔차화 (사용자 결정 12/12 : 커널 ridge 투영) [V2-09 의 ridge 투영 선택지].
    공간 = FixedProjection 과 같은 ≤order 텐서곱 공간 (상수 + 주효과 + 2차 (+ 3차) 전체 텐서곱).
    그 특성 내적 = 변수별 커널 k_j = b_j·b_j' 의 기본 대칭다항식 합 K = 1 + e1 + e2 (+ e3) (Newton 항등식).
    fit : Q 기준 표본 위 커널 ridge, ridge 크기는 GCV 로 격자에서 선택 (고유분해는 Q 가 고정이라 한 번만).
    forward(b) = c0 + K(b, Q) α [B, *out_shape]"""

    def __init__(self, p, d, order, out_shape, used, n_ref, lams=None):
        super().__init__()
        assert order in (2, 3)
        self.p, self.d, self.order, self.out_shape = p, d, order, out_shape
        n_out = int(np.prod(out_shape))
        self.register_buffer('bQ', torch.zeros(n_ref, p, d))
        self.register_buffer('alpha', torch.zeros(n_ref, n_out, dtype=torch.float64))
        self.register_buffer('c0', torch.zeros(n_out, dtype=torch.float64))
        self.register_buffer('used', used.clone())
        self.lams = lams if lams is not None else [10.0 ** e for e in np.arange(-8, 1.01, 0.5)]
        self.info = {}

    def kernel(self, b1, b2):
        p1 = p2 = p3 = 0.0
        for j in range(self.p):
            kj = b1[:, j] @ b2[:, j].T
            p1 = p1 + kj
            k2 = kj * kj
            p2 = p2 + k2
            if self.order >= 3:
                p3 = p3 + k2 * kj
        K = 1 + p1 + (p1 * p1 - p2) / 2
        if self.order >= 3:
            K = K + (p1 ** 3 - 3 * p1 * p2 + 2 * p3) / 6
        return K

    @torch.no_grad()
    def fit(self, b_ref, h_ref):
        h = h_ref.double()
        N = len(h)
        bd = b_ref.double().cpu()
        key = (N, self.order, tuple(bd.shape), float(bd.sum()), float((bd * bd).sum()), float(bd[::97].abs().sum()))
        if key not in _KR_EIG:                                         # 같은 기준 표본 → 고유분해 한 번 (모델 간 공유)
            K = self.kernel(bd, bd)
            ev, U = torch.linalg.eigh(K)                                 # fp64 CPU
            del K
            ev = ev.clamp_min(0)
            if len(_KR_EIG) >= 2:
                _KR_EIG.pop(next(iter(_KR_EIG)))
            _KR_EIG[key] = (ev, U, float(ev.mean()))
        self.bQ.copy_(b_ref.to(self.bQ.dtype))
        ev, U, scale = _KR_EIG[key]
        dev_h = h.device
        h = h.cpu()
        c0 = h.mean(0)
        z = U.T @ (h - c0)
        tot = float(((h - c0) ** 2).sum()) + 1e-30
        best = None
        for lam in self.lams:
            nl = lam * scale
            shrink = nl / (ev + nl)                                       # (I − S) 의 고유값
            rss = float(((shrink[:, None] * z) ** 2).sum())
            gcv = N * rss / float(shrink.sum()) ** 2
            if best is None or gcv < best[0]:
                best = (gcv, lam, rss)
        _, lam, rss = best
        alpha = U @ (z / (ev + lam * scale)[:, None])
        self.alpha.copy_(alpha.to(self.alpha.device, self.alpha.dtype))
        self.c0.copy_(c0.to(self.c0.device, self.c0.dtype))
        df = float((ev / (ev + lam * scale)).sum())
        self.info = {'method': 'kernel_ridge', 'lam_rel': lam, 'df': df, 'n_ref': N, 'proj_share': 1 - rss / tot,
                     'lam_at_edge': lam in (self.lams[0], self.lams[-1])}
        return self.info

    def forward(self, b, chunk=2048):
        """fp64 로 계산 (α 가 클 때 상쇄 오차 방지) 후 입력 dtype 으로"""
        outs = []
        bQ = self.bQ.double()
        for i in range(0, len(b), chunk):
            bb = b[i:i + chunk].double()
            outs.append(self.c0.double() + self.kernel(bb, bQ) @ self.alpha.double())
        return torch.cat(outs).to(b.dtype).view(len(b), *self.out_shape)


def make_projection(p, d, order, out_shape, used, n_ref):
    """E04b (≤2차, 정확 투영 · 차원 < 기준 표본) · E04a (≤3차, 커널 ridge 투영 — 사용자 결정 12/12)"""
    if order >= 3:
        return KernelRidgeProjection(p, d, order, out_shape, used, n_ref)
    return FixedProjection(p, d, order, out_shape, used)


def q_sample(X, M, n, seed=42):
    """주변분포 곱 Q 의 표본 : 변수마다 학습 행을 독립으로 다시 뽑는다 (결측 표시도 그 변수와 함께) [V2-09, V3-37]"""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(X), (n, X.shape[1]), generator=g)
    cols = torch.arange(X.shape[1])[None].expand(n, -1)
    return X[idx, cols], M[idx, cols]


@torch.no_grad()
def refit_projection(model, XQ, MQ, chunk=4096):
    """게이트 원 출력 h̃ 를 Q 기준 표본에서 계산해 투영 계수를 다시 적합 (A.2 : 고정 → 최종 모수 변경 후 재적합)"""
    was = model.training
    model.eval()
    pr, model.proj_res = model.proj_res, None
    bs, hs = [], []
    for i in range(0, len(XQ), chunk):
        o = model(XQ[i:i + chunk], MQ[i:i + chunk], parts=True)
        bs.append(o['b']); hs.append(o['ctx_raw'].flatten(1))
    model.proj_res = pr
    info = pr.fit(torch.cat(bs), torch.cat(hs))
    model.train(was)
    return info


@torch.no_grad()
def lower_order_residual(model, XQ2, MQ2, chunk=4096, stability=False):
    """독립 Q 기준 표본에서 잔차화된 맥락 항 h 가 하위 차수 공간에 남긴 비율 ‖P h‖² / ‖h‖² [V2-09].
    stability=True : 투영 불안정도 ‖P_Q h̃ − P_Q2 h̃‖² / ‖h̃ − mean‖² (Q2 위, 고정 표본 투영 vs 독립 표본 투영) 도 반환"""
    model.eval()
    bs, hs, raws, prs = [], [], [], []
    for i in range(0, len(XQ2), chunk):
        o = model(XQ2[i:i + chunk], MQ2[i:i + chunk], parts=True)
        bs.append(o['b']); hs.append(o['ctx'].flatten(1))
        if stability:
            raws.append(o['ctx_raw'].flatten(1)); prs.append((o['ctx_raw'] - o['ctx']).flatten(1))
    b = torch.cat(bs)
    mk = lambda: make_projection(model.p, model.d, model.proj_res.order, model.proj_res.out_shape, model.basis.used, len(XQ2)).to(XQ2.device)
    share = mk().fit(b, torch.cat(hs))['proj_share']
    if not stability:
        return share
    raw, pq = torch.cat(raws).double(), torch.cat(prs).double()
    t2 = mk()
    t2.fit(b, raw)
    pq2 = t2(b).flatten(1).double()
    inst = float(((pq - pq2) ** 2).sum() / ((raw - raw.mean(0)) ** 2).sum().clamp_min(1e-30))
    return share, inst


# ---------------------------------------------------------------------------
# 손실
# ---------------------------------------------------------------------------
def zib_nll(y, logit_zero, mean_logit, kappa, floor=1e-3):
    """κ 는 softplus 전 값 (상수 또는 입력 의존)"""
    return c3.zib_nll(y, logit_zero, mean_logit, kappa, floor)


def member_loss(model, f, y, kind, y_mean, y_std):
    """멤버별 데이터 손실의 평균 (앙상블 평균에만 손실을 주지 않는다) [V2-07]. f [B,M,H]"""
    if kind == 'mse':
        return (f[..., 0] - ((y - y_mean) / y_std)[:, None]).pow(2).mean()
    yy = y[:, None].expand(-1, f.shape[1])
    kap = f[..., 2] if model.heads == 3 else model.kappa[None].expand_as(yy)
    return zib_nll(yy, f[..., 0], f[..., 1], kap).mean()


def ey_members(f, kind, y_mean, y_std):
    """E[y] 멤버별 [B,M]"""
    if kind == 'mse':
        return f[..., 0] * y_std + y_mean
    return torch.sigmoid(-f[..., 0]) * torch.sigmoid(f[..., 1])


def q_score(model, X, M, kind, y_mean, y_std, row_id=None):
    """원점수 q = −E[y] (앙상블 평균) [B]"""
    return -ey_members(model(X, M, row_id=row_id), kind, y_mean, y_std).mean(1)


class GroupRankS:
    """계층적 그룹 순위 손실 [V3-25~29, I-04].
    groups : 학습 구간 투수×구종 그룹 (학습 표본 행 인덱스 rows_g, 구종 t_g, 전체 스윙 W_g / N_swing,g).
    라벨 = 구종별 Beta-Binomial EB 수축 whiff% 의 부호. 가중치 = |2P(r_g > r_h) − 1| (독립 Beta 사후 표본).
    group-aware batch : 고른 그룹의 학습 표본 행 전부로 그룹 평균 원점수를 정확히 계산.
    손실 = α · (같은 구종 쌍) + (1 − α) · (전체 쌍). T = c · sd(그룹 평균 원점수) (기준 모델에서 1회 계산)"""

    def __init__(self, X, M, rows_g, t_g, W, N, dev, kind, y_mean, y_std, alpha=1.0, n_g=32, T=0.1, draws=400, seed=42, cap=128):
        self.kind, self.y_mean, self.y_std, self.dev, self.cap = kind, y_mean, y_std, dev, cap
        self.alpha, self.n_g, self.T = alpha, n_g, T
        G = len(rows_g)
        t_g = np.asarray(t_g)
        W, N = np.asarray(W, float), np.asarray(N, float)
        a_t, b_t = np.zeros(G), np.zeros(G)
        self.eb = {}
        for t in np.unique(t_g):                                  # 구종별 EB (적률법) [V3-25]
            m = t_g == t
            r = W[m] / N[m]
            mu, var = r.mean(), r.var()
            mu = float(np.clip(mu, 1e-3, 1 - 1e-3))                # 구종 전체 whiff 0 또는 1 (소표본) → 사전 모수 양수 유지
            if m.sum() >= 3 and var > 0 and mu * (1 - mu) / var - 1 > 0:
                c = mu * (1 - mu) / var - 1
            else:
                c = 50.0
            a_t[m], b_t[m] = mu * c, (1 - mu) * c
            self.eb[str(t)] = (float(mu * c), float((1 - mu) * c), int(m.sum()))
        self.r_tilde = torch.tensor((W + a_t) / (N + a_t + b_t), dtype=torch.float32, device=dev)
        rng = np.random.default_rng(seed)
        self.draws = torch.tensor(rng.beta(W[:, None] + a_t[:, None], (N - W)[:, None] + b_t[:, None], size=(G, draws)),
                                  dtype=torch.float32, device=dev)
        order = np.concatenate(rows_g)
        counts = np.array([len(r) for r in rows_g])
        self.X, self.M = X[torch.as_tensor(order)].to(dev), M[torch.as_tensor(order)].to(dev)
        self.starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.counts = counts
        self.t_g = t_g
        self.types = [t for t in np.unique(t_g) if (t_g == t).sum() >= 2]
        tw = np.array([(t_g == t).sum() * ((t_g == t).sum() - 1) / 2 for t in self.types], float)
        self.type_p = tw / tw.sum()
        self.rng = np.random.default_rng(seed + 1)
        self.G = G

    def group_rows(self, gs):
        """group-aware batch : 그룹마다 투구 최대 cap 개 (무작위, 그룹 평균의 불편 추정) [V3-29]"""
        rows, cnt = [], []
        for g in gs:
            r = np.arange(self.starts[g], self.starts[g] + self.counts[g])
            if self.cap and len(r) > self.cap:
                r = self.rng.choice(r, self.cap, replace=False)
            rows.append(r); cnt.append(len(r))
        return np.concatenate(rows), np.asarray(cnt)

    def group_means(self, model, gs):
        rows, cnt = self.group_rows(gs)
        seg = torch.as_tensor(np.repeat(np.arange(len(gs)), cnt), device=self.dev)
        ri = torch.as_tensor(rows, device=self.dev)
        q = q_score(model, self.X[ri], self.M[ri], self.kind, self.y_mean, self.y_std)
        return torch.zeros(len(gs), device=self.dev, dtype=q.dtype).index_add_(0, seg, q) / torch.as_tensor(cnt, device=self.dev, dtype=q.dtype)

    @torch.no_grad()
    def score_sd(self, model, n=400):
        """T 기준 : 그룹 평균 원점수의 표준편차 (기준 모델, 그룹 n 개) [V3-27]"""
        was = model.training
        model.eval()
        gs = self.rng.choice(self.G, min(n, self.G), replace=False)
        sd = float(self.group_means(model, gs).std())
        model.train(was)
        return sd

    def _group_loss(self, model, gs):
        S = self.group_means(model, gs)
        gi = torch.as_tensor(gs, device=self.dev)
        iu = torch.triu_indices(len(gs), len(gs), 1, device=self.dev)
        dr = self.draws[gi]
        P = (dr[:, None, :] > dr[None, :, :]).float().mean(-1)
        w = (2 * P - 1).abs()[iu[0], iu[1]]
        s = torch.sign(self.r_tilde[gi][:, None] - self.r_tilde[gi][None, :])[iu[0], iu[1]]
        l = F.softplus(-s * (S[iu[0]] - S[iu[1]]) / self.T)
        return (w * l).sum() / w.sum().clamp_min(1e-6)

    def loss(self, model):
        out = 0.0
        parts = {}
        if self.alpha > 0:
            t = self.types[self.rng.choice(len(self.types), p=self.type_p)]
            cand = np.where(self.t_g == t)[0]
            gs = self.rng.choice(cand, min(self.n_g, len(cand)), replace=False)
            lw = self._group_loss(model, gs)
            out = out + self.alpha * lw
            parts['within'] = lw.detach()
        if self.alpha < 1:
            gs = self.rng.choice(self.G, min(self.n_g, self.G), replace=False)
            la = self._group_loss(model, gs)
            out = out + (1 - self.alpha) * la
            parts['all'] = la.detach()
        return out, parts


class KD:
    """OOF 교사 증류 [V3-32]. 학습 행별 교사 값 (OOF, warm-up 블록은 mask=0). target : 'raw' (원점수 q) · 'parts' (π, μ 각각)"""

    def __init__(self, qT, piT, muT, mask, target, y_std, dev):
        self.target = target
        self.qT = torch.as_tensor(qT, dtype=torch.float32, device=dev)
        self.piT = torch.as_tensor(piT, dtype=torch.float32, device=dev) if piT is not None else None
        self.muT = torch.as_tensor(muT, dtype=torch.float32, device=dev) if muT is not None else None
        self.mask = torch.as_tensor(mask, dtype=torch.float32, device=dev)
        m = np.asarray(mask) > 0
        self.s_q = float(np.var(np.asarray(qT)[m])) + 1e-12      # 스케일 정규화
        self.s_pi = float(np.var(np.asarray(piT)[m])) + 1e-12 if piT is not None else 1.0
        self.s_mu = float(np.var(np.asarray(muT)[m])) + 1e-12 if muT is not None else 1.0

    def loss(self, f, idx, kind, y_mean, y_std):
        w = self.mask[idx]
        if w.sum() == 0:
            return f.sum() * 0
        if self.target == 'raw' or kind == 'mse':
            qS = -ey_members(f, kind, y_mean, y_std)                 # [B,M]
            l = ((qS - self.qT[idx, None]) ** 2).mean(1) / self.s_q
        else:
            pi, mu = torch.sigmoid(f[..., 0]), torch.sigmoid(f[..., 1])
            l = (((pi - self.piT[idx, None]) ** 2) / self.s_pi + ((mu - self.muT[idx, None]) ** 2) / self.s_mu).mean(1)
        return (w * l).sum() / w.sum()


class InteractionKD:
    """상호작용 증류 [V3-34, I-07] : Δ_jk q = q(x+δe_j+δe_k) − q(x+δe_j) − q(x+δe_k) + q(x) 를 교사와 맞춘다.
    rows · pairs · ΔT · w 는 미리 계산 (네 꼭짓점 지지 검사, 교사 간 부호 합의, 국소 표본 수 반영). 매 호출 n 개 표본"""

    def __init__(self, X, M, rows, pj, pk, dT, w, delta, dev, n=512, seed=42, cat_idx=()):
        self.X, self.M = X, M
        self.is_cat = torch.zeros(X.shape[1], dtype=torch.bool, device=dev)
        for j in cat_idx:
            self.is_cat[j] = True
        self.rows = torch.as_tensor(rows, device=dev)
        self.pj, self.pk = torch.as_tensor(pj, device=dev), torch.as_tensor(pk, device=dev)
        self.dT = torch.as_tensor(dT, dtype=torch.float32, device=dev)
        self.w = torch.as_tensor(w, dtype=torch.float32, device=dev)
        self.delta, self.n, self.dev = delta, n, dev
        self.scale = float(np.var(dT)) + 1e-12
        self.gen = torch.Generator(device=dev).manual_seed(seed)

    def loss(self, model, kind, y_mean, y_std):
        i = torch.randint(0, len(self.rows), (self.n,), generator=self.gen, device=self.dev)
        r, j, k = self.rows[i], self.pj[i], self.pk[i]
        x0, m0 = self.X[r], self.M[r]
        ar = torch.arange(self.n, device=self.dev)
        sj = torch.where(self.is_cat[j], 1 - 2 * x0[ar, j], torch.full_like(x0[ar, j], self.delta))   # 범주 = 0/1 대비, 수치 = +δ
        sk = torch.where(self.is_cat[k], 1 - 2 * x0[ar, k], torch.full_like(x0[ar, k], self.delta))
        xj, xk, xjk = x0.clone(), x0.clone(), x0.clone()
        xj[ar, j] += sj; xk[ar, k] += sk; xjk[ar, j] += sj; xjk[ar, k] += sk
        q = q_score(model, torch.cat([xjk, xj, xk, x0]), torch.cat([m0] * 4), kind, y_mean, y_std).view(4, self.n)
        dS = q[0] - q[1] - q[2] + q[3]
        w = self.w[i]
        return (w * (dS - self.dT[i]) ** 2).sum() / w.sum().clamp_min(1e-6) / self.scale


def function_norms(model, XQ, MQ, head_scale, purify=True):
    """F_T (같은 T 의 전역 + 규칙 정제 성분 합) 의 L2(Q) norm 을 차수별로. 반환 {차수: Σ_T ‖F_T‖} (멤버·헤드 평균) [V3-37]
    purify=False (정제 전 대조) : 규칙 전체를 그 규칙의 변수 집합 T (|T| = 규칙 차수) 하나의 성분으로 본다"""
    o = model(XQ, MQ, parts=True)
    sc = head_scale.view(1, 1, -1)
    out = {}
    out[1] = ((o['main'] / sc[..., None]).pow(2).mean(0).add(1e-12).sqrt()).sum(-1).mean()
    pair = o.get('pair')
    triple = o.get('triple')
    extra = {}
    if model.rules is not None:
        if purify:
            a = model.rules.factors(XQ, MQ)
            comp, rr, subs = rule_components(model.rules, a)    # [nQ,n_comp]
        else:
            comp = model.rules(XQ, MQ)
            rr = torch.arange(model.rules.R, device=comp.device)
            subs = [tuple(sorted(int(model.rules.feat[r, s]) for s in range(int(model.rules.valid[r].sum())))) for r in range(model.rules.R)]
        g = model.gamma[:, :, rr]                                # [M,H,n_comp]
        contrib = torch.einsum('bc,mhc->bmhc', comp, g)
        pidx = {tuple(t.tolist()): i for i, t in enumerate(model.pairs)}
        tidx = {tuple(t.tolist()): i for i, t in enumerate(model.triples)}
        mi = {}
        for c, T in enumerate(subs):
            if len(T) == 1:
                mi.setdefault(('m', T[0]), []).append(c)
            elif len(T) == 2:
                mi.setdefault(('p', pidx[T]), []).append(c)
            elif len(T) == 3:
                mi.setdefault(('t', tidx[T]), []).append(c)
            else:
                mi.setdefault(('h', T), []).append(c)
        main = o['main'].clone()
        pair = pair.clone() if pair is not None else None
        triple = triple.clone() if triple is not None else None
        for (kd, key), cs in mi.items():
            v = contrib[..., cs].sum(-1)
            if kd == 'm':
                main[..., key] = main[..., key] + v
            elif kd == 'p':
                if pair is None:
                    extra.setdefault(2, []).append(v)
                else:
                    pair[..., key] = pair[..., key] + v
            elif kd == 't':
                if triple is None:
                    extra.setdefault(3, []).append(v)
                else:
                    triple[..., key] = triple[..., key] + v
            else:
                extra.setdefault(len(key), []).append(v)
        out[1] = ((main / sc[..., None]).pow(2).mean(0).add(1e-12).sqrt()).sum(-1).mean()
    if pair is not None:
        out[2] = ((pair / sc[..., None]).pow(2).mean(0).add(1e-12).sqrt()).sum(-1).mean()
    if triple is not None:
        out[3] = ((triple / sc[..., None]).pow(2).mean(0).add(1e-12).sqrt()).sum(-1).mean()
    for k, vs in extra.items():
        s = torch.stack(vs, -1) / sc[..., None]
        out[k] = out.get(k, 0) + s.pow(2).mean(0).add(1e-12).sqrt().sum(-1).mean()
    return out


def omega(k, kind):
    """ω_|T| : 고차일수록 강한 수축 (초기 설정, 검증) [V3-37]"""
    return float(k) if kind == 'linear' else float(3 ** (k - 1))


def smooth_penalty(model):
    """Ω_smooth = spline 곡률 (주효과·투영 2차 차분) + 규칙 전이 기울기 Σ γ²/τ² [V3-38, I-06]"""
    pen = model.bias.new_zeros(())
    sp = model.basis.sp_idx
    if sp:
        nb = model.basis.knots.shape[1] - 4
        w = model.main[..., sp, :nb]
        pen = pen + (w[..., 2:] - 2 * w[..., 1:-1] + w[..., :-2]).pow(2).sum()
        if model.use_pair or model.use_triple or model.gate_kind is not None:
            v = model.proj[sp, :nb]
            pen = pen + (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]).pow(2).sum()
    if model.rules is not None and model.rules.mode != 'hard':
        pen = pen + (model.gamma.pow(2).sum() / model.rules.tau ** 2)
    return pen


def legacy_penalty(model, o, lam):
    """chin_v2/v3 와 같은 함수 L2 (배치) 페널티 : o2 · o3 · c(게이트 크기) · o(근사 직교화 오차)"""
    pen = o['f'].new_zeros(())
    if 'pair' in o and lam.get('o2', 0):
        pen = pen + lam['o2'] * o['pair'].pow(2).sum(-1).mean()
    if 'triple' in o and lam.get('o3', 0):
        pen = pen + lam['o3'] * o['triple'].pow(2).sum(-1).mean()
    if 'ctx' in o:
        if lam.get('c', 0):
            pen = pen + lam['c'] * o['ctx'].pow(2).mean()
    return pen


# ---------------------------------------------------------------------------
# 학습 루프
# ---------------------------------------------------------------------------
def fit(model, tr, kind, dev, y_mean, y_std, es_eval, cfg, log=print, tag='', params=None, row_ids=None):
    """tr = (X, M, y) 장치 텐서. es_eval(model) -> (선택 지표 (클수록 좋음), 기록 dict) : 내부 시간 블록 지표 [V3-40·68].
    cfg : lr, wd, epochs, patience, batch, seed, clip, lam (dict: s=Ω_smooth, fs=함수 norm λs, omega, o2/o3/c legacy),
          rank (GroupRankS) + lam_r + rank_every, kd (KD) + lam_d, ikd (InteractionKD) + lam_i + ikd_every, fn_every, XQ/MQ/head_scale,
          proj_every (게이트 투영 갱신 에폭 간격), XQ_proj/MQ_proj
    손실 수치와 각 손실의 기울기 norm 을 에폭마다 기록 [V3-40]"""
    model.to(dev)
    params = list(params) if params is not None else [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.get('lr', 1e-3), weight_decay=cfg.get('wd', 1e-4))
    gen = torch.Generator().manual_seed(cfg.get('seed', 42))
    X, M, y = tr
    n = len(X)
    batch = cfg.get('batch', 1024)
    lam = cfg.get('lam', {})
    best, best_state, bad, hist = -float('inf'), None, 0, []
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    gn_every = cfg.get('gn_every', 50)
    qgen = torch.Generator().manual_seed(cfg.get('seed', 42) + 7)
    for ep in range(cfg.get('epochs', 30)):
        model.train()
        t0 = time.time()
        if model.gate_kind is not None and model.proj_res is not None and ep % cfg.get('proj_every', 1) == 0:
            refit_projection(model, cfg['XQ_proj'], cfg['MQ_proj'])
        perm = torch.randperm(n, generator=gen).to(dev)
        acc = {k: torch.zeros((), device=dev) for k in ('data', 'pen', 'rank', 'kd', 'ikd', 'fn')}
        cnt = {k: 0 for k in acc}
        gnorm = {}
        for step, i in enumerate(range(0, n, batch)):
            idx = perm[i:i + batch]
            if model.gate_kind is not None and model.proj_res is not None and cfg.get('proj_every_steps') and step > 0                     and step % cfg['proj_every_steps'] == 0:
                refit_projection(model, cfg['XQ_proj'], cfg['MQ_proj'])
            o = model(X[idx], M[idx], parts=True, row_id=row_ids[idx] if row_ids is not None else None)
            terms = {'data': member_loss(model, o['f'], y[idx], kind, y_mean, y_std)}
            pen = legacy_penalty(model, o, lam)
            if lam.get('s', 0):
                pen = pen + lam['s'] * (sum(smooth_penalty(n_) for n_ in model.nets) if hasattr(model, 'nets') else smooth_penalty(model))
            terms['pen'] = pen
            if lam.get('fs', 0) and step % cfg.get('fn_every', 4) == 0:
                qi = torch.randint(0, len(cfg['Qpool'][0]), (cfg.get('q_batch', 1024),), generator=qgen).to(dev)
                fn = function_norms(model, cfg['Qpool'][0][qi], cfg['Qpool'][1][qi], cfg['head_scale'], purify=cfg.get('purify', True))
                terms['fn'] = lam['fs'] * sum(omega(k, lam.get('omega', 'linear')) * v for k, v in fn.items())
            if cfg.get('rank') is not None and cfg.get('lam_r', 0) > 0 and step % cfg.get('rank_every', 4) == 0:
                rl, _ = cfg['rank'].loss(model)
                terms['rank'] = cfg['lam_r'] * rl
            if cfg.get('kd') is not None and cfg.get('lam_d', 0) > 0:
                terms['kd'] = cfg['lam_d'] * cfg['kd'].loss(o['f'], idx, kind, y_mean, y_std)
            if cfg.get('ikd') is not None and cfg.get('lam_i', 0) > 0 and step % cfg.get('ikd_every', 4) == 0:
                terms['ikd'] = cfg['lam_i'] * cfg['ikd'].loss(model, kind, y_mean, y_std)
            if step % gn_every == 0:                              # 손실별 기울기 norm (진단) [V3-40]
                for k, v in terms.items():
                    if torch.is_tensor(v) and v.requires_grad:
                        gs = torch.autograd.grad(v, params, retain_graph=True, allow_unused=True)
                        gnorm.setdefault(k, []).append(float(torch.sqrt(sum((g_ ** 2).sum() for g_ in gs if g_ is not None))))
            loss = sum(terms.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.get('clip', 5.0))
            opt.step()
            for k, v in terms.items():
                if torch.is_tensor(v):
                    acc[k] = acc[k] + v.detach()
                    cnt[k] += 1
        if model.gate_kind is not None and model.proj_res is not None:
            refit_projection(model, cfg['XQ_proj'], cfg['MQ_proj'])
        score, rec = es_eval(model)
        dt = time.time() - t0
        h = {'tag': tag, 'epoch': ep + 1, 'sec': dt, 'peak_gb': peak_mem_gb(dev), 'batch': batch, 'lr': cfg.get('lr'), 'select': score, **rec}
        for k in acc:
            if cnt[k]:
                h[f'loss_{k}'] = float(acc[k]) / cnt[k]
        for k, v in gnorm.items():
            h[f'gradnorm_{k}'] = float(np.mean(v))
        hist.append(h)
        log(f'  {tag} ep {ep + 1:2d} data {h.get("loss_data", float("nan")):.5f} select {score:.4f} '
            + ' '.join(f'{k}={v:.4g}' for k, v in rec.items() if isinstance(v, float)) + f' ({dt:.1f}s)')
        if not np.isfinite(h.get('loss_data', 0.0)):
            raise FloatingPointError(f'{tag} 손실 비정상')
        if score > best + 1e-6:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.get('patience', 4):
                break
    model.load_state_dict(best_state)
    return best, hist


@torch.no_grad()
def predict(model, X, M, kind, y_mean, y_std, size=8192):
    """반환 dict numpy : mean (E[y], 멤버 평균), members (E[y] 멤버별), f [n,M,H], (zib) pi/mu/kappa (멤버별)"""
    model.eval()
    dev = next(model.parameters()).device
    fs = []
    for i in range(0, len(X), size):
        fs.append(model(X[i:i + size].to(dev), M[i:i + size].to(dev)).double().cpu())
    f = torch.cat(fs)
    em = ey_members(f, kind, y_mean, y_std)
    out = {'f': f.numpy(), 'members': em.numpy(), 'mean': em.mean(1).numpy()}
    if kind != 'mse':
        out['pi'] = torch.sigmoid(f[..., 0]).numpy()
        out['mu'] = torch.sigmoid(f[..., 1]).clamp(1e-5, 1 - 1e-5).numpy()
        if model.heads == 3:
            out['kappa'] = (F.softplus(f[..., 2]) + 1e-3).numpy()
        else:
            out['kappa'] = np.broadcast_to((F.softplus(model.kappa.detach().double().cpu()) + 1e-3).numpy()[None], out['pi'].shape).copy()
    return out


def init_zib_bias(model, y):
    y = torch.as_tensor(y, dtype=torch.float64)
    p0 = float((y == 0).double().mean())
    mp = float(y[y > 0].mean())
    with torch.no_grad():
        model.bias[:, 0] = math.log(p0 / (1 - p0))
        model.bias[:, 1] = math.log(mp / (1 - mp))
    return model


def copy_from_mse(model, src):
    """E02 (MSE) 의 공유 기저 (투영) 를 옮긴다. 헤드 계수는 Stage B 에서 적합"""
    with torch.no_grad():
        model.proj.copy_(src.proj)
    return model


# ---------------------------------------------------------------------------
# Stage B [V3-35]
# ---------------------------------------------------------------------------
@torch.no_grad()
def design_blocks(model, X, M, chunk=8192):
    """기저 고정 설계 행렬 열 묶음 (멤버 1, MSE 전용) : main (p 묶음 × d), pair (91 × R), triple (364 × R), rule (각 1)"""
    model.eval()
    outs = []
    for i in range(0, len(X), chunk):
        b = model.basis(X[i:i + chunk], M[i:i + chunk])
        cols = [b.flatten(1)]
        u = model.u(b)[:, 0]
        if model.use_pair:
            cols.append((u[:, model.pairs[:, 0]] * u[:, model.pairs[:, 1]] * model.mask2).flatten(1))
        if model.use_triple:
            cols.append((u[:, model.triples[:, 0]] * u[:, model.triples[:, 1]] * u[:, model.triples[:, 2]] * model.mask3).flatten(1))
        if model.rules is not None:
            cols.append(model.rules(X[i:i + chunk], M[i:i + chunk]))
        outs.append(torch.cat(cols, 1).double())
    return outs


def stage_b_sgr(model, X, M, y_std_t, lam1, lam2=1e-4, iters=20000, tol=1e-10, log=print):
    """MSE 헤드 : min N⁻¹‖y − b0 − Φβ‖² + λ1 Σ_T ‖β_T‖₂ + λ2 ‖β‖² (볼록) 를 Gram 행렬 위 FISTA 로 [V3-35].
    묶음 T : 주효과 변수 · 2차 조합 · 3차 조합 · 규칙 하나. 결과 계수를 모델에 써 넣는다"""
    dev = X.device
    p, d, R = model.p, model.d, model.rank
    groups = [(j * d, (j + 1) * d) for j in range(p)]
    off = p * d
    if model.use_pair:
        groups += [(off + k * R, off + (k + 1) * R) for k in range(len(model.pairs))]
        off += len(model.pairs) * R
    if model.use_triple:
        groups += [(off + k * R, off + (k + 1) * R) for k in range(len(model.triples))]
        off += len(model.triples) * R
    if model.rules is not None:
        groups += [(off + k, off + k + 1) for k in range(model.rules.R)]
        off += model.rules.R
    P = off
    G = torch.zeros(P, P, dtype=torch.float64, device=dev)
    c = torch.zeros(P, dtype=torch.float64, device=dev)
    s = torch.zeros(P, dtype=torch.float64, device=dev)
    ysum, N = 0.0, 0
    yv = y_std_t.double()
    for i, blk in zip(range(0, len(X), 8192), design_blocks(model, X, M)):
        yy = yv[i:i + len(blk)]
        G += blk.T @ blk; c += blk.T @ yy; s += blk.sum(0); ysum += float(yy.sum()); N += len(blk)
    mean = s / N
    G = G / N - torch.outer(mean, mean)                           # 절편 제거 (중심화)
    c = c / N - mean * (ysum / N)
    L = float(torch.linalg.eigvalsh(G).max()) * 2 + 2 * lam2
    gid = torch.zeros(P, dtype=torch.long, device=dev)
    for g_, (a_, b_) in enumerate(groups):
        gid[a_:b_] = g_
    ng = len(groups)
    beta = torch.zeros(P, dtype=torch.float64, device=dev)
    z, tk = beta.clone(), 1.0
    it, restarts = 0, 0

    def kkt(b):
        """최적성 위반 : 활성 묶음 ‖∇_T + λ1 β_T/‖β_T‖‖, 비활성 묶음 max(‖∇_T‖ − λ1, 0) 의 최댓값"""
        g = 2 * (G @ b - c) + 2 * lam2 * b
        bn = torch.zeros(ng, dtype=torch.float64, device=dev).index_add_(0, gid, b * b).sqrt()
        act = bn > 0
        sub = g + lam1 * b / bn.clamp_min(1e-300)[gid]
        va = torch.zeros(ng, dtype=torch.float64, device=dev).index_add_(0, gid, sub * sub).sqrt()
        gi = torch.zeros(ng, dtype=torch.float64, device=dev).index_add_(0, gid, g * g).sqrt()
        return float(torch.where(act, va, (gi - lam1).clamp_min(0)).max())

    for it in range(iters):
        grad = 2 * (G @ z - c) + 2 * lam2 * z
        v = z - grad / L
        nv = torch.zeros(ng, dtype=torch.float64, device=dev).index_add_(0, gid, v * v).sqrt()     # 묶음 soft-threshold
        fac = (1 - (lam1 / L) / nv.clamp_min(1e-300)).clamp_min(0)
        new = v * fac[gid]
        if float(((z - new) * (new - beta)).sum()) > 0:          # 적응형 재시작 (O'Donoghue & Candès 2015)
            tk, z, restarts = 1.0, new.clone(), restarts + 1
            if float((new - beta).norm()) < tol * (1 + float(beta.norm())):
                beta = new
                break
            beta = new
            continue
        tk1 = (1 + math.sqrt(1 + 4 * tk * tk)) / 2
        z = new + ((tk - 1) / tk1) * (new - beta)
        if float((new - beta).norm()) < tol * (1 + float(beta.norm())):
            beta = new
            break
        beta, tk = new, tk1
    gidx = groups
    b0 = ysum / N - float(mean @ beta)
    with torch.no_grad():
        model.bias[0, 0] = b0
        o = 0
        model.main[0, 0] = beta[o:o + p * d].view(p, d).float(); o += p * d
        if model.use_pair:
            model.a2[0, 0] = beta[o:o + len(model.pairs) * R].view(-1, R).float(); o += len(model.pairs) * R
        if model.use_triple:
            model.a3[0, 0] = beta[o:o + len(model.triples) * R].view(-1, R).float(); o += len(model.triples) * R
        if model.rules is not None:
            model.gamma[0, 0] = beta[o:o + model.rules.R].float()
    nz = int((torch.zeros(ng, dtype=torch.float64, device=dev).index_add_(0, gid, beta * beta) > 0).sum())
    obj = float(beta @ G @ beta - 2 * c @ beta + lam2 * beta @ beta) + lam1 * float(
        torch.zeros(ng, dtype=torch.float64, device=dev).index_add_(0, gid, beta * beta).sqrt().sum())
    info = {'iters': it + 1, 'restarts': restarts, 'groups': len(gidx), 'active_groups': int(nz), 'lam1': lam1, 'lam2': lam2,
            'kkt': kkt(beta), 'objective': obj, 'converged': it + 1 < iters}
    log(f'  Stage B (sparse group ridge) : 활성 묶음 {nz}/{len(gidx)}, 반복 {it + 1}, KKT 위반 {info["kkt"]:.2e}')
    return info


# ---------------------------------------------------------------------------
# E15 adaptive rank [I-05]
# ---------------------------------------------------------------------------
@torch.no_grad()
def adaptive_rank_masks(model, XQ, MQ, levels=(1, 2, 4, 8, 16), share=0.95):
    """rank 성분별 함수 norm (Q 표본) 을 큰 순서로 누적해 95% 에 처음 닿는 levels 값으로 조합별 rank 를 정한다"""
    b = model.basis(XQ, MQ)
    u = model.u(b)[:, 0]
    out = {}
    for name, idx, a in (('mask2', model.pairs, model.a2), ('mask3', model.triples, model.a3)):
        if idx is None:
            continue
        prod = u[:, idx[:, 0]] * u[:, idx[:, 1]]
        if name == 'mask3':
            prod = prod * u[:, idx[:, 2]]
        norms = (prod[:, None, None] * a[None]).pow(2).mean(0).sqrt().mean((0, 1))   # [K,R]
        m = torch.zeros_like(norms)
        ranks = []
        for k in range(len(norms)):
            v, o = torch.sort(norms[k], descending=True)
            cs = torch.cumsum(v, 0) / v.sum().clamp_min(1e-12)
            need = int((cs < share).sum()) + 1
            r = next(l for l in levels if l >= need) if need <= max(levels) else max(levels)
            r = min(r, len(v))
            m[k, o[:r]] = 1.0
            ranks.append(r)
        out[name] = (m, ranks)
    return out


# ---------------------------------------------------------------------------
# 규칙 탐색 (forward OOF 잔차) [V3-08~12 · V3-69 · 승인 해석 ①]
#   key = ((feat, lo_bin|None, hi_bin|None, miss_in), ...) 수치 / ((feat, 'cat', 0|1, miss_in), ...) 범주. 변수 번호순 정렬
# ---------------------------------------------------------------------------
def _miss_left(node):
    """LightGBM 분기에서 결측(NaN)이 왼쪽으로 가는지 (missing_type NaN/Zero → default_left, None → 0 으로 바꿔 비교)"""
    mt = node.get('missing_type', 'None')
    if mt in ('NaN', 'Zero'):
        return bool(node.get('default_left', True))
    return 0.0 <= float(node['threshold'])


def tree_regions_m(booster, grid, cat_idx, leaves=False):
    """모든 트리의 노드 영역 (루트 제외) + 결측 방향. 반환 list of (key, importance). leaves=True 면 (트리, 잎 번호, key) (단위 점검용)"""
    out = []
    for ti, t in enumerate(booster.dump_model()['tree_info']):
        stack = [(t['tree_structure'], {})]
        while stack:
            node, iv = stack.pop()
            if leaves:
                if 'leaf_index' in node:
                    out.append((ti, node['leaf_index'], tuple(sorted((j,) + tuple(v) for j, v in iv.items()))))
            elif iv:
                imp = abs(node.get('leaf_value', node.get('internal_value', 0.0))) * node.get('leaf_count', node.get('internal_count', 0))
                key = tuple(sorted((j,) + tuple(v) for j, v in iv.items()))
                out.append((key, imp))
            if 'split_feature' not in node:
                continue
            j, thr = node['split_feature'], float(node['threshold'])
            ml = _miss_left(node)
            for child, side in ((node['left_child'], 'L'), (node['right_child'], 'R')):
                nv = dict(iv)
                goes = ml if side == 'L' else not ml
                if j in cat_idx:
                    want = 0 if side == 'L' else 1
                    if j in nv and nv[j][1] != want:
                        continue
                    old_m = nv[j][2] if j in nv else 1
                    nv[j] = ('cat', want, int(old_m and goes))
                else:
                    b = c3._snap(grid[j], thr)
                    lo, hi, mi = nv.get(j, (None, None, 1))
                    if side == 'L':
                        hi = b if hi is None else min(hi, b)
                    else:
                        lo = b if lo is None else max(lo, b)
                    if lo is not None and hi is not None and lo >= hi:
                        continue
                    nv[j] = (lo, hi, int(mi and goes))
                stack.append((child, nv))
    return out


def key_mask_m(key, Xnp, grid, cat_idx):
    """hard 규칙 지시. 결측 행은 miss_in = 1 인 변수에서만 규칙 안"""
    ok = np.ones(len(Xnp), bool)
    for it in key:
        j = it[0]
        x = Xnp[:, j]
        nan = np.isnan(x)
        if j in cat_idx:
            v = it[2]
            inside = (x > 0.5) if v == 1 else (x <= 0.5)
        else:
            a, b = it[1], it[2]
            inside = np.ones(len(x), bool)
            if a is not None:
                inside &= x > grid[j][a]
            if b is not None:
                inside &= x <= grid[j][b]
        mi = it[3] if len(it) > 3 else 0
        ok &= np.where(nan, bool(mi), inside)
    return ok


def _signature(key):
    return tuple((it[0], it[1] if it[1] == 'cat' else 'num', it[2] if it[1] == 'cat' else None, it[3],
                  it[1] is None if it[1] != 'cat' else None, it[2] is None if it[1] != 'cat' else None) for it in key)


def _close(k1, k2, tol=2):
    for a, b in zip(k1, k2):
        if a[1] == 'cat':
            continue
        for u, v in ((a[1], b[1]), (a[2], b[2])):
            if (u is None) != (v is None) or (u is not None and abs(u - v) > tol):
                return False
    return True


def cluster_keys(per_fold, tol=2):
    """승인 해석 ① : 같은 변수 집합 (범주 값 · 결측 방향 · 열린 경계 같음) + 경계 ±tol bin 이면 같은 규칙.
    반환 list of dict(rep=대표 key (경계 중앙값), folds=선택된 fold 집합, imp=fold 평균 중요도 (fold 내 최대))"""
    by_sig = {}
    for f, d in enumerate(per_fold):
        for key, imp in d.items():
            by_sig.setdefault(_signature(key), []).append((imp, f, key))
    clusters = []
    for sig, items in by_sig.items():
        items.sort(key=lambda t: -t[0])
        used = [False] * len(items)
        for i, (imp, f, key) in enumerate(items):
            if used[i]:
                continue
            mem = [(imp, f, key)]
            used[i] = True
            for j2 in range(i + 1, len(items)):
                if not used[j2] and _close(key, items[j2][2], tol):
                    used[j2] = True
                    mem.append(items[j2])
            folds = {}
            for im, ff, kk in mem:
                folds[ff] = max(folds.get(ff, 0.0), im)
            rep = []
            for s_, it in enumerate(key):
                if it[1] == 'cat':
                    rep.append(it)
                    continue
                lo = [kk[s_][1] for _, _, kk in mem]
                hi = [kk[s_][2] for _, _, kk in mem]
                rep.append((it[0], None if lo[0] is None else int(round(np.median(lo))), None if hi[0] is None else int(round(np.median(hi))), it[3]))
            clusters.append({'rep': tuple(rep), 'folds': set(folds), 'imp': float(np.mean(list(folds.values()))), 'n_members': len(mem)})
    return clusters


def discover_rules_fwd(Xnp, resid, blocks, cat_idx, min_support=0.025, min_rate=0.6, max_feats=5, min_order=2, n_bins=20, n_trees=200,
                       num_leaves=16, max_depth=5, seed=42, threads=8, tol=2, log=print):
    """blocks : 잔차 블록 번호 (forward OOF 잔차가 있는 행만, warm-up 제외 = −1). 블록 하나를 남기고 나머지 잔차 블록으로 잔차 트리를 학습
    (남긴 블록으로 조기 종료) → 노드 영역 수집 → 승인 해석 ① 로 fold 간 같은 규칙 묶기 → 선택률 ≥ min_rate · 지지 ∈ [s, 1 − s] · 차수 ∈ [2, 5].
    반환 : 후보 (중요도순, 개수 제한 없음 — M 은 호출 쪽에서 자른다), grid, info"""
    import lightgbm as lgb
    ok = blocks >= 0
    grid = c3.quantile_grid(Xnp[ok], n_bins)
    K = sorted(set(blocks[ok].tolist()))
    per_fold, used = [], []
    for k in K:
        tr_, ev_ = ok & (blocks != k), blocks == k
        m = lgb.LGBMRegressor(n_estimators=n_trees, learning_rate=0.05, num_leaves=num_leaves, max_depth=max_depth,
                              min_child_samples=max(20, int(min_support * tr_.sum())), subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, n_jobs=threads, verbose=-1)
        m.fit(Xnp[tr_], resid[tr_], eval_set=[(Xnp[ev_], resid[ev_])], callbacks=[lgb.early_stopping(30, verbose=False)])
        imp = {}
        for key, v in tree_regions_m(m.booster_, grid, cat_idx):
            if min_order <= len(key) <= max_feats:
                imp[key] = imp.get(key, 0.0) + v
        per_fold.append(imp)
        used.append(int(m.best_iteration_ or n_trees))
    clusters = cluster_keys(per_fold, tol)
    need = math.ceil(min_rate * len(K))
    cand = []
    Xs = Xnp[ok]
    for c in clusters:
        if len(c['folds']) < need:
            continue
        sup = key_mask_m(c['rep'], Xs, grid, cat_idx).mean()
        if min_support <= sup <= 1 - min_support:
            cand.append(dict(c, support=float(sup), rate=len(c['folds']) / len(K), order=len(c['rep'])))
    cand.sort(key=lambda c: -c['imp'])
    info = {'folds': len(K), 'trees': used, 'regions': int(sum(len(d) for d in per_fold)), 'clusters': len(clusters), 'passed': len(cand)}
    log(f'  규칙 탐색 : 잔차 블록 {len(K)}개, 트리 {used}, 영역 {info["regions"]} → 군집 {len(clusters)} → 선택률·지지 통과 {len(cand)}')
    return cand, grid, info


def dedupe_keys(keys, Xnp, grid, cat_idx, thr=0.99, n=50_000, seed=42):
    """중복 열 제거 [V3-18] : hard 지시 열 상관 |r| > thr 인 뒤 규칙을 버린다"""
    g = np.random.default_rng(seed)
    idx = g.choice(len(Xnp), min(n, len(Xnp)), replace=False)
    Xs = Xnp[idx]
    cols, kept = [], []
    for k in keys:
        v = key_mask_m(k, Xs, grid, cat_idx).astype(float)
        if v.std() == 0:
            continue
        v = (v - v.mean()) / v.std()
        if any(abs(float(v @ c) / len(v)) > thr for c in cols):
            continue
        cols.append(v); kept.append(k)
    return kept


def random_keys_m(keys, Xnp, grid, cat_idx, min_support=0.025, seed=42, tries=200):
    """대조군 : 선택 규칙과 같은 차수 분포의 무작위 규칙 (무작위 변수 · 한쪽 경계 · 가운데 분위 bin, 결측 밖), 지지 조건 동일"""
    g = np.random.default_rng(seed)
    p = Xnp.shape[1]
    out = []
    for key in keys:
        d = len(key)
        for _ in range(tries):
            fs = sorted(g.choice(p, d, replace=False).tolist())
            k2 = []
            for j in fs:
                if j in cat_idx:
                    k2.append((j, 'cat', int(g.integers(0, 2)), 0))
                    continue
                nb = len(grid[j])
                b = int(g.integers(max(1, nb // 5), max(2, nb - nb // 5)))
                k2.append((j, b, None, 0) if g.random() < 0.5 else (j, None, b, 0))
            k2 = tuple(k2)
            if min_support <= key_mask_m(k2, Xnp, grid, cat_idx).mean() <= 1 - min_support:
                out.append(k2)
                break
    return out


def keys_to_rules_m(keys, grid, cat_idx, circ_idx=None, circ_ms=None):
    """key → Rules 입력 (feat, kind, lo, hi, miss_in). 회전축은 z 경계를 도 단위로"""
    rules = []
    for key in keys:
        rule = []
        for it in key:
            j, mi = it[0], it[3]
            if j in cat_idx:
                rule.append((j, CATK, 0.5, None, mi) if it[2] == 1 else (j, CATK, None, 0.5, mi))
            elif circ_idx is not None and j == circ_idx:
                mu, sd = circ_ms[j]
                a, b = it[1], it[2]
                rule.append((j, CIRK, None if a is None else float(grid[j][a]) * sd + mu, None if b is None else float(grid[j][b]) * sd + mu, mi))
            else:
                a, b = it[1], it[2]
                rule.append((j, LIN, None if a is None else float(grid[j][a]), None if b is None else float(grid[j][b]), mi))
        rules.append(rule)
    return rules


def key_json(key, names):
    return [{'feature': names[it[0]], 'lo_bin' if it[1] != 'cat' else 'cat': it[1] if it[1] != 'cat' else it[2],
             **({'hi_bin': it[2]} if it[1] != 'cat' else {}), 'missing_in': int(it[3])} for it in key]


def match_rate(key, cluster_lists, tol=2):
    """규칙 선택 빈도 [V3-71] : 다른 창들의 선택 규칙 목록 중 같은 규칙 (승인 해석 ①) 이 있는 비율"""
    sig = _signature(key)
    hit = 0
    for lst in cluster_lists:
        if any(_signature(k) == sig and _close(key, k, tol) for k in lst):
            hit += 1
    return hit / max(1, len(cluster_lists))


# ---------------------------------------------------------------------------
# 독립 앙상블 (v2 E03 대조) : 같은 구조 CHINS 여러 개 (초기값은 seed 42 하나의 난수열에서 차례로) [V2-08]
# ---------------------------------------------------------------------------
class IndepEnsemble(nn.Module):
    def __init__(self, make, n):
        super().__init__()
        torch.manual_seed(42)
        self.nets = nn.ModuleList([make(None) for _ in range(n)])
        m0 = self.nets[0]
        self.basis, self.heads, self.M, self.rules, self.gate_kind = m0.basis, m0.heads, n * m0.M, None, None
        self.use_pair, self.use_triple = m0.use_pair, m0.use_triple
        self.proj_res = None

    @property
    def kappa(self):
        return torch.cat([n_.kappa for n_ in self.nets]) if self.heads == 2 else None

    def coef_params(self):
        return [q for n_ in self.nets for q in n_.coef_params()]

    def forward(self, X, M, parts=False, row_id=None):
        outs = [n_(X, M, parts=True) for n_ in self.nets]
        f = torch.cat([o['f'] for o in outs], 1)
        if not parts:
            return f
        o = {'f': f, 'main': torch.cat([o['main'] for o in outs], 1)}
        for k in ('pair', 'triple'):
            if k in outs[0]:
                o[k] = torch.cat([oo[k] for oo in outs], 1)
        return o
