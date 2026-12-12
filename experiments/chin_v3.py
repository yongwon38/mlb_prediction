"""
CHIN v3 (실험용 모듈, 운영 미사용) — 두 부분(ZIB) 헤드 · 그룹 순위 손실 · 잔차 트리 기반 평활 국소 규칙 · 규칙 ANOVA 정제

제안서 : docs/proposals/CHIN_v3_구위모델_개발제안서_261212.md (실험 전 초안)
구현 범위 (2026-12-12 사용자 결정) : E10 (E02 재현) · E11 (+ZIB) · E12 (+그룹 순위) · E16 (+평활 국소 규칙, E02/E12 각각)
v2 재사용 : chin_v2.BasisBank · CHIN · fit · predict · pick_device (CUDA → MPS → CPU, TF32 끔)

구조 (헤드 h = 1 (MSE) 또는 2 (whiff logit, contact logit))
  f_h(x) = b_h + Σ_j β_hjᵀ b_j(x_j) + Σ_{j<k} Σ_r a2_h,jk,r u_jr u_kr + Σ_{j<k<l} Σ_r a3_h,jkl,r u_jr u_kr u_lr + Σ_m γ_hm (ψ_m(x) − ψ̄_m)
  u_jr = v_jrᵀ b_j 는 헤드 공유 (공유 기저 사전 Φ), 계수만 헤드별
  ψ_m(x) = Π_{j∈S_m} a_mj(x_j) : 잔차 트리 경로를 변수별 구간으로 합친 평활 규칙 (sigmoid 구간, 회전축은 주기 합, 범주는 지시함수)
  ZIB : π = σ(f_w) = P(y=0 | A=1), μ = σ(f_c), y>0 ~ Beta(μκ, (1−μ)κ), κ = softplus(k) + 1e-3 (전역 상수). 원점수 q = −(1−π)μ
장치 : 학습 텐서는 장치에 한 번만 올린다. 배치 손실은 장치 텐서에 누적하고 에폭 끝에만 읽는다 (배치마다 GPU 동기화 없음)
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
from chin_v2 import CAT, CIRC, SPLINE, peak_mem_gb, pick_device, sync  # noqa: F401  (재노출)

LIN, CIRK, CATK = 0, 1, 2


# ---------------------------------------------------------------------------
# 장치별 배치 · 학습률
# ---------------------------------------------------------------------------
def auto_batch(dev, stage, override='auto'):
    """E10 (재현) 은 장치와 무관하게 1024. 이후 단계는 cuda 4096, cpu·mps 1024. override 가 숫자면 그 값"""
    if str(override) != 'auto':
        return int(override)
    if stage == 'E10':
        return 1024
    return 4096 if dev.type == 'cuda' else 1024


def lr_for(batch, base=1e-3):
    """배치 1024 기준 학습률을 √(배치/1024) 로 키운다 (큰 배치에서 에폭당 갱신 횟수가 줄어드는 것을 보정)"""
    return base * math.sqrt(batch / 1024)


# ---------------------------------------------------------------------------
# 평활 국소 규칙
# ---------------------------------------------------------------------------
class RuleSet(nn.Module):
    """고정 규칙 기저 (학습 파라미터 없음). rules : list of list[(feat, kind, lo, hi)]
    kind : LIN (z 단위 lo/hi) · CIRK (도 단위 lo/hi, 열린 끝은 0/360) · CATK (0/1 지시). lo/hi 가 None 이면 열린 끝"""

    def __init__(self, rules, X_ref, M_ref, circ_ms=None, tau=0.2, d_max=5):
        super().__init__()
        R = len(rules)
        self.rules = [list(r) for r in rules]
        self.tau, self.R, self.D = tau, R, d_max
        feat = torch.zeros(R, d_max, dtype=torch.long)
        kind = torch.zeros(R, d_max, dtype=torch.long)
        lo, hi = torch.zeros(R, d_max), torch.zeros(R, d_max)
        has_lo, has_hi, valid = torch.zeros(R, d_max), torch.zeros(R, d_max), torch.zeros(R, d_max)
        cmean, cstd = torch.zeros(R, d_max), torch.ones(R, d_max)
        circ_ms = circ_ms or {}
        for r, rule in enumerate(rules):
            assert len(rule) <= d_max, f'규칙 차수 {len(rule)} > {d_max}'
            for s, (j, k, a, b) in enumerate(rule):
                feat[r, s], kind[r, s], valid[r, s] = j, k, 1.0
                if k == CIRK:
                    cmean[r, s], cstd[r, s] = circ_ms[j]
                    lo[r, s] = 0.0 if a is None else a
                    hi[r, s] = 360.0 if b is None else b
                    has_lo[r, s], has_hi[r, s] = 1.0, 1.0
                else:
                    lo[r, s] = 0.0 if a is None else a
                    hi[r, s] = 0.0 if b is None else b
                    has_lo[r, s], has_hi[r, s] = float(a is not None), float(b is not None)
        for name, t in dict(feat=feat, kind=kind, lo=lo, hi=hi, has_lo=has_lo, has_hi=has_hi, valid=valid, cmean=cmean, cstd=cstd).items():
            self.register_buffer(name, t)
        self.register_buffer('psi_mean', torch.zeros(R))
        self.register_buffer('fac_mean', torch.ones(R, d_max))
        with torch.no_grad():
            a = self.factors(X_ref.float(), M_ref.float())
            self.fac_mean.copy_(a.mean(0))                       # μ_mj = E_{Q_j}[a_mj(X_j)] (주변분포 = 학습 표본)
            self.psi_mean.copy_(a.prod(-1).mean(0))              # 학습 표본 평균 (중심화 상수, 절편이 흡수)

    def factors(self, X, M):
        """a_mj(x_j) [B,R,D] (빈 칸 = 1)"""
        x = X[:, self.feat]                                      # [B,R,D]
        m = M[:, self.feat]
        t = self.tau
        sig = torch.sigmoid
        a_lin = torch.where(self.has_lo > 0, sig((x - self.lo) / t), torch.ones_like(x)) * \
            torch.where(self.has_hi > 0, sig((self.hi - x) / t), torch.ones_like(x))
        deg = x * self.cstd + self.cmean
        td = t * self.cstd
        a_circ = sum(sig((deg + 360.0 * k - self.lo) / td) * sig((self.hi - deg - 360.0 * k) / td) for k in (-1, 0, 1))
        a_cat = (((x > self.lo) | (self.has_lo == 0)) & ((x <= self.hi) | (self.has_hi == 0))).to(x.dtype)
        a = torch.where(self.kind == LIN, a_lin, torch.where(self.kind == CIRK, a_circ, a_cat)) * (1 - m)
        return torch.where(self.valid > 0, a, torch.ones_like(a))

    def forward(self, X, M):
        """중심화된 ψ_m(x) − ψ̄_m [B,R]"""
        return self.factors(X, M).prod(-1) - self.psi_mean

    def order(self):
        return self.valid.sum(1).long()


def purify_rule(values, marginal_means):
    """제안서 A.3 : 분리 가능한 규칙 하나의 곱측도 정확 ANOVA. values [B,d], marginal_means [d].
    반환 : {부분집합 튜플: 성분 [B]} (공집합 포함). 성분을 모두 더하면 Π_j values[:, j] 와 같다"""
    d = values.shape[1]
    means = marginal_means.to(values)
    centered = values - means
    out = {}
    for order in range(d + 1):
        for subset in combinations(range(d), order):
            rest = [j for j in range(d) if j not in subset]
            coeff = means[rest].prod() if rest else values.new_ones(())
            term = centered[:, list(subset)].prod(dim=1) if subset else values.new_ones(values.shape[0])
            out[subset] = coeff * term
    return out


@torch.no_grad()
def rule_order_parts(rules, gamma, X, M, size=4096):
    """규칙 항 Σ_m γ_m ψ_m 을 정제해 차수별로 나눈다 (fp64). gamma [R]. 반환 {차수: [B] numpy}, 상수 성분은 0차"""
    dev = rules.lo.device
    outs = {}
    if rules.R == 0:
        return {}
    g = gamma.double().to(dev)
    fm = rules.fac_mean.double()
    for i in range(0, len(X), size):
        a = rules.factors(X[i:i + size].to(dev).float(), M[i:i + size].to(dev).float()).double()
        acc = {}
        for r in range(rules.R):
            d = int(rules.valid[r].sum())
            comp = purify_rule(a[:, r, :d], fm[r, :d])
            for sub, v in comp.items():
                acc[len(sub)] = acc.get(len(sub), 0) + g[r] * v
        acc[0] = acc.get(0, 0) - (g * rules.psi_mean.double()).sum()
        for k, v in acc.items():
            outs.setdefault(k, []).append((v if torch.is_tensor(v) else torch.full((len(a),), float(v), dtype=torch.float64, device=dev)).cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items()}


# ---------------------------------------------------------------------------
# 규칙 탐색 : OOF 잔차 → LightGBM 경로 → 변수별 구간 병합 · 분위 격자 양자화 · fold 선택률
# ---------------------------------------------------------------------------
def quantile_grid(Xnp, n_bins=20):
    """변수별 분위 격자 (z 단위, 결측 제외). 트리 임계값을 이 격자로 맞춰 fold 간 같은 규칙을 묶는다"""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    return [np.unique(np.nanquantile(Xnp[:, j], qs)) for j in range(Xnp.shape[1])]


def _snap(grid, thr):
    return int(np.argmin(np.abs(grid - thr)))


def tree_regions(booster, grid, cat_idx):
    """모든 트리의 노드 영역 (루트 제외). 반환 list of (key, importance). key = ((feat, lo_bin|None, hi_bin|None), ...) 정렬.
    범주 변수는 bin 대신 0/1 값 지정 ('cat', 0|1)"""
    out = []
    for t in booster.dump_model()['tree_info']:
        stack = [(t['tree_structure'], {})]
        while stack:
            node, iv = stack.pop()
            if iv:
                imp = abs(node.get('leaf_value', node.get('internal_value', 0.0))) * node.get('leaf_count', node.get('internal_count', 0))
                key = tuple(sorted((j,) + tuple(v) for j, v in iv.items()))
                out.append((key, imp))
            if 'split_feature' not in node:
                continue
            j, thr = node['split_feature'], float(node['threshold'])
            for child, side in ((node['left_child'], 'L'), (node['right_child'], 'R')):
                nv = dict(iv)
                if j in cat_idx:
                    want = 0 if side == 'L' else 1            # x <= thr (0) / x > thr (1)
                    if j in nv and nv[j] != ('cat', want):
                        continue
                    nv[j] = ('cat', want)
                else:
                    b = _snap(grid[j], thr)
                    lo, hi = nv.get(j, (None, None))
                    if side == 'L':
                        hi = b if hi is None else min(hi, b)
                    else:
                        lo = b if lo is None else max(lo, b)
                    if lo is not None and hi is not None and lo >= hi:
                        continue
                    nv[j] = (lo, hi)
                stack.append((child, nv))
    return out


def key_mask(key, Xnp, grid, cat_idx):
    """hard 규칙 지시 (결측은 규칙 밖)"""
    ok = np.ones(len(Xnp), bool)
    for j, a, b in key:
        x = Xnp[:, j]
        if j in cat_idx:
            ok &= (x > 0.5) if b == 1 else (x <= 0.5)
            continue
        ok &= ~np.isnan(x)
        if a is not None:
            ok &= x > grid[j][a]
        if b is not None:
            ok &= x <= grid[j][b]
    return ok


def discover_rules(Xnp, resid, folds, cat_idx, max_feats=5, min_order=2, min_support=0.025, min_rate=0.6, n_bins=20,
                   n_trees=200, num_leaves=16, max_depth=5, seed=42, threads=8, m_max=128, early_stop=True, log=print):
    """fold k 마다 다른 블록의 OOF 잔차로 잔차 트리 학습 (블록 k 로 조기 종료) → 노드 영역을 후보 규칙으로 수집.
    선택 : fold 선택률 ≥ min_rate · 고유 변수 수 ∈ [min_order, max_feats] · 학습 지지 ∈ [min_support, 1 − min_support]. 중요도 평균순 상위 m_max"""
    import lightgbm as lgb
    grid = quantile_grid(Xnp, n_bins)
    K = int(folds.max()) + 1
    per_fold, n_trees_used = [], []
    for k in range(K):
        tr_, ev_ = folds != k, folds == k
        m = lgb.LGBMRegressor(n_estimators=n_trees, learning_rate=0.05, num_leaves=num_leaves, max_depth=max_depth,
                              min_child_samples=max(20, int(min_support * tr_.sum())), subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=seed, n_jobs=threads, verbose=-1)
        if early_stop:
            m.fit(Xnp[tr_], resid[tr_], eval_set=[(Xnp[ev_], resid[ev_])], callbacks=[lgb.early_stopping(30, verbose=False)])
        else:                                                  # 사후 진단 변형 : 트리 수 고정, 남긴 블록은 안정성(선택률)에만 쓴다
            m.fit(Xnp[tr_], resid[tr_])
            r_ev = resid[ev_]
            pr_ev = m.predict(Xnp[ev_])
            log(f'  fold {k} 남긴 블록 잔차 MSE : 0 예측 {np.mean(r_ev ** 2):.6f} → 트리 {np.mean((r_ev - pr_ev) ** 2):.6f}')
        imp = {}
        for key, v in tree_regions(m.booster_, grid, cat_idx):
            if min_order <= len(key) <= max_feats:
                imp[key] = imp.get(key, 0.0) + v
        per_fold.append(imp)
        n_trees_used.append(int(m.best_iteration_ or n_trees))
        log(f'  규칙 탐색 fold {k}: 트리 {n_trees_used[-1]}, 후보 영역 {len(imp)}')
    need = math.ceil(min_rate * K)
    allk = set().union(*[set(d) for d in per_fold])
    cand = []
    for key in allk:
        hit = [d[key] for d in per_fold if key in d]
        if len(hit) < need:
            continue
        sup = key_mask(key, Xnp, grid, cat_idx).mean()
        if min_support <= sup <= 1 - min_support:
            cand.append((float(np.mean(hit)), key, len(hit) / K, float(sup)))
    cand.sort(key=lambda c: -c[0])
    sel = cand[:m_max]
    log(f'  규칙 후보 전체 {len(allk)} → 선택률·지지 통과 {len(cand)} → 사용 {len(sel)}')
    meta = [{'key': [list(map(lambda v: None if v is None else int(v) if not isinstance(v, str) else v, kk)) for kk in key],
             'importance': imp, 'fold_rate': rate, 'support': sup, 'order': len(key)} for imp, key, rate, sup in sel]
    return [s[1] for s in sel], grid, meta, {'n_candidates': len(allk), 'n_passed': len(cand), 'trees': n_trees_used}


def random_keys(keys, Xnp, grid, cat_idx, min_support=0.025, seed=42, tries=200):
    """대조군 : 선택 규칙과 같은 차수 분포의 무작위 규칙 (무작위 변수 · 한쪽 경계 · 가운데 분위 bin), 지지 조건 동일"""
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
                    k2.append((j, 'cat', int(g.integers(0, 2))))
                    continue
                nb = len(grid[j])
                b = int(g.integers(max(1, nb // 5), max(2, nb - nb // 5)))
                k2.append((j, b, None) if g.random() < 0.5 else (j, None, b))
            k2 = tuple(k2)
            if min_support <= key_mask(k2, Xnp, grid, cat_idx).mean() <= 1 - min_support:
                out.append(k2)
                break
    return out


def keys_to_rules(keys, grid, cat_idx, circ_idx=None, circ_ms=None):
    """양자화 key → RuleSet 입력. 회전축은 z 경계를 도 단위로 바꾼다"""
    rules = []
    for key in keys:
        rule = []
        for j, a, b in key:
            if j in cat_idx:
                rule.append((j, CATK, 0.5, None) if b == 1 else (j, CATK, None, 0.5))
            elif circ_idx is not None and j == circ_idx:
                mu, sd = circ_ms[j]
                rule.append((j, CIRK, None if a is None else float(grid[j][a]) * sd + mu, None if b is None else float(grid[j][b]) * sd + mu))
            else:
                rule.append((j, LIN, None if a is None else float(grid[j][a]), None if b is None else float(grid[j][b])))
        rules.append(rule)
    return rules


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
class MultiCHIN(nn.Module):
    """E02 구조 (주효과 + 저랭크 2·3차) 를 헤드 h 개로. heads=1 · rules=None 이면 초기값까지 chin_v2.CHIN(E02) 과 같다"""

    def __init__(self, basis, heads=1, rank=8, use_pair=True, use_triple=True, rules=None, seed=42):
        super().__init__()
        torch.manual_seed(seed)
        self.basis = basis
        p, d = basis.p, basis.d
        self.p, self.d, self.rank, self.heads = p, d, rank, heads
        self.use_pair, self.use_triple = use_pair, use_triple
        self.register_buffer('pairs', torch.tensor(list(combinations(range(p), 2)), dtype=torch.long))
        self.register_buffer('triples', torch.tensor(list(combinations(range(p), 3)), dtype=torch.long))
        self.bias = nn.Parameter(torch.zeros(heads))
        self.main = nn.Parameter(torch.zeros(heads, p, d))
        self.proj = nn.Parameter(torch.randn(p, d, rank) * 0.1)
        self.a2 = nn.Parameter(torch.randn(heads, len(self.pairs), rank) * 0.01)
        self.a3 = nn.Parameter(torch.randn(heads, len(self.triples), rank) * 0.01)
        self.kappa = nn.Parameter(torch.tensor(1.0)) if heads == 2 else None
        self.rules = rules
        self.gamma = nn.Parameter(torch.zeros(heads, rules.R)) if rules is not None else None

    def forward(self, X, M, parts=False):
        b = self.basis(X, M)
        main = torch.einsum('bpd,hpd->bhp', b, self.main)
        f = self.bias + main.sum(-1)
        out = {'main': main}
        if self.use_pair or self.use_triple:
            u = torch.einsum('bpd,pdr->bpr', b, self.proj)
        if self.use_pair:
            p2 = u[:, self.pairs[:, 0]] * u[:, self.pairs[:, 1]]
            out['pair'] = torch.einsum('bkr,hkr->bhk', p2, self.a2)
            f = f + out['pair'].sum(-1)
        if self.use_triple:
            p3 = u[:, self.triples[:, 0]] * u[:, self.triples[:, 1]] * u[:, self.triples[:, 2]]
            out['triple'] = torch.einsum('bkr,hkr->bhk', p3, self.a3)
            f = f + out['triple'].sum(-1)
        if self.rules is not None:
            psi = self.rules(X, M)
            out['rule'] = psi @ self.gamma.T                        # [B,H]
            f = f + out['rule']
        out['f'] = f
        return out if parts else f

    def kappa_value(self):
        return F.softplus(self.kappa) + 1e-3


def n_params(model):
    n = model.bias.numel() + model.main.numel() + model.proj.numel() + model.a2.numel() + model.a3.numel()
    n += (model.gamma.numel() if model.gamma is not None else 0) + (1 if model.kappa is not None else 0)
    return int(n)


def penalty(model, o, lam):
    """λ : s 곡률(주효과·투영 spline), o2/o3 2·3차 함수 L2, r 규칙 항 함수 L2 (배치 평균, 헤드 합)"""
    pen = o['f'].new_zeros(())
    sp = model.basis.sp_idx
    if lam.get('s', 0) and sp:
        nb = model.basis.knots.shape[1] - 4
        w = model.main[:, sp, :nb]
        pen = pen + lam['s'] * (w[..., 2:] - 2 * w[..., 1:-1] + w[..., :-2]).pow(2).sum()
        v = model.proj[sp, :nb]
        pen = pen + lam['s'] * (v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]).pow(2).sum()
    if 'pair' in o and lam.get('o2', 0):
        pen = pen + lam['o2'] * o['pair'].pow(2).sum(-1).mean(0).sum()
    if 'triple' in o and lam.get('o3', 0):
        pen = pen + lam['o3'] * o['triple'].pow(2).sum(-1).mean(0).sum()
    if 'rule' in o and lam.get('r', 0):
        pen = pen + lam['r'] * o['rule'].pow(2).mean(0).sum()
    return pen


def ey_from_f(f, kind, y_mean, y_std):
    """헤드 출력 → E[y] (원 단위, 텐서)"""
    if kind == 'mse':
        return f[:, 0] * y_std + y_mean
    return torch.sigmoid(-f[:, 0]) * torch.sigmoid(f[:, 1])


def zib_nll(y, logit_zero, mean_logit, precision_raw, floor=1e-3):
    """hof_net_r.zero_inflated_beta_nll 과 같은 식. 다만 배치마다 입력 범위를 검사하지 않는다 (GPU 동기화 방지, 범위는 적재 때 한 번 검사)"""
    mu = torch.sigmoid(mean_logit).clamp(1e-5, 1 - 1e-5)
    kappa = F.softplus(precision_raw) + floor
    a, b = (mu * kappa).clamp_min(1e-6), ((1 - mu) * kappa).clamp_min(1e-6)
    zero = y == 0
    v = torch.where(zero, torch.full_like(y, 0.5), y)
    log_beta = (a - 1) * torch.log(v) + (b - 1) * torch.log1p(-v) - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(a + b)
    return -torch.where(zero, F.logsigmoid(logit_zero), F.logsigmoid(-logit_zero) + log_beta)


def data_loss(model, f, y, kind, y_mean, y_std):
    if kind == 'mse':
        return (f[:, 0] - (y - y_mean) / y_std).pow(2).mean()
    return zib_nll(y, f[:, 0], f[:, 1], model.kappa.expand_as(y)).mean()


def init_zib_bias(model, y):
    """whiff 헤드 절편 = logit P(y=0), contact 헤드 절편 = logit E[y | y>0] (학습 표본)"""
    y = torch.as_tensor(y, dtype=torch.float64)
    p0 = float((y == 0).double().mean())
    mp = float(y[y > 0].mean())
    with torch.no_grad():
        model.bias.copy_(torch.tensor([math.log(p0 / (1 - p0)), math.log(mp / (1 - mp))]))
    return model


@torch.no_grad()
def predict_parts(model, X, M, kind, y_mean, y_std, size=16384):
    """반환 dict numpy : mean (E[y] 원 단위), f [n,H], (zib) pi, a, b"""
    model.eval()
    dev = next(model.parameters()).device
    fs = []
    for i in range(0, len(X), size):
        fs.append(model(X[i:i + size].to(dev), M[i:i + size].to(dev)).double().cpu())
    f = torch.cat(fs)
    out = {'f': f.numpy()}
    if kind == 'mse':
        out['mean'] = (f[:, 0] * y_std + y_mean).numpy()
        return out
    pi = torch.sigmoid(f[:, 0])
    mu = torch.sigmoid(f[:, 1]).clamp(1e-5, 1 - 1e-5)
    k = float(model.kappa_value())
    out.update(mean=((1 - pi) * mu).numpy(), pi=pi.numpy(), a=(mu * k).clamp_min(1e-6).numpy(), b=((1 - mu) * k).clamp_min(1e-6).numpy())
    return out


# ---------------------------------------------------------------------------
# 그룹 순위 손실 (hofnet_review_experiment.rank_loss 이식, 모든 텐서 장치 위)
# ---------------------------------------------------------------------------
class GroupRank:
    """학습기간 투수×구종 그룹. 라벨 = 학습기간 whiff% (검증기간 성적 미사용), 가중치 = |2P(p_g > p_h) − 1| (Beta–Binomial 사후 표본).
    S_g = 그룹 표본 평균 원점수 / sd(y) (MSE 헤드면 −f 표준화와 같음). 손실 = 가중 pairwise softplus(−t (S_g − S_h) / T)"""

    def __init__(self, X, M, gid, p_hat, draws, dev, kind, y_mean, y_std, n_g=64, n_p=64, T=0.1, seed=42):
        order = np.argsort(gid, kind='stable')
        gid_s = gid[order]
        G = len(p_hat)
        counts = np.bincount(gid_s, minlength=G)
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.X, self.M = X[order].to(dev), M[order].to(dev)
        self.starts = torch.tensor(starts, dtype=torch.long, device=dev)
        self.counts = torch.tensor(counts, dtype=torch.float32, device=dev)
        self.draws = torch.tensor(draws, dtype=torch.float32, device=dev)
        self.p = torch.tensor(p_hat, dtype=torch.float32, device=dev)
        self.G, self.n_g, self.n_p, self.T = G, n_g, n_p, T
        self.kind, self.y_mean, self.y_std, self.dev = kind, y_mean, y_std, dev
        self.gen = torch.Generator(device=dev).manual_seed(seed)
        self.iu = torch.triu_indices(n_g, n_g, 1, device=dev)

    def loss(self, model):
        gs = torch.randperm(self.G, generator=self.gen, device=self.dev)[:self.n_g]
        off = (torch.rand(self.n_g, self.n_p, generator=self.gen, device=self.dev) * self.counts[gs, None]).long()
        rows = (self.starts[gs, None] + off).flatten()
        q = -ey_from_f(model(self.X[rows], self.M[rows]), self.kind, self.y_mean, self.y_std) / self.y_std
        S = q.view(self.n_g, self.n_p).mean(1)
        dr = self.draws[gs]
        conf = (dr[:, None, :] > dr[None, :, :]).float().mean(-1)
        w = (2 * conf - 1).abs()[self.iu[0], self.iu[1]]
        t = torch.sign(self.p[gs][:, None] - self.p[gs][None, :])[self.iu[0], self.iu[1]]
        l = F.softplus(-t * (S[self.iu[0]] - S[self.iu[1]]) / self.T)
        return (w * l).sum() / w.sum().clamp_min(1e-6)


# ---------------------------------------------------------------------------
# 학습
# ---------------------------------------------------------------------------
def fit(model, tr, es, kind, lam, dev, y_mean, y_std, params=None, lr=1e-3, wd=1e-4, epochs=30, patience=4, batch=1024, seed=42,
        clip=5.0, rank=None, lam_r=0.0, rank_every=1, log=print, tag=''):
    """tr, es : (X, M, y 원 단위) 텐서 (이미 dev 위). 손실 = 데이터 손실 (표준화 MSE 또는 ZIB NLL) + 페널티 (+ λ_r · 그룹 순위).
    조기 종료 = holdout 데이터 손실 (최적 가중치 복원). 배치 손실은 장치 텐서에 누적 (에폭마다 한 번 동기화)"""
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
        tot = torch.zeros((), device=dev)
        rtot = torch.zeros((), device=dev)
        nr = 0
        for step, i in enumerate(range(0, n, batch)):
            idx = perm[i:i + batch]
            o = model(Xtr[idx], Mtr[idx], parts=True)
            dl = data_loss(model, o['f'], ytr[idx], kind, y_mean, y_std)
            loss = dl + penalty(model, o, lam)
            if rank is not None and lam_r > 0 and step % rank_every == 0:
                rl = rank.loss(model)
                loss = loss + lam_r * rl
                rtot = rtot + rl.detach()
                nr += 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            tot = tot + dl.detach() * len(idx)
        es_loss = holdout_loss(model, es, kind, y_mean, y_std)
        dt = time.time() - t0
        h = {'tag': tag, 'epoch': ep + 1, 'train_loss': float(tot) / n, 'holdout_loss': es_loss, 'rank_loss': float(rtot) / max(nr, 1) if nr else np.nan,
             'sec': dt, 'peak_gb': peak_mem_gb(dev), 'batch': batch, 'lr': lr}
        hist.append(h)
        log(f'  {tag} ep {ep + 1:2d} train {h["train_loss"]:.5f} holdout {es_loss:.5f}' + (f' rank {h["rank_loss"]:.4f}' if nr else '') + f' ({dt:.1f}s)')
        if not np.isfinite(es_loss):
            raise FloatingPointError(f'{tag} holdout 손실 비정상 {es_loss}')
        if es_loss < best - 1e-6:
            best, best_state, bad = es_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return best, hist


@torch.no_grad()
def holdout_loss(model, es, kind, y_mean, y_std, size=16384):
    model.eval()
    X, M, y = es
    tot = torch.zeros((), device=X.device, dtype=torch.float64)
    for i in range(0, len(X), size):
        f = model(X[i:i + size], M[i:i + size])
        tot += data_loss(model, f, y[i:i + size], kind, y_mean, y_std).double() * len(f)
    return float(tot) / len(X)
