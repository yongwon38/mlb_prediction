"""
CHIN 설명 분석 (실험용) : 지원 영역 민감도 · 혼합 차분 · 3차 차분 · ZIB 두 경로 분해 · max-T 동시 구간 · 경고 · 계층적 직교화 · 차수별 분산 비중
[V3-19 · V3-20 · V3-41 · V3-43 · V3-44 · V2-10 · V2-13, I-09]
모든 효과는 원점수 q = −E[y] 기준 (클수록 좋은 구위), 입력은 표준화 좌표 (z). 범주 변수 (투구손) 는 0/1 대비
"""
from itertools import combinations

import numpy as np
import torch

import chin_spec as cs


def _q(model, X, M, kind, y_mean, y_std, size=8192):
    dev = next(model.parameters()).device
    out = []
    with torch.no_grad():
        model.eval()
        for i in range(0, len(X), size):
            out.append(cs.q_score(model, X[i:i + size].to(dev), M[i:i + size].to(dev), kind, y_mean, y_std).double().cpu())
    return torch.cat(out).numpy()


def _shift(X, j, delta, cat_idx):
    Z = X.clone()
    if j in cat_idx:
        Z[:, j] = 1 - Z[:, j]
    else:
        Z[:, j] += delta
    return Z


def gradients(model, X, M, kind, y_mean, y_std, size=4096):
    """∂q/∂x (z 단위), ZIB 면 두 경로 [V3-41] : ∂q = μ ∂π − (1−π) ∂μ. 반환 dict (n,p) 배열"""
    dev = next(model.parameters()).device
    model.eval()
    out = {'q': [], 'whiff_path': [], 'contact_path': []}
    for i in range(0, len(X), size):
        x = X[i:i + size].to(dev).clone().requires_grad_(True)
        m = M[i:i + size].to(dev)
        f = model(x, m)
        if kind == 'mse':
            q = -(f[..., 0] * y_std + y_mean).mean(1)
            g = torch.autograd.grad(q.sum(), x)[0]
            out['q'].append(g.double().cpu())
            continue
        pi, mu = torch.sigmoid(f[..., 0]).mean(1), torch.sigmoid(f[..., 1]).mean(1)
        gpi = torch.autograd.grad(pi.sum(), x, retain_graph=True)[0]
        gmu = torch.autograd.grad(mu.sum(), x)[0]
        wp = (mu[:, None] * gpi).detach()
        cp = (-(1 - pi)[:, None] * gmu).detach()
        out['whiff_path'].append(wp.double().cpu()); out['contact_path'].append(cp.double().cpu()); out['q'].append((wp + cp).double().cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items() if v}


def hessian_paths(model, X, M, kind, pairs, n=512):
    """혼합 편미분 두 경로 [V3-41] : ∂²q/∂j∂k = μ ∂²π + ∂μ_j ∂π_k + ∂π_j ∂μ_k − (1−π) ∂²μ. 쌍별 평균 |·| 와 경로 비중"""
    if kind == 'mse':
        return None
    dev = next(model.parameters()).device
    model.eval()
    from torch.func import hessian, jacrev, vmap
    x0, m0 = X[:n].to(dev), M[:n].to(dev)

    def heads(x, m):
        f = model(x[None], m[None])[0]
        return torch.stack([torch.sigmoid(f[:, 0]).mean(), torch.sigmoid(f[:, 1]).mean()])

    ch = 64                                                             # 커널 투영 게이트의 메모리 → 묶어서 계산
    cat_ = lambda f: torch.cat([vmap(f)(x0[i:i + ch], m0[i:i + ch]) for i in range(0, len(x0), ch)])
    pm = cat_(lambda x, m: heads(x, m))                                 # [n,2]
    J = cat_(jacrev(heads))                                             # [n,2,p]
    H = cat_(hessian(heads))                                            # [n,2,p,p]
    pi, mu = pm[:, 0], pm[:, 1]
    out = []
    for j, k in pairs:
        a = mu * H[:, 0, j, k]
        b = J[:, 1, j] * J[:, 0, k] + J[:, 0, j] * J[:, 1, k]
        c = -(1 - pi) * H[:, 1, j, k]
        tot = (a + b + c).abs().mean()
        den = (a.abs() + b.abs() + c.abs()).mean().clamp_min(1e-12)
        out.append({'pair': (j, k), 'mean|H_q|': float(tot), 'whiff 경로 비중': float(a.abs().mean() / den),
                    '교차 경로 비중': float(b.abs().mean() / den), 'contact 경로 비중': float(c.abs().mean() / den)})
    return out


def mixed_differences(model, X, M, kind, y_mean, y_std, pairs, cat_idx, support=None, num_idx=None, delta=0.5):
    """행별 I_jk = q(x+δe_j+δe_k) − q(x+δe_j) − q(x+δe_k) + q(x) [V2-13]. 네 평가점이 모두 지원 영역 안 · 두 변수 관측인 행만 (나머지 NaN).
    반환 (I [n, P], ok [n, P])"""
    num_idx = num_idx if num_idx is not None else list(range(X.shape[1]))
    inside = (lambda Z: support.inside(Z[:, num_idx])) if support is not None else (lambda Z: np.ones(len(Z), bool))
    q0 = _q(model, X, M, kind, y_mean, y_std)
    ok0 = inside(X)
    single, oks = {}, {}
    for j in sorted({a for pr in pairs for a in pr}):
        Z = _shift(X, j, delta, cat_idx)
        single[j] = _q(model, Z, M, kind, y_mean, y_std)
        oks[j] = inside(Z)
    I = np.full((len(X), len(pairs)), np.nan)
    OK = np.zeros((len(X), len(pairs)), bool)
    Mn = M.numpy() > 0.5
    for c, (j, k) in enumerate(pairs):
        Z = _shift(_shift(X, j, delta, cat_idx), k, delta, cat_idx)
        qjk = _q(model, Z, M, kind, y_mean, y_std)
        ok = ok0 & oks[j] & oks[k] & inside(Z) & ~Mn[:, j] & ~Mn[:, k]
        I[ok, c] = (qjk - single[j] - single[k] + q0)[ok]
        OK[:, c] = ok
    return I, OK


def third_differences(model, X, M, kind, y_mean, y_std, triples, cat_idx, delta=0.5):
    """3차 차분 Δ_jkl q (8 점) 의 평균 |·| (관측 행만) [V2-13]"""
    base = {(): _q(model, X, M, kind, y_mean, y_std)}
    Mn = M.numpy() > 0.5
    out = []
    for t in triples:
        vals = {}
        for r in range(0, 4):
            for s in combinations(t, r):
                if s not in vals:
                    Z = X
                    for j in s:
                        Z = _shift(Z, j, delta, cat_idx)
                    vals[s] = base[()] if not s else _q(model, Z, M, kind, y_mean, y_std)
        D = sum(((-1) ** (3 - len(s))) * v for s, v in vals.items())
        ok = ~Mn[:, list(t)].any(1)
        out.append({'triple': t, 'mean|Δ3|': float(np.abs(D[ok]).mean()), 'mean Δ3': float(D[ok].mean())})
    return out


def max_t(I, OK, groups, B=1000, seed=42, alpha=0.05):
    """쌍별 평균 혼합 차분의 투수 군집 고정 예측 bootstrap max-T 동시 구간 [V3-43, I-09].
    반환 : est, se, 동시 구간, 단일 구간, 부호 일치율 (bootstrap 에서 추정치와 같은 부호 비율), 지원 비율"""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    G = len(ug)
    Iz = np.where(OK, I, 0.0)
    S = np.zeros((G, I.shape[1])); C = np.zeros((G, I.shape[1]))
    np.add.at(S, inv, Iz); np.add.at(C, inv, OK.astype(float))
    est = S.sum(0) / np.maximum(C.sum(0), 1)
    boots = np.zeros((B, I.shape[1]))
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        boots[b] = (w @ S) / np.maximum(w @ C, 1)
    se = boots.std(0) + 1e-12
    tmax = np.abs((boots - est) / se).max(1)
    crit = float(np.quantile(tmax, 1 - alpha))
    return {'est': est, 'se': se, 'crit': crit, 'lo': est - crit * se, 'hi': est + crit * se,
            'lo1': np.quantile(boots, alpha / 2, 0), 'hi1': np.quantile(boots, 1 - alpha / 2, 0),
            'sign_agree': (np.sign(boots) == np.sign(est)).mean(0), 'coverage': OK.mean(0)}


def warn_flags(res, min_cov=0.5, min_sign=0.9):
    """낮은 지지 · 불안정 부호 경고 / 보류 [V3-44]"""
    flags = []
    for c in range(len(res['est'])):
        f = []
        if res['coverage'][c] < min_cov:
            f.append(f'지원 영역 {res["coverage"][c]:.0%} < {min_cov:.0%}')
        if res['sign_agree'][c] < min_sign:
            f.append(f'부호 일치 {res["sign_agree"][c]:.0%} < {min_sign:.0%}')
        flags.append('보류: ' + ', '.join(f) if f else '')
    return flags


@torch.no_grad()
def components(model, X, M, head=0, size=8192):
    """헤드 출력 성분 (멤버 평균) : 1 · 2 · 3 차 전역, 규칙 (정제 성분을 |T| 차수로), 맥락 항. 반환 dict 차수 → [n] numpy, f"""
    dev = next(model.parameters()).device
    model.eval()
    acc = {}
    for i in range(0, len(X), size):
        x, m = X[i:i + size].to(dev), M[i:i + size].to(dev)
        o = model(x, m, parts=True)
        part = {'f': o['f'][..., head].mean(1), 1: o['main'][:, :, head].sum(-1).mean(1)}
        if 'pair' in o:
            part[2] = o['pair'][:, :, head].sum(-1).mean(1)
        if 'triple' in o:
            part[3] = o['triple'][:, :, head].sum(-1).mean(1)
        if getattr(model, 'rules', None) is not None:
            a = model.rules.factors(x, m)
            comp, rr, subs = cs.rule_components(model.rules, a)
            g = model.gamma[:, head, rr].mean(0)
            for c_, T in enumerate(subs):
                kk = len(T)
                part[kk] = part.get(kk, 0) + comp[:, c_] * g[c_]
        if 'ctx' in o:
            part['ctx'] = o['ctx'][..., head].mean(1)
        for k, v in part.items():
            acc.setdefault(k, []).append(v.double().cpu() if torch.is_tensor(v) else torch.zeros(len(x), dtype=torch.float64))
    return {k: torch.cat(v).numpy() for k, v in acc.items()}


def order_shares(comp):
    """차수별 분산 비중 (규칙은 곱측도 정제 후 |T| 차수에 귀속, 맥락 항은 '맥락')"""
    vf = np.var(comp['f'])
    out = {}
    for k, v in comp.items():
        if k == 'f':
            continue
        name = '맥락(게이트)' if k == 'ctx' else (f'{k}차' if k < 4 else '4차+')
        out[name] = out.get(name, 0) + v
    res = {f'{k} 분산 비중': float(np.var(v) / vf) for k, v in sorted(out.items(), key=lambda t: str(t[0]))}
    hi = sum(v for k, v in comp.items() if k not in ('f', 1))
    res['고차(≥2) 분산 비중'] = float(np.var(hi) / vf) if not np.isscalar(hi) else 0.0
    return res


@torch.no_grad()
def hier_orth_shares(model, X, M, ok=None, head=0, ridge=1e-6):
    """관측 결합분포 기준 계층적 직교화 [V3-20 · V2-10] (보조 분석) : 관측 표본 위에서
    1차 공간 (주효과 기저) → 2차 (2차 텐서 기저, 1차에 직교화) 순서로 f 를 최소제곱 분해해 각 단계 분산 비중을 낸다.
    3차 이상 = 나머지. ok = 지원 영역 안 행만 (지원 영역 조건부 대비)"""
    dev = next(model.parameters()).device
    model.eval()
    if ok is not None:
        X, M = X[ok], M[ok]
    b = model.basis(X.to(dev), M.to(dev)).double()
    f = model(X.to(dev), M.to(dev))[..., head].mean(1).double()
    f = f - f.mean()
    n, p, d = b.shape
    B1 = b.flatten(1)
    pairs = torch.tensor(list(combinations(range(p), 2)), device=dev)
    B2 = (b[:, pairs[:, 0], :, None] * b[:, pairs[:, 1], None, :]).flatten(1)

    def proj(Bm, y):
        Bm = Bm - Bm.mean(0)
        keep = Bm.abs().sum(0) > 0
        Bm = Bm[:, keep]
        G = Bm.T @ Bm
        G += ridge * G.diagonal().mean() * torch.eye(len(G), dtype=G.dtype, device=dev)
        return Bm @ torch.linalg.solve(G, Bm.T @ y)

    f1 = proj(B1, f)
    f12 = proj(torch.cat([B1, B2], 1), f)
    vf = float(f.var())
    return {'관측분포 1차 비중': float(f1.var()) / vf, '관측분포 2차 (1차 직교) 비중': float((f12 - f1).var()) / vf,
            '관측분포 3차+ (2차 이하 직교) 비중': float((f - f12).var()) / vf, 'rows': int(n)}


def member_variability(model, X, M, kind, y_mean, y_std, size=8192):
    """앙상블 멤버 간 예측 변동 (원점수 sd 의 평균) [V2-13]"""
    if getattr(model, 'M', 1) <= 1:
        return None
    dev = next(model.parameters()).device
    sds = []
    with torch.no_grad():
        model.eval()
        for i in range(0, len(X), size):
            e = cs.ey_members(model(X[i:i + size].to(dev), M[i:i + size].to(dev)), kind, y_mean, y_std)
            sds.append(e.std(1).double().cpu())
    return float(torch.cat(sds).mean())
