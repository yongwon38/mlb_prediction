"""
Pitch Language Lab v3.0 검토 P2 — 계층 IOHMM belief · FQE 가치 평가 · 볼배합 탭 대체 비교 (seed 42)

실행 : python experiments/pitch_rl_p2_iohmm.py [--smoke] [--device auto|cpu|cuda|mps]   (먼저 p0, p1)
- IOHMM (제안서 5.1) : 문맥 c_t = (카운트 · 아웃 · 주자 · 직전 구종 · 직전 반응 · 손 조합 · 타순 바퀴 · 타석 내 순서 · 이닝 · 점수차)
  전이 q_jk(c_t) = softmax_k(α + β·c_t + u_i), 방출 e_k(a|c_t) = softmax_a(η + ξ·c_t + v_i), 초기 ρ(c_1) + w_i
  투수 효과 u · v · w 는 L2 (MAP, λ). 타석마다 belief 초기화. forward filtering 만 (smoothing · Viterbi 없음)
  K ∈ {1,2,3,4,6,8} · λ 는 2025 마지막 2주에서 선택. 비교 : 독립 혼합(전이 없음) · 비계층(투수 효과 없음) · B1~B3 · TF
- G1 : IOHMM 이 B3 · 독립 혼합보다 2026 로그손실이 낮은가 (투수 군집 CI) + 홀드아웃 재현 + 상태 안정성 (학습 전·후반 재적합 정렬)
- FQE (π = μ̂ = B3) : Q MLP, 상태 S0 카운트 · 아웃 · 주자 / S1 + 이력 · 레퍼토리 / S2 + belief. γ=1, terminal 0, target net
  G2 : 2026 return MSE 가 S0 보다 같거나 낫고, S2 가 S1 보다 정보가 늘어나는가 (경기 군집 CI)
- 대체 비교 : 경기 벡터 저자 식별 (기존 TF 28.0% · 구종 비율 19.3%), 2025→2026 자기 일치 (doc2vec 58.8%), 배합 가치 (PDA) 표
- 장치 : --device auto = CUDA → MPS → CPU. 같은 IOHMM 1 epoch 을 CPU 로도 재서 운영(CPU) 비용을 추정
출력 : outputs/pitch_rl/p2/
"""
import _root  # noqa: F401
import argparse, copy, os, sys, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.optimize import linear_sum_assignment

import pitch_rl_common as C
import pitch_lang_common as PL

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
ARGS = ap.parse_args()
SMOKE = ARGS.smoke
SUF = '_smoke' if SMOKE else ''
OUT = os.path.join(C.ROOT_OUT, 'p2', *(['smoke'] if SMOKE else []))
log = C.Logger(OUT)
DEV, DEVINFO = C.pick_device(ARGS.device, log=log)
torch.manual_seed(C.SEED); np.random.seed(C.SEED)
B = 50 if SMOKE else 1000
A_ = C.N_PT
MAX_EP, PATIENCE, BS = (4, 2, 2048) if SMOKE else (25, 3, 2048)
K_GRID = (1, 2, 4) if SMOKE else (1, 2, 3, 4, 6, 8)
LAM_GRID = (10, 1000) if SMOKE else (1, 10, 100, 1000)
K_LAM = 2 if SMOKE else 4
TIMES, RES = {}, {}


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


def nll_of(p):
    return -np.log(np.clip(p, 1e-12, 1))


log('시작', 'smoke' if SMOKE else 'full')

# ---------------------------------------------------------------------------
# 1. 데이터 · 문맥 인덱스 · 타석 패딩
# ---------------------------------------------------------------------------
ep25 = PL.add_prev(C.load_episodes(C.TRAIN_YEAR, SMOKE), cols=('pt', 'resp'))
ep26 = PL.add_prev(C.load_episodes(C.TEST_YEAR, SMOKE), cols=('pt', 'resp'))
ho25 = C.holdout_mask(ep25)
SIZES = {'count': 12, 'outs_when_up': 3, 'runners': 8, 'pt_m1': 11, 'resp_m1': 11, 'hand': 4, 'tto': 4, 'pn': 8, 'inn': 10, 'sdiff': 7}
OFFS = np.cumsum([0] + list(SIZES.values()))[:-1]
D_CTX = int(sum(SIZES.values()))


def ctx(df):
    v = {'count': df['count'], 'outs_when_up': df['outs_when_up'], 'runners': df['runners'], 'pt_m1': df['pt_m1'] + 1,
         'resp_m1': df['resp_m1'] + 1, 'hand': df['p_hand'] * 2 + df['b_hand'], 'tto': df['tto'].clip(0, 3),
         'pn': (df['pitch_number'] - 1).clip(0, 7), 'inn': df['inn'].clip(0, 9), 'sdiff': df['sdiff'].clip(0, 6)}
    X = np.stack([np.asarray(v[k], np.int64) for k in SIZES], 1)
    for j, (k, s) in enumerate(SIZES.items()):
        assert X[:, j].min() >= 0 and X[:, j].max() < s, k
    return X + OFFS


tr_pitchers = np.sort(ep25.loc[~ho25, 'pitcher'].unique())
PID = {p: i for i, p in enumerate(tr_pitchers)}
NP = len(PID)


def pack(df, pid=PID, dev=DEV):
    e = pd.factorize(df['pa'])[0]
    pos = df.groupby('pa', sort=False).cumcount().to_numpy()
    npa, T = e.max() + 1, pos.max() + 1
    X = np.zeros((npa, T, len(SIZES)), np.int64); Am = np.zeros((npa, T), np.int64); M = np.zeros((npa, T), bool)
    X[e, pos] = ctx(df); Am[e, pos] = df['pt'].to_numpy(); M[e, pos] = True
    P = df.groupby('pa', sort=False)['pitcher'].first().map(pid).fillna(len(pid)).astype(np.int64).to_numpy()
    t = lambda a: torch.tensor(a, device=dev)
    return {'X': t(X), 'A': t(Am), 'M': t(M), 'P': t(P), 'e': e, 'pos': pos, 'npa': npa, 'n': len(df)}


def sub(pk, idx):
    """타석 부분집합 (idx : 타석 번호 배열)"""
    it = torch.tensor(idx, device=pk['X'].device)
    keep = np.isin(pk['e'], idx)
    return {'X': pk['X'][it], 'A': pk['A'][it], 'M': pk['M'][it], 'P': pk['P'][it], 'npa': len(idx), 'n': int(keep.sum())}


PK25 = pack(ep25)
PK26 = pack(ep26)
pa_ho = np.unique(PK25['e'][ho25]); pa_tr = np.setdiff1d(np.arange(PK25['npa']), pa_ho)
PK_TR, PK_HO = sub(PK25, pa_tr), sub(PK25, pa_ho)
N_TR = PK_TR['n']
log(f'타석 : 2025 학습 {len(pa_tr):,} / 홀드아웃 {len(pa_ho):,} / 2026 {PK26["npa"]:,} | 최대 길이 {PK25["X"].shape[1]} | 문맥 차원 {D_CTX} | 학습 투수 {NP}')


# ---------------------------------------------------------------------------
# 2. IOHMM
# ---------------------------------------------------------------------------
class IOHMM(nn.Module):
    def __init__(self, K, NP, hier=True, mix=False):
        super().__init__()
        g = torch.Generator().manual_seed(C.SEED)
        self.K, self.NP, self.hier, self.mix = K, NP, hier, mix
        self.eta = nn.Parameter(torch.randn(K, A_, generator=g) * 0.5)
        self.xi = nn.Parameter(torch.zeros(D_CTX, K, A_))
        self.pi0 = nn.Parameter(torch.zeros(K))
        self.W = nn.Parameter(torch.randn(D_CTX, K, generator=g) * 0.01)
        self.alpha = nn.Parameter(torch.eye(K) * 2.0 + torch.randn(K, K, generator=g) * 0.01)
        self.beta = nn.Parameter(torch.zeros(D_CTX, K, K))
        self.v = nn.Parameter(torch.zeros(NP + 1, K, A_))
        self.u = nn.Parameter(torch.zeros(NP + 1, K, K))
        self.w = nn.Parameter(torch.zeros(NP + 1, K))

    def penalty(self):
        if not self.hier:
            return torch.zeros((), device=self.eta.device)
        return (self.v[:-1] ** 2).sum() + (self.u[:-1] ** 2).sum() + (self.w[:-1] ** 2).sum()

    def forward(self, X, Am, M, P, zero=False, keep=False):
        Bn, T, _ = X.shape
        K = self.K
        on = (self.hier and not zero)
        kn = (P < self.NP).float() if on else None
        v = self.v[P] * kn[:, None, None] if on else 0.0
        u = self.u[P] * kn[:, None, None] if on else 0.0
        w = self.w[P] * kn[:, None] if on else 0.0
        logE = F.log_softmax(self.eta + self.xi[X].sum(2) + (v[:, None] if on else 0.0), -1)          # B,T,K,A
        le = logE.gather(-1, Am[:, :, None, None].expand(Bn, T, K, 1)).squeeze(-1)                     # B,T,K
        init = lambda t: F.log_softmax(self.pi0 + self.W[X[:, t]].sum(1) + w, -1)
        logb = init(0)
        lp, bel, post, pol, stay = [], [], [], [], []
        for t in range(T):
            if self.mix and t > 0:
                logb = init(t)
            j = logb + le[:, t]
            l = torch.logsumexp(j, -1)
            lp.append(l)
            ps = j - l[:, None]
            if keep:
                bel.append(logb.exp()); post.append(ps.exp())
                pol.append(torch.logsumexp(logb[:, :, None] + logE[:, t], 1).exp())
            if not self.mix and t + 1 < T:
                Q = F.log_softmax(self.alpha + self.beta[X[:, t + 1]].sum(1) + u, -1)                   # B,K(j),K(k)
                if keep:
                    stay.append(Q.exp().diagonal(dim1=1, dim2=2))
                nb = torch.logsumexp(ps[:, :, None] + Q, 1)
                logb = torch.where(M[:, t + 1, None], nb, logb)
        lp = torch.stack(lp, 1) * M
        if not keep:
            return lp
        out = {'lp': lp, 'bel': torch.stack(bel, 1), 'post': torch.stack(post, 1), 'pol': torch.stack(pol, 1), 'E': logE.exp()}
        if stay:
            out['stay'] = torch.stack(stay + [torch.full_like(stay[0], float('nan'))], 1)
        return out


def run_nll(model, pk, zero=False, bs=4096):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for s in range(0, pk['npa'], bs):
            sl = slice(s, s + bs)
            tot += -model(pk['X'][sl], pk['A'][sl], pk['M'][sl], pk['P'][sl], zero).sum().item()
    return tot / pk['n']


def fit(K, hier=True, mix=False, lam=100.0, pk_tr=None, pk_ho='holdout', tag='', max_ep=MAX_EP, only_effects=False, init=None, NP_=NP):
    pk_tr = pk_tr or PK_TR
    pk_ho = PK_HO if isinstance(pk_ho, str) else pk_ho      # None = 홀드아웃 없이 max_ep 고정
    model = IOHMM(K, NP_, hier, mix).to(DEV)
    if init is not None:     # 전역 모수 고정, 투수 효과만 다시 추정
        sd = {k: v for k, v in init.state_dict().items() if k not in ('v', 'u', 'w')}
        model.load_state_dict(sd, strict=False)
    params = [model.v, model.u, model.w] if only_effects else list(model.parameters())
    if only_effects:
        for n_, p in model.named_parameters():
            p.requires_grad_(n_ in ('v', 'u', 'w'))
    opt = torch.optim.Adam(params, lr=0.03)
    gen = torch.Generator().manual_seed(C.SEED)
    best, best_state, bad, hist = np.inf, None, 0, []
    t_ep = []
    for ep in range(max_ep):
        model.train()
        C.sync(DEV); t0 = time.time()
        order = torch.randperm(pk_tr['npa'], generator=gen).to(pk_tr['X'].device)
        for s in range(0, pk_tr['npa'], BS):
            b = order[s:s + BS]
            lp = model(pk_tr['X'][b], pk_tr['A'][b], pk_tr['M'][b], pk_tr['P'][b])
            loss = -lp.sum() / pk_tr['M'][b].sum() + lam * model.penalty() / N_TR
            opt.zero_grad(); loss.backward(); opt.step()
        C.sync(DEV); t_ep.append(time.time() - t0)
        if pk_ho is None:
            hist.append({'epoch': ep + 1}); best_state = copy.deepcopy(model.state_dict()); continue
        h = run_nll(model, pk_ho)
        hist.append({'epoch': ep + 1, 'holdout_nll': h})
        if h < best - 1e-5:
            best, bad, best_state = h, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    log(f'  [{tag}] K={K} {"계층" if hier else "비계층"} {"독립혼합" if mix else "IOHMM"} λ={lam} : 홀드아웃 {best:.4f} '
        f'(epoch {len(hist)}, {np.mean(t_ep):.1f}초/epoch {DEV.type})')
    return model, best, np.mean(t_ep)


def collect(model, pk, df_len, zero=False, bs=4096):
    """행 단위 (df 순서) : 로그우도 · 투구 직전 belief · 관측 후 posterior · 정책 μ̂ · 자기 전이"""
    model.eval()
    K = model.K
    out = {'lp': np.zeros(df_len), 'bel': np.zeros((df_len, K), np.float32), 'post': np.zeros((df_len, K), np.float32),
           'pol': np.zeros((df_len, A_), np.float32), 'stay': np.full((df_len, K), np.nan, np.float32), 'E': np.zeros((K, A_))}
    e, pos = pk['e'], pk['pos']
    row_of = np.full((pk['npa'], pk['X'].shape[1]), -1)
    row_of[e, pos] = np.arange(df_len)
    nE = 0
    with torch.no_grad():
        for s in range(0, pk['npa'], bs):
            sl = slice(s, s + bs)
            o = model(pk['X'][sl], pk['A'][sl], pk['M'][sl], pk['P'][sl], zero, keep=True)
            r = row_of[sl]; m = r >= 0
            mt = torch.tensor(m, device=DEV)
            out['lp'][r[m]] = o['lp'][mt].cpu().numpy()
            for k in ('bel', 'post', 'pol'):
                out[k][r[m]] = o[k][mt].cpu().numpy()
            if 'stay' in o:
                out['stay'][r[m]] = o['stay'][mt].cpu().numpy()
            out['E'] += o['E'][mt].sum(0).double().cpu().numpy(); nE += int(m.sum())
    out['E'] /= nE
    return out


# 장치 비교 (같은 K=4 계층 IOHMM 1 epoch, 학습 타석 일부) : 운영 CPU 비용 추정용
def epoch_time(dev, n_pa):
    pk = pack(ep25[np.isin(PK25['e'], pa_tr[:n_pa])], dev=dev)
    m = IOHMM(4, NP).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    C.sync(dev); t0 = time.time()
    for s in range(0, pk['npa'], BS):
        sl = slice(s, s + BS)
        loss = -m(pk['X'][sl], pk['A'][sl], pk['M'][sl], pk['P'][sl]).sum() / pk['M'][sl].sum()
        opt.zero_grad(); loss.backward(); opt.step()
    C.sync(dev)
    return (time.time() - t0) / pk['npa'] * len(pa_tr)


N_TIME = min(len(pa_tr), 8000 if SMOKE else 20000)
tt = {'cpu': epoch_time(torch.device('cpu'), N_TIME)}
if DEV.type != 'cpu':
    epoch_time(DEV, 2000)        # 워밍업
    tt[DEV.type] = epoch_time(DEV, N_TIME)
for k, v in tt.items():
    TIMES[f'IOHMM K=4 1 epoch 추정 ({k}, 학습 타석 {len(pa_tr):,})'] = v
log('IOHMM K=4 1 epoch 추정 시간 :', ', '.join(f'{k} {v:.1f}초' for k, v in tt.items()), f'(타석 {N_TIME:,} 로 측정 후 환산)')

# λ 선택 (K_LAM) -> K 선택
lam_res = []
for lam in LAM_GRID:
    m, h, sec = fit(K_LAM, lam=lam, tag='λ')
    lam_res.append({'K': K_LAM, 'λ': lam, '홀드아웃 nll': h, '초/epoch': sec})
LAM = min(lam_res, key=lambda r: r['홀드아웃 nll'])['λ']
k_res, models = [], {}
for K in K_GRID:
    m, h, sec = fit(K, lam=LAM, tag='K')
    models[K] = m
    k_res.append({'K': K, 'λ': LAM, '홀드아웃 nll': h, '초/epoch': sec})
K_ALL = min(k_res, key=lambda r: r['홀드아웃 nll'])['K']
K_BEST = min([r for r in k_res if r['K'] >= 2], key=lambda r: r['홀드아웃 nll'])['K']      # 잠재 상태가 있는 모델 중 최선 (비교 · belief 용)
save(pd.DataFrame(lam_res + k_res), 'iohmm_selection.csv', index=False)
log(f'선택 : λ={LAM}, 전체 최선 K={K_ALL}, 잠재 상태 모델(K≥2) 최선 K={K_BEST}')
best_m = models[K_BEST]
mix_m, mix_h, _ = fit(K_BEST, mix=True, lam=LAM, tag='독립혼합')
nh_m, nh_h, _ = fit(K_BEST, hier=False, lam=LAM, tag='비계층')

# ---------------------------------------------------------------------------
# 3. G1 : 2026 로그손실 비교 (P1 과 같은 행) · 홀드아웃 재현 · 상태 안정성
# ---------------------------------------------------------------------------
t0 = time.time()
O26 = collect(best_m, PK26, len(ep26))
C.sync(DEV); TIMES[f'IOHMM K={K_BEST} 2026 추론 ({DEV.type})'] = time.time() - t0
p1 = np.load(os.path.join(C.CACHE, f'p1_nll26{SUF}.npz'))
common = p1['common']
NLL = {k[4:]: p1[k] for k in p1.files if k.startswith('nll_')}
NLL['IOHMM'] = -O26['lp']
NLL['독립혼합'] = -collect(mix_m, PK26, len(ep26))['lp']
NLL['비계층 IOHMM'] = -collect(nh_m, PK26, len(ep26))['lp']
NLL['IOHMM K=1'] = -collect(models[1], PK26, len(ep26))['lp']
y26 = ep26['pt'].to_numpy()
grp = ep26['pitcher'].to_numpy()[common]
g1 = []
for k, v in NLL.items():
    bt = C.boot_mean(v[common], grp, B)
    g1.append({'모델': k, '로그손실': v[common].mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
for a, b_ in (('IOHMM', 'B3'), ('IOHMM', '독립혼합'), ('IOHMM', 'IOHMM K=1'), ('IOHMM', '비계층 IOHMM'), ('IOHMM', 'B1'), ('IOHMM', 'B2'), ('IOHMM', 'TF'), ('IOHMM', 'TF_ops')):
    if a in NLL and b_ in NLL:
        d = NLL[a][common] - NLL[b_][common]
        bt = C.boot_mean(d, grp, B)
        g1.append({'모델': f'{a} − {b_}', '로그손실': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
g1 = pd.DataFrame(g1)
for r in g1.itertuples():
    log(f'  [2026 행동] {r.모델:>20} : {C.fmt_ci(r.로그손실, r.lo, r.hi)}')
# 홀드아웃 재현 : IOHMM vs B3 (P1 캐시 확률)
b3p = np.load(os.path.join(C.CACHE, f'p1_b3_probs{SUF}.npz'))
yh = ep25['pt'].to_numpy()[ho25]
nll_b3_ho = nll_of(b3p['p25'][ho25][np.arange(len(yh)), yh])
O_ho = collect(best_m, PK25, len(ep25))
O_mix_ho = collect(mix_m, PK25, len(ep25))
gh = ep25['pitcher'].to_numpy()[ho25]
for nm, oth in (('IOHMM − B3 (2025 홀드아웃)', nll_b3_ho), ('IOHMM − 독립혼합 (2025 홀드아웃)', -O_mix_ho['lp'][ho25])):
    d = -O_ho['lp'][ho25] - oth
    bt = C.boot_mean(d, gh, B)
    g1 = pd.concat([g1, pd.DataFrame([{'모델': nm, '로그손실': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]}])], ignore_index=True)
    log(f'  [홀드아웃] {nm} : {C.fmt_ci(d.mean(), *C.ci(bt))}')
save(g1, 'g1_behavior.csv', index=False)


def js(p, q):
    m = (p + q) / 2
    kl = lambda a, b: (a * np.log(np.clip(a, 1e-12, 1) / np.clip(b, 1e-12, 1))).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# 상태 안정성 : 학습 타석을 날짜 전·후반으로 나눠 같은 설정 재적합 -> 같은 2025 홀드아웃 문맥에서 상태별 평균 방출 비교
stab = {}
if K_BEST > 1:
    d_tr = pd.to_datetime(ep25['game_date']).to_numpy()
    pa_date = pd.Series(d_tr).groupby(PK25['e']).first().to_numpy()
    mid = np.quantile(pa_date[pa_tr].astype('int64'), 0.5)
    halves = [pa_tr[pa_date[pa_tr].astype('int64') < mid], pa_tr[pa_date[pa_tr].astype('int64') >= mid]]
    Es = []
    for i, h in enumerate(halves):
        mh, _, _ = fit(K_BEST, lam=LAM, pk_tr=sub(PK25, h), pk_ho=PK_HO, tag=f'안정성 반기{i + 1}')
        oh = collect(mh, PK25, len(ep25), zero=True)
        Es.append(oh['post'][ho25].T @ np.eye(A_)[yh] / oh['post'][ho25].sum(0)[:, None])      # 상태별 관측 구종 분포 (posterior 가중)
    Jm = np.array([[js(Es[0][a], Es[1][b]) for b in range(K_BEST)] for a in range(K_BEST)])
    ri, ci_ = linear_sum_assignment(Jm)
    matched = Jm[ri, ci_].mean()
    rng = np.random.default_rng(C.SEED)
    perm = np.mean([Jm[np.arange(K_BEST), rng.permutation(K_BEST)].mean() for _ in range(200)])
    stab = {'정렬 후 평균 JS': matched, '무작위 짝 평균 JS': perm, '비율': matched / perm}
    log(f'  상태 안정성 (K={K_BEST}) : 정렬 JS {matched:.4f} vs 무작위 짝 {perm:.4f} (비율 {matched / perm:.2f})')
save(pd.DataFrame([stab]), 'g1_state_stability.csv', index=False)
G1_PASS = bool(((g1['모델'] == 'IOHMM − B3') & (g1['hi'] < 0)).any() and ((g1['모델'] == 'IOHMM − 독립혼합') & (g1['hi'] < 0)).any()
               and ((g1['모델'] == 'IOHMM − IOHMM K=1') & (g1['hi'] < 0)).any()
               and ((g1['모델'] == 'IOHMM − B3 (2025 홀드아웃)') & (g1['hi'] < 0)).any() and (not stab or stab['비율'] < 0.5))
log(f'G1 {"통과" if G1_PASS else "미통과"}')

# 상태 보고 (2026, 투수 효과 포함)
occ = O26['bel'].mean(0)
st_rows = []
for k in range(K_BEST):
    emis = O26['post'][:, k] @ np.eye(A_)[y26] / O26['post'][:, k].sum()
    dom = O26['bel'].argmax(1) == k
    cnt = ep26.loc[dom, 'count'].value_counts(normalize=True).head(3)
    st_rows.append({'상태': k, '점유율': occ[k], '평균 자기 전이': np.nanmean(O26['stay'][:, k]),
                    **{f'구종_{C.PT_GROUPS[a]}': emis[a] for a in range(A_)},
                    '주 카운트(belief 최대)': ', '.join(f'{divmod(int(c), 3)[0]}-{divmod(int(c), 3)[1]} {p:.0%}' for c, p in cnt.items())})
save(pd.DataFrame(st_rows), 'iohmm_states_2026.csv', index=False)
log('  상태 점유율 :', ', '.join(f'{k}:{o:.2f}' for k, o in enumerate(occ)))

# ---------------------------------------------------------------------------
# 4. FQE (π = μ̂ = B3)
# ---------------------------------------------------------------------------
def rep_feats(prev):
    a = prev.groupby('pitcher')['pt'].value_counts().unstack(fill_value=0).reindex(columns=range(A_), fill_value=0)
    n = a.sum(1); share = a.div(n, axis=0)
    c = prev.groupby(['pitcher', 'count'])['pt'].value_counts().unstack(fill_value=0).reindex(columns=range(A_), fill_value=0)
    sh = share.reindex(c.index.get_level_values(0)).to_numpy()
    cs = pd.DataFrame((c.to_numpy() + 5 * sh) / (c.sum(1).to_numpy()[:, None] + 5), index=c.index, columns=[f'rc{k}' for k in range(A_)])
    share.columns = [f'rp{k}' for k in range(A_)]; share['rn'] = np.log1p(n) / 10
    return share, cs


def state_mats(df, prev, bel):
    oh = lambda x, n: np.eye(n, dtype=np.float32)[np.asarray(x, int)]
    s0 = np.hstack([oh(df['count'], 12), oh(df['outs_when_up'], 3), oh(df['runners'], 8), oh(df['p_hand'] * 2 + df['b_hand'], 4)])
    share, cs = rep_feats(prev)
    x = df[['pitcher', 'count']].join(share, on='pitcher').join(cs, on=['pitcher', 'count'])
    for k in range(A_):
        x[f'rc{k}'] = x[f'rc{k}'].fillna(x[f'rp{k}'])
    rep = x[[f'rp{k}' for k in range(A_)] + ['rn'] + [f'rc{k}' for k in range(A_)]].fillna(0).to_numpy(np.float32)
    bt = df[['b_chase', 'b_whiff', 'b_zswing', 'b_ev']].to_numpy(np.float32)
    bt = (bt - MU_BT) / SD_BT
    s1 = np.hstack([s0, oh(df['pt_m1'] + 1, 11), oh(df['resp_m1'] + 1, 11), oh(df['pt_m2'] + 1, 11), oh(df['tto'].clip(0, 3), 4),
                    oh((df['pitch_number'] - 1).clip(0, 7), 8), oh(df['inn'].clip(0, 9), 10), oh(df['sdiff'].clip(0, 6), 7), bt, rep])
    return {'S0': s0, 'S1': s1, 'S2': np.hstack([s1, bel]).astype(np.float32)}


MU_BT = ep25[['b_chase', 'b_whiff', 'b_zswing', 'b_ev']].mean().to_numpy(np.float32)
SD_BT = ep25[['b_chase', 'b_whiff', 'b_zswing', 'b_ev']].std().to_numpy(np.float32) + 1e-6
tok24, tok25 = PL.load_tokens(2024, SMOKE), PL.load_tokens(C.TRAIN_YEAR, SMOKE)
ST25 = state_mats(ep25, tok24, O_ho['bel'])          # 2025 : 학습된 효과로 filtering 한 belief
ST26 = state_mats(ep26, tok25, O26['bel'])
MU25, MU26 = b3p['p25'], b3p['p26']


def nxt_index(df):
    n = len(df)
    done = df['done'].to_numpy()
    return np.where(done, -1, np.arange(1, n + 1)).clip(max=n - 1), done


class QNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, A_))

    def forward(self, x):
        return self.f(x)


def q_all(net, X, bs=65536):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(X[s:s + bs]) for s in range(0, len(X), bs)])


def fqe(key, n_it=(6 if SMOKE else 20), patience=4, dev=DEV):
    tr = ~ho25
    X25 = torch.tensor(ST25[key], device=dev); X26 = torch.tensor(ST26[key], device=dev)
    a25 = torch.tensor(ep25['pt'].to_numpy(), device=dev); r25 = torch.tensor(ep25['r'].to_numpy(np.float32), device=dev)
    nx, done = nxt_index(ep25)
    nx = torch.tensor(nx, device=dev); live = torch.tensor(~done, device=dev)
    mu = torch.tensor(MU25, device=dev)
    G25 = ep25['G'].to_numpy()
    tri = torch.tensor(np.where(tr)[0], device=dev); hoi = np.where(ho25)[0]
    torch.manual_seed(C.SEED)
    net = QNet(X25.shape[1]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best, best_state, bad, hist = np.inf, None, 0, []
    C.sync(dev); t0 = time.time()
    gen = torch.Generator().manual_seed(C.SEED)
    for it in range(n_it):
        Qb = q_all(net, X25)                                                  # target net = 현재 net 고정본
        v_next = (mu[nx] * Qb[nx]).sum(1)
        y = r25 + torch.where(live, v_next, torch.zeros_like(v_next))         # terminal 은 정확히 0 bootstrap
        net.train()
        order = tri[torch.randperm(len(tri), generator=gen).to(dev)]
        for s in range(0, len(order), 8192):
            b = order[s:s + 8192]
            q = net(X25[b]).gather(1, a25[b, None]).squeeze(1)
            loss = F.mse_loss(q, y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        qh = q_all(net, X25[hoi]).gather(1, a25[hoi, None]).squeeze(1).cpu().numpy()
        mse = np.mean((G25[hoi] - qh) ** 2)
        hist.append({'iter': it + 1, 'holdout_MSE(G)': mse})
        if mse < best - 1e-7:
            best, bad, best_state = mse, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    C.sync(dev); el = time.time() - t0
    net.load_state_dict(best_state)
    Q26 = q_all(net, X26).cpu().numpy()
    log(f'  FQE {key} : 반복 {len(hist)} (최적 {int(np.argmin([h["holdout_MSE(G)"] for h in hist])) + 1}), 홀드아웃 MSE {best:.5f}, {el:.0f}초 {dev.type}')
    return Q26, el, hist


FQ = {}
for key in ('S0', 'S1', 'S2'):
    FQ[key], el, _ = fqe(key)
    TIMES[f'FQE {key} 학습 ({DEV.type})'] = el
if SMOKE and DEV.type != 'cpu':
    _, el_cpu, _ = fqe('S1', n_it=2, dev=torch.device('cpu'))
    TIMES['FQE S1 2반복 (cpu)'] = el_cpu
G26 = ep26['G'].to_numpy()
gg = ep26['game_pk'].to_numpy()
mc = np.load(os.path.join(C.CACHE, f'p1_mc{SUF}.npz'))
PRED = {f'FQE {k}': FQ[k][np.arange(len(ep26)), y26] for k in FQ}
PRED.update({'MC Q S0': mc['Q_S0'], 'MC Q S1': mc['Q_S1'], 'MC V(s) S0': mc['V(s)_S0']})
first = ep26.groupby('pa').cumcount().to_numpy() == 0
g2 = []
for k, p in PRED.items():
    g2.append({'모델': k, 'MSE': np.mean((G26 - p) ** 2), '보정 기울기': np.polyfit(p, G26, 1)[0], '평균 예측': p.mean(), '평균 G': G26.mean()})
for k in FQ:      # V(s_0) = Σ μ̂ Q (타석 첫 투구) vs 관측 타석 return
    V0 = (MU26[first] * FQ[k][first]).sum(1)
    g2.append({'모델': f'FQE {k} V(s0)', 'MSE': np.mean((G26[first] - V0) ** 2), '평균 예측': V0.mean(), '평균 G': G26[first].mean()})
for a, b_ in (('FQE S1', 'FQE S0'), ('FQE S2', 'FQE S1'), ('FQE S2', 'FQE S0'), ('FQE S0', 'MC Q S0'), ('FQE S1', 'MC Q S1'), ('FQE S0', 'MC V(s) S0')):
    d = (G26 - PRED[a]) ** 2 - (G26 - PRED[b_]) ** 2
    bt = C.boot_mean(d, gg, B)
    g2.append({'모델': f'{a} − {b_} (MSE 차, 경기 군집)', 'MSE': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
g2 = pd.DataFrame(g2)
save(g2, 'g2_value.csv', index=False)
for _, r in g2.iterrows():
    log(f"  [2026 가치] {r['모델']} : MSE {r['MSE']:.6f}" + (f" [{r['lo']:.6f}, {r['hi']:.6f}]" if not pd.isna(r.get('lo', np.nan)) else '')
        + (f" 기울기 {r['보정 기울기']:.3f}" if not pd.isna(r.get('보정 기울기', np.nan)) else '') + (f" 평균 {r['평균 예측']:+.4f} vs G {r['평균 G']:+.4f}" if not pd.isna(r.get('평균 예측', np.nan)) else ''))
row = lambda nm: g2[g2['모델'] == nm].iloc[0]
G2_PASS = bool(row('FQE S1 − FQE S0 (MSE 차, 경기 군집)')['hi'] <= 0 or row('FQE S2 − FQE S0 (MSE 차, 경기 군집)')['hi'] <= 0) and \
    bool(row('FQE S2 − FQE S1 (MSE 차, 경기 군집)')['hi'] < 0)
log(f'G2 {"통과" if G2_PASS else "미통과"} (S1/S2 가 S0 보다 MSE 가 CI 상 같거나 낮음 + S2 가 S1 보다 CI 상 낮음)')
cal = []
for by in ('count', 'pt'):
    t = pd.DataFrame({by: ep26[by], 'G': G26, **{k: v for k, v in PRED.items() if k.startswith('FQE')}}).groupby(by).mean()
    t['n'] = ep26.groupby(by).size(); t.insert(0, '기준', by)
    cal.append(t.reset_index().rename(columns={by: '값'}))
save(pd.concat(cal), 'g2_calibration.csv', index=False)

# 배합 가치 (PDA) : 같은 상태에서 실제 구종 Q − Σ μ̂ Q. 카운트 × 구종 평균 · 경기 군집 CI (G2 결과와 함께 해석)
key_pda = 'S2' if G2_PASS else 'S1'
Qk = FQ[key_pda]
pda = Qk[np.arange(len(ep26)), y26] - (MU26 * Qk).sum(1)
real = G26 - (MU26 * Qk).sum(1)          # 실현 이득 : 실제 return − 모델 V(s). 모델 PDA 가 맞다면 칸 평균이 PDA 와 같아야 한다
P_ = pd.DataFrame({'count': ep26['count'], 'pt': y26, 'pda': pda, 'real': real, 'game': gg})
pr = []
for (c, a), x in P_.groupby(['count', 'pt']):
    if len(x) < (50 if SMOKE else 300):
        continue
    bt = C.boot_mean(x[['pda', 'real']].to_numpy(), x['game'].to_numpy(), 200 if not SMOKE else 30)
    lo, hi = C.ci(bt)
    pr.append({'count': f'{c // 3}-{c % 3}', '구종': C.PT_GROUPS[a], 'n': len(x), '모델 PDA(실점/투구, +투수 유리)': x['pda'].mean(),
               '실현 이득': x['real'].mean(), '실현_lo': lo[1], '실현_hi': hi[1], '실현 CI가 0 포함': lo[1] <= 0 <= hi[1]})
pr = pd.DataFrame(pr)
save(pr, f'pda_count_pitch_{key_pda}.csv', index=False)
w_ = pr['n'].to_numpy()
r_cells = np.corrcoef(pr['모델 PDA(실점/투구, +투수 유리)'], pr['실현 이득'])[0, 1]
log(f'배합 가치 (FQE {key_pda}, 2026) : 칸 {len(pr)} | 모델 PDA 칸 평균 범위 {pr.iloc[:, 3].min():+.4f}~{pr.iloc[:, 3].max():+.4f} | '
    f'실현 이득 CI 가 0 을 벗어난 칸 {(~pr["실현 CI가 0 포함"]).sum()} | 칸 단위 상관(모델 PDA, 실현) {r_cells:+.3f} | 투구별 PDA sd {pda.std():.4f} vs return sd {G26.std():.3f}')
RES['pda_cell_corr'] = r_cells

# ---------------------------------------------------------------------------
# 5. 볼배합 탭 대체 비교
# ---------------------------------------------------------------------------
tok26 = PL.load_tokens(C.TEST_YEAR, SMOKE)
meta = {2025: C.doc_meta(tok25), 2026: C.doc_meta(tok26)}
O25z = collect(best_m, PK25, len(ep25), zero=True)                  # 투수 효과를 끈 공통 모델 (투수 식별 정보가 입력에 없게)
O26z = collect(best_m, PK26, len(ep26), zero=True)


def doc_vectors(df, O, n_doc):
    d = df['doc'].to_numpy()
    soft = (O['post'][:, :, None] * np.eye(A_, dtype=np.float32)[df['pt'].to_numpy()][:, None, :]).reshape(len(df), -1)
    out = {}
    for nm, X in (('IOHMM belief 평균', O['bel']), ('IOHMM 상태×구종', soft)):
        V = np.zeros((n_doc, X.shape[1]))
        np.add.at(V, d, X)
        V /= np.maximum(np.bincount(d, minlength=n_doc), 1)[:, None]
        out[nm] = V
    return out


VEC = {y: doc_vectors(df, O, len(meta[y])) for y, df, O in ((2025, ep25, O25z), (2026, ep26, O26z))}
for y in VEC:
    VEC[y]['IOHMM belief+상태×구종'] = np.hstack([VEC[y]['IOHMM belief 평균'], VEC[y]['IOHMM 상태×구종']])
npz1 = os.path.join(PL.CACHE, f'p1_vectors{SUF}.npz')
if os.path.exists(npz1):
    z = np.load(npz1)
    for nm in ('구종비율', 'doc2vec_mix'):
        for y in (2025, 2026):
            if f'{nm}_{y}' in z:
                VEC[y][nm] = z[f'{nm}_{y}']
npz2 = os.path.join(PL.CACHE, 'p2_context_vectors_norep_ep12p2.npz')
if os.path.exists(npz2) and not SMOKE:
    z = np.load(npz2)
    VEC[2025]['TF 문맥(운영 설정)'], VEC[2026]['TF 문맥(운영 설정)'] = z['h2025'], z['h2026']
MIN_G = 2 if SMOKE else 5
auth, ranks = [], {}
for nm, V in VEC[2026].items():
    if np.all(V.std(0) < 1e-6):
        log(f'  {nm} : 경기 간 변동 없음 -> 제외'); continue
    rank, qp, ncand, _ = C.authorship_ranks(V, meta[2026], MIN_G)
    ranks[nm] = rank
    bt = C.boot_mean((rank <= 1).astype(float), qp, B)
    auth.append({'방법': nm, '쿼리': len(rank), '후보': ncand, 'top1': (rank <= 1).mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1], 'top10': (rank <= 10).mean()})
for base in ('TF 문맥(운영 설정)', '구종비율'):
    if base in ranks:
        for nm in [k for k in ranks if k.startswith('IOHMM')]:
            d = (ranks[nm] <= 1).astype(float) - (ranks[base] <= 1)
            bt = C.boot_mean(d, qp, B)
            auth.append({'방법': f'{nm} − {base}', 'top1': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
auth = pd.DataFrame(auth)
save(auth, 'replace_game_authorship.csv', index=False)
for r in auth.itertuples():
    log(f'  [경기 지문 · 저자 식별 top1] {r.방법} : {C.fmt_ci(r.top1, r.lo, r.hi, 3)}')

# 2025→2026 자기 일치 (P1 style 과 같은 규칙 : 각 시즌 2·MIN_G 경기 이상, 2025 기준 표준화, 코사인 최근접)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def season(V, m):
    return pd.DataFrame(V[m.index], index=m['pitcher'].to_numpy()).groupby(level=0).mean()


c25, c26 = meta[2025]['pitcher'].value_counts(), meta[2026]['pitcher'].value_counts()
yy = np.array(sorted(set(c25[c25 >= 2 * MIN_G].index) & set(c26[c26 >= 2 * MIN_G].index)))
# 투수 효과 벡터 : 2025 = 학습 효과, 2026 = 전역 모수 고정 · 2026 전체로 효과만 재추정 (doc2vec 추론과 같은 방식)
PID26 = {p: i for i, p in enumerate(np.sort(ep26['pitcher'].unique()))}
PK26b = pack(ep26, PID26)
eff26, _, _ = fit(K_BEST, lam=LAM, pk_tr=PK26b, pk_ho=None, tag='2026 투수 효과 재추정', max_ep=8 if not SMOKE else 3,
                  only_effects=True, init=best_m, NP_=len(PID26))
effv = lambda m, ids, pid: np.hstack([m.v.detach().cpu().numpy()[[pid[p] for p in ids]].reshape(len(ids), -1),
                                      m.u.detach().cpu().numpy()[[pid[p] for p in ids]].reshape(len(ids), -1),
                                      m.w.detach().cpu().numpy()[[pid[p] for p in ids]]])
yy_e = np.array([p for p in yy if p in PID and p in PID26])
sm_rows, hits = [], {}
cands = {nm: (season(VEC[2025][nm], meta[2025]).loc[yy].to_numpy(), season(VEC[2026][nm], meta[2026]).loc[yy].to_numpy(), yy) for nm in VEC[2026]}
cands['IOHMM 투수 효과'] = (effv(best_m, yy_e, PID), effv(eff26, yy_e, PID26), yy_e)
for nm, (a, b_, ids) in cands.items():
    mu_, sd_ = a.mean(0), a.std(0) + 1e-9
    S = unit((b_ - mu_) / sd_) @ unit((a - mu_) / sd_).T
    hit = (S.argmax(1) == np.arange(len(ids))).astype(float)
    hits[nm] = (hit, ids)
    bt = C.boot_mean(hit, ids, B)
    sm_rows.append({'방법': nm, '투수': len(ids), '자기 일치 top1': hit.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
if 'doc2vec_mix' in hits:
    for nm in [k for k in hits if k.startswith('IOHMM')]:
        h1_, ids1 = hits[nm]; h2_, ids2 = hits['doc2vec_mix']
        com = np.intersect1d(ids1, ids2)
        d = h1_[np.searchsorted(ids1, com)] - h2_[np.searchsorted(ids2, com)]
        bt = C.boot_mean(d, com, B)
        sm_rows.append({'방법': f'{nm} − doc2vec_mix', '투수': len(com), '자기 일치 top1': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
sm = pd.DataFrame(sm_rows)
save(sm, 'replace_similar_selfmatch.csv', index=False)
for r in sm_rows:
    log(f"  [닮은 투수 · 2025→2026 자기 일치] {r['방법']} (투수 {r['투수']}) : {C.fmt_ci(r['자기 일치 top1'], r['lo'], r['hi'], 3)}")

# 운영 비용 추정 : CPU 로 2026 전체 filtering 추론
if DEV.type != 'cpu':
    PKc = pack(ep26, dev=torch.device('cpu'))
    mc_ = copy.deepcopy(best_m).cpu()
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, PKc['npa'], 4096):
            sl = slice(s, s + 4096)
            mc_(PKc['X'][sl], PKc['A'][sl], PKc['M'][sl], PKc['P'][sl], keep=True)
    TIMES[f'IOHMM K={K_BEST} 2026 추론 (cpu)'] = time.time() - t0
n_pitch_pub = int((ep26.groupby('pitcher').size() >= 300).sum())
TIMES['배합 가치 JSON 추정 크기 KB (투수 300구+ × 12카운트 × 10구종 × 3값)'] = n_pitch_pub * 12 * 10 * 3 * 7 / 1024
tm = pd.DataFrame([{'단계': k, '값': round(v, 2)} for k, v in TIMES.items()] + [{'단계': '장치', '값': str(DEVINFO)}])
save(tm, 'timing.csv', index=False)
for r in tm.itertuples():
    log(f'  [시간] {r.단계} : {r.값}')
save(pd.DataFrame([{'G1': G1_PASS, 'G2': G2_PASS, 'K': K_BEST, 'λ': LAM}]), 'gates.csv', index=False)
log('끝')
