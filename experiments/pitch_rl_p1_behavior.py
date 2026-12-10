"""
Pitch Language Lab v3.0 검토 P1 — 행동 기준선 (B0~B3 · Transformer) · SII · MC 가치 (seed 42)

실행 : python experiments/pitch_rl_p1_behavior.py [--smoke] [--device auto|cpu|cuda|mps]
  (먼저 pitch_rl_p0_reward.py. Transformer 비교는 outputs/pitch_lang/cache/p2_model*.pt 가 있어야 한다)
- 행동 = 다음 투구의 병합 구종 10종, 투구 직전 정보만. 학습 2025 (마지막 2주 = 튜닝), 평가 2026 episode 투구
  B0 투수 빈도 (리그 빈도로 수축) · B1 투수 × 카운트 (리그 × 카운트로 수축, 기존 M1 재현)
  B2 = 기존 M2 (투수 × 카운트 × 직전 구종, 리그 n-gram 사전분포. P0 캐시 재사용)
  B3 LightGBM : 상황 · 직전 2구 구종 · 직전 반응 · 타자 성향 · 투수 직전 시즌 구종 비율 (CPU 멀티스레드)
  TF  : 기존 Transformer (경기 단위 이력). 레퍼토리 입력 판(실험 43.9%) · 입력 없음 12ep 판(운영 설정)
- SII (bits) = 투수별 (B1 − 이력 모델) 로그손실 / ln2. 운영 '다음 공 예측도'(TF 퍼플렉시티의 구종 구성 보정 잔차)와 비교
- MC 가치 : LightGBM 회귀로 타석 return G_t 예측. S0 카운트 · 아웃 · 주자 + 행동, S1 = S0 + 이력 · 레퍼토리. 경기 군집 CI
출력 : outputs/pitch_rl/p1/ , 캐시 outputs/pitch_rl/cache/p1_*.npz (P2 의 μ̂)
"""
import _root  # noqa: F401
import argparse, os, sys, time, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from scipy import stats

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
OUT = os.path.join(C.ROOT_OUT, 'p1', *(['smoke'] if SMOKE else []))
log = C.Logger(OUT)
DEV, DEVINFO = C.pick_device(ARGS.device, log=log)
B = 50 if SMOKE else 1000
NPT = C.N_PT
KEY = ['game_pk', 'at_bat_number', 'pitch_number']
LN2 = np.log(2)
TIMES = {}


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


def nll_of(p):
    return -np.log(np.clip(p, 1e-12, 1))


log('시작', 'smoke' if SMOKE else 'full')

# ---------------------------------------------------------------------------
# 1. 데이터
# ---------------------------------------------------------------------------
ep25 = PL.add_prev(C.load_episodes(C.TRAIN_YEAR, SMOKE), cols=('pt', 'resp'))
ep26 = PL.add_prev(C.load_episodes(C.TEST_YEAR, SMOKE), cols=('pt', 'resp'))
tok24 = PL.load_tokens(2024, SMOKE)
tok25 = PL.load_tokens(C.TRAIN_YEAR, SMOKE)
tok26 = PL.load_tokens(C.TEST_YEAR, SMOKE)
ho25 = C.holdout_mask(ep25)
tr25 = ~ho25
# 2026 episode 행 -> 토큰 표 행 (P0 n-gram 캐시 · TF 예측 정렬용)
tok26['row'] = np.arange(len(tok26))
ep26 = ep26.merge(tok26[KEY + ['row']], on=KEY, how='left')
assert ep26['row'].notna().all()
log(f'2025 episode 투구 {len(ep25):,} (튜닝 {ho25.sum():,}) | 2026 {len(ep26):,} (토큰 {len(tok26):,} 중 {len(ep26) / len(tok26):.1%})')


# ---------------------------------------------------------------------------
# 2. B0 · B1 (빈도) — 2025 학습분으로 수축 강도 튜닝, 2026 은 2025 전체로 다시 센다
# ---------------------------------------------------------------------------
def freq_tables(df, pid):
    P = np.zeros((len(pid) + 1, 12, NPT))
    ix = df['pitcher'].map(pid).fillna(len(pid)).astype(int).to_numpy()
    np.add.at(P, (ix, df['count'].to_numpy(), df['pt'].to_numpy()), 1)
    P[len(pid)] = 0                                   # 미등록 투수 = 기록 없음
    L = P.sum(0)
    return P, L


def freq_predict(P, L, pid, df, a0, a1):
    ix = df['pitcher'].map(pid).fillna(len(pid)).astype(int).to_numpy()
    c = df['count'].to_numpy()
    L0 = (L[c] + 0.5) / (L[c].sum(1, keepdims=True) + 0.5 * NPT)            # 리그 × 카운트 (= M0)
    Lg = L.sum(0) / L.sum()
    Pp = P[ix].sum(1)
    b0 = (Pp + a0 * Lg) / (Pp.sum(1, keepdims=True) + a0)
    Pc = P[ix, c]
    b1 = (Pc + a1 * L0) / (Pc.sum(1, keepdims=True) + a1)
    return b0, b1, L0


pid = {p: i for i, p in enumerate(pd.unique(pd.concat([tok25['pitcher'], tok26['pitcher']])))}
P_tr, L_tr = freq_tables(tok25[~C.holdout_mask(tok25)], pid)
yh = ep25['pt'].to_numpy()[ho25]
best = {}
for name, idx in (('B0', 0), ('B1', 1)):
    res = []
    for a in (1, 5, 20, 80, 320, 1280):
        p = freq_predict(P_tr, L_tr, pid, ep25[ho25], a, a)[idx]
        res.append((nll_of(p[np.arange(len(yh)), yh]).mean(), a))
    best[name] = min(res)[1]
    log(f'  {name} 홀드아웃 로그손실 :', ', '.join(f'a={a} {v:.4f}' for v, a in res))
B1_HO = best['B1']
best['B1'] = 5     # 기존 M1 설정 (pitch_lang_p0_ngram : M2 기준 튜닝 a1=5). 홀드아웃(같은 시즌)만 보면 a=1~5 가 거의 같다
log(f'빈도 기준선 수축 강도 : B0 a={best["B0"]} (홀드아웃), B1 a=5 (기존 M1 과 같게. 홀드아웃 최적 {B1_HO})')
P_all, L_all = freq_tables(tok25, pid)
b0_26, b1_26, m0_26 = freq_predict(P_all, L_all, pid, ep26, best['B0'], best['B1'])
b0_ho, b1_ho, _ = freq_predict(P_tr, L_tr, pid, ep25[ho25], best['B0'], best['B1'])
y26 = ep26['pt'].to_numpy()
ar26 = np.arange(len(y26))
PROB = {'B0': b0_26, 'B1': b1_26}                  # 2026 전체 분포 (B0 · B1 · B3)
PT = {'B0': b0_26[ar26, y26], 'B1': b1_26[ar26, y26]}   # 2026 정답 확률
HIT = {k: (v.argmax(1) == y26) for k, v in PROB.items()}

# B2 = 기존 M2 (P0 n-gram 캐시, 같은 토큰 행) · 재현 점검용 M1
p0 = pd.read_parquet(os.path.join(PL.CACHE, f'p0_pred_pt{SUF}.parquet'))
assert len(p0) == len(tok26)
rows = ep26['row'].to_numpy().astype(int)
PT['B2'] = p0['M2_p'].to_numpy()[rows]; HIT['B2'] = p0['M2_hit'].to_numpy()[rows].astype(bool)
m1_cache_all = nll_of(p0['M1_p'].to_numpy()).mean()
log(f'재현 점검 B1 : 2026 episode 투구 로그손실 {nll_of(PT["B1"]).mean():.4f} vs 기존 M1 (같은 행) {nll_of(p0["M1_p"].to_numpy()[rows]).mean():.4f} · 기존 M1 전체 토큰 {m1_cache_all:.4f}')


# ---------------------------------------------------------------------------
# 3. B3 LightGBM
# ---------------------------------------------------------------------------
def rep_feats(prev):
    a = prev.groupby('pitcher')['pt'].value_counts().unstack(fill_value=0).reindex(columns=range(NPT), fill_value=0)
    n = a.sum(1)
    share = a.div(n, axis=0)
    c = prev.groupby(['pitcher', 'count'])['pt'].value_counts().unstack(fill_value=0).reindex(columns=range(NPT), fill_value=0)
    nc = c.sum(1)
    sh = share.reindex(c.index.get_level_values(0)).to_numpy()
    cs = pd.DataFrame((c.to_numpy() + 5 * sh) / (nc.to_numpy()[:, None] + 5), index=c.index, columns=[f'rc{k}' for k in range(NPT)])
    share.columns = [f'rp{k}' for k in range(NPT)]
    share['rn'] = np.log1p(n)
    return share, cs


CAT_F = ['count', 'outs_when_up', 'runners', 'pt_m1', 'pt_m2', 'resp_m1', 'resp_m2']
NUM_F = ['platoon', 'p_hand', 'b_hand', 'tto', 'pitch_number', 'pnum', 'sdiff', 'inn', 'b_chase', 'b_whiff', 'b_zswing', 'b_ev', 'prior_pa']
REP_F = [f'rp{k}' for k in range(NPT)] + ['rn'] + [f'rc{k}' for k in range(NPT)]
F3 = CAT_F + NUM_F + REP_F


def with_rep(df, prev):
    share, cs = rep_feats(prev)
    x = df.join(share, on='pitcher')
    x = x.join(cs, on=['pitcher', 'count'])
    for k in range(NPT):     # 카운트 칸이 없으면 투수 전체 비율
        x[f'rc{k}'] = x[f'rc{k}'].fillna(x[f'rp{k}'])
    return x


X25 = with_rep(ep25, tok24)
X26 = with_rep(ep26, tok25)
for X in (X25, X26):
    for c in CAT_F:
        X[c] = X[c].astype(int) + 1          # LightGBM 범주는 0 이상 : 없음(−1) -> 0
LGB_P = dict(objective='multiclass', num_class=NPT, learning_rate=0.2 if SMOKE else 0.08, num_leaves=63, min_data_in_leaf=200,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=C.SEED, num_threads=0, verbose=-1)
t0 = time.time()
dtr = lgb.Dataset(X25.loc[tr25, F3], ep25.loc[tr25, 'pt'], categorical_feature=CAT_F, free_raw_data=False)
dva = lgb.Dataset(X25.loc[ho25, F3], ep25.loc[ho25, 'pt'], categorical_feature=CAT_F, reference=dtr)
b3 = lgb.train(LGB_P, dtr, 200 if SMOKE else 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
TIMES['B3 학습 (CPU LightGBM)'] = time.time() - t0
t0 = time.time()
b3_26 = b3.predict(X26[F3], num_iteration=b3.best_iteration)
TIMES['B3 2026 추론 (CPU)'] = time.time() - t0
b3_25 = b3.predict(X25[F3], num_iteration=b3.best_iteration)
b3_ho = b3_25[ho25]
log(f'B3 LightGBM : {b3.best_iteration} 라운드, 학습 {TIMES["B3 학습 (CPU LightGBM)"]:.0f}초, 2026 추론 {TIMES["B3 2026 추론 (CPU)"]:.1f}초')
PROB['B3'] = b3_26; PT['B3'] = b3_26[ar26, y26]; HIT['B3'] = b3_26.argmax(1) == y26
imp = pd.Series(b3.feature_importance('gain'), index=F3).sort_values(ascending=False)
save(imp.rename('gain').to_frame(), 'b3_importance.csv')
np.savez_compressed(os.path.join(C.CACHE, f'p1_b3_probs{SUF}.npz'), p25=b3_25.astype(np.float32), p26=b3_26.astype(np.float32))

# 홀드아웃 재현 (G1 의 validation 조건) : B3 − B1, B3 − B0
yh_ = ep25['pt'].to_numpy()[ho25]; arh = np.arange(len(yh_))
ho_rows = []
gh = ep25['pitcher'].to_numpy()[ho25]
for nm, pr in (('B0', b0_ho), ('B1', b1_ho), ('B3', b3_ho)):
    ho_rows.append({'모델': nm, '로그손실': nll_of(pr[arh, yh_]).mean(), '정확도': (pr.argmax(1) == yh_).mean()})
for nm, pr in (('B3 − B1', None),):
    d = nll_of(b3_ho[arh, yh_]) - nll_of(b1_ho[arh, yh_])
    bt = C.boot_mean(d, gh, B)
    ho_rows.append({'모델': nm, '로그손실': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
save(pd.DataFrame(ho_rows), 'behavior_holdout2025.csv', index=False)
log('2025 홀드아웃 :', '; '.join(f"{r['모델']} {r['로그손실']:.4f}" for r in ho_rows))


# ---------------------------------------------------------------------------
# 4. Transformer (기존 P2 캐시 모델) 2026 행별 예측
# ---------------------------------------------------------------------------
def tf_predict(model_file, extra_args):
    src = open(os.path.join('experiments', 'pitch_lang_p2_transformer.py'), encoding='utf-8').read()
    src = src[:src.index('ho = C.holdout_mask(tr)')]
    src = src.replace('ARGS = ap.parse_args()', f'ARGS = ap.parse_args({extra_args!r})')
    src = src.replace("LOG = open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8')", "LOG = open(os.devnull, 'w')")
    src = src.replace('os.makedirs(OUT, exist_ok=True)', '')
    src = src.replace('DEV = C.device()', 'DEV = _DEV')
    ns = {'__name__': 'tf_exec', '_DEV': DEV}
    exec(compile(src, 'pitch_lang_p2_transformer.py', 'exec'), ns)
    model = ns['PitchLM']().to(DEV)
    model.load_state_dict(torch.load(os.path.join(PL.CACHE, model_file), map_location=DEV))
    t0 = time.time()
    d, T, idx, _ = ns['tensors'](tok26, tok25)
    pred, H = ns['predict'](model, T, idx)
    C.sync(DEV)
    el = time.time() - t0
    order = tok26.sort_values(['doc', 't']).index.to_numpy()
    p = np.full(len(tok26), np.nan); p[order] = pred['p_pt']
    h = np.full(len(tok26), np.nan); h[order] = pred['hit_pt']
    del model, T
    if DEV.type == 'cuda':
        torch.cuda.empty_cache()
    return p, h, el


tf_files = {'TF': ('p2_model.pt', []), 'TF_ops': ('p2_model_norep_ep12p2.pt', ['--no-rep', '--max-ep', '12', '--patience', '2'])}
if SMOKE:
    tf_files = {'TF': ('p2_model.pt', [])}
TF_ALL = {}
for nm, (f, args) in tf_files.items():
    if not os.path.exists(os.path.join(PL.CACHE, f)):
        log(f'  {f} 없음 -> {nm} 비교 생략')
        continue
    p, h, el = tf_predict(f, args)
    TIMES[f'{nm} 2026 추론 ({DEV.type})'] = el
    ok = ~np.isnan(p)
    log(f'{nm} ({f}) 2026 전체 토큰 정확도 {np.nanmean(h):.4f} 로그손실 {nll_of(p[ok]).mean():.4f} (MAXLEN 밖 {(~ok).sum():,}) | 추론 {el:.1f}초 {DEV.type}')
    TF_ALL[nm] = p
    PT[nm] = p[rows]; HIT[nm] = h[rows] == 1

# ---------------------------------------------------------------------------
# 5. 2026 비교 (공통 표본 : 모든 모델 예측이 있는 episode 투구)
# ---------------------------------------------------------------------------
common = np.ones(len(ep26), bool)
for v in PT.values():
    common &= ~np.isnan(v)
grp = ep26['pitcher'].to_numpy()
NLL = {k: nll_of(v) for k, v in PT.items()}
rows_m = []
for k in PT:
    bl = C.boot_mean(NLL[k][common], grp[common], B); ba = C.boot_mean(HIT[k][common].astype(float), grp[common], B)
    rows_m.append({'모델': k, 'n': int(common.sum()), '로그손실': NLL[k][common].mean(), 'lo': C.ci(bl)[0], 'hi': C.ci(bl)[1],
                   '정확도': HIT[k][common].mean(), '정확도_lo': C.ci(ba)[0], '정확도_hi': C.ci(ba)[1]})
for a, b_ in (('B2', 'B1'), ('B3', 'B1'), ('B3', 'B2'), ('TF', 'B1'), ('TF', 'B3'), ('TF_ops', 'B3')):
    if a in NLL and b_ in NLL:
        d = NLL[a][common] - NLL[b_][common]
        bt = C.boot_mean(d, grp[common], B)
        rows_m.append({'모델': f'{a} − {b_}', 'n': int(common.sum()), '로그손실': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
# Brier · 보정 (전체 분포가 있는 모델)
for k in ('B0', 'B1', 'B3'):
    oh = np.eye(NPT)[y26]
    rows_m.append({'모델': f'{k} Brier', 'n': int(common.sum()), '로그손실': ((PROB[k] - oh) ** 2).sum(1)[common].mean()})
beh = pd.DataFrame(rows_m)
np.savez_compressed(os.path.join(C.CACHE, f'p1_nll26{SUF}.npz'), common=common, **{f'nll_{k}': v for k, v in NLL.items()}, **{f'hit_{k}': v for k, v in HIT.items()})
save(beh, 'behavior_2026.csv', index=False)
for r in rows_m:
    extra = f" 정확도 {r['정확도']:.4f}" if '정확도' in r and not pd.isna(r.get('정확도')) else ''
    log(f"  [2026] {r['모델']:>10} : {r['로그손실']:.4f}" + (f" [{r['lo']:.4f}, {r['hi']:.4f}]" if 'lo' in r and not pd.isna(r.get('lo')) else '') + extra)
# B3 보정 : 예측 확률 10분위별 관측 빈도
pp = b3_26[common].ravel(); yy = np.eye(NPT)[y26[common]].ravel()
q = np.minimum((pp * 10).astype(int), 9)
cal = pd.DataFrame({'구간': q, 'p': pp, 'y': yy}).groupby('구간').agg(n=('p', 'size'), 평균예측=('p', 'mean'), 관측=('y', 'mean'))
save(cal, 'b3_calibration.csv')

# ---------------------------------------------------------------------------
# 6. SII vs 운영 '다음 공 예측도'
# ---------------------------------------------------------------------------
MIN_P = 100 if SMOKE else 500
E = ep26[common].copy()
for k in NLL:
    E[f'nll_{k}'] = NLL[k][common]
half = (pd.to_datetime(E['game_date']) < pd.to_datetime(E['game_date']).quantile(0.5)).to_numpy()


def ops_flow(T, s_col):
    """운영 export 의 보정 지수 (TF 퍼플렉시티 ÷ 자기 카운트별 구종 비율 퍼플렉시티 회귀 잔차) 를 표본 T 에서 다시 계산"""
    c_pc = T.groupby(['pitcher', 'count', 'pt']).size()
    n_pc = T.groupby(['pitcher', 'count']).size()
    p_p = T.groupby('pitcher')['pt'].value_counts(normalize=True)
    num = c_pc.reindex(pd.MultiIndex.from_frame(T[['pitcher', 'count', 'pt']])).to_numpy() + 5 * p_p.reindex(pd.MultiIndex.from_frame(T[['pitcher', 'pt']])).to_numpy()
    den = n_pc.reindex(pd.MultiIndex.from_frame(T[['pitcher', 'count']])).to_numpy() + 5
    T = T.assign(s_mix=-np.log(num / den))
    g = T.groupby('pitcher')
    lt, lm = g[s_col].mean(), g['s_mix'].mean()
    b1_, b0_ = np.polyfit(lm, lt, 1)
    return np.exp(lt - (b0_ + b1_ * lm))


def indices(T):
    g = T.groupby('pitcher')
    out = pd.DataFrame({'n': g.size()})
    for k in ('B2', 'B3', 'TF', 'TF_ops'):
        if f'nll_{k}' in T:
            out[f'SII_{k}'] = (g['nll_B1'].mean() - g[f'nll_{k}'].mean()) / LN2
    tf_key = 'TF_ops' if 'nll_TF_ops' in T else 'TF'
    out['운영_예측도(flow)'] = ops_flow(T, f'nll_{tf_key}')
    out['운영_원지수(raw)'] = np.exp(g[f'nll_{tf_key}'].mean() - T.groupby('count')[f'nll_{tf_key}'].transform('mean').groupby(T['pitcher']).mean())
    return out


IDX = indices(E)
IDX['구종수(5%+)'] = E.groupby('pitcher')['pt'].apply(lambda x: (x.value_counts(normalize=True) >= 0.05).sum())
IDX['rv_per100'] = E.groupby('pitcher')['delta_pitcher_run_exp'].sum() / IDX['n'] * 100
IDX['RE288보상_per100'] = E.groupby('pitcher')['r'].sum() / IDX['n'] * 100
IDX = IDX[IDX['n'] >= MIN_P]
h1, h2 = indices(E[half]), indices(E[~half])
n1, n2 = E[half].groupby('pitcher').size(), E[~half].groupby('pitcher').size()
both = np.array(sorted(set(n1[n1 >= MIN_P // 2].index) & set(n2[n2 >= MIN_P // 2].index) & set(IDX.index)))
sii_cols = [c for c in IDX.columns if c.startswith('SII_') or c.startswith('운영_')]
sii_rows = []
for c in sii_cols:
    x = IDX[c].to_numpy()
    r_nt = stats.spearmanr(x, IDX['구종수(5%+)'])[0]
    bt = C.boot_stat(IDX.index.to_numpy(), lambda i: stats.spearmanr(x[i], IDX['구종수(5%+)'].to_numpy()[i])[0], B)
    a, b_ = h1.loc[both, c].to_numpy(), h2.loc[both, c].to_numpy()
    st = stats.spearmanr(a, b_)[0]
    bt2 = C.boot_stat(both, lambda i: stats.spearmanr(a[i], b_[i])[0], B)
    r_rv = stats.spearmanr(x, IDX['rv_per100'])[0]
    bt3 = C.boot_stat(IDX.index.to_numpy(), lambda i: stats.spearmanr(x[i], IDX['rv_per100'].to_numpy()[i])[0], B)
    sii_rows.append({'지표': c, '투수': len(IDX), 'ρ(구종 수)': r_nt, 'ρ(구종 수)_lo': C.ci(bt)[0], 'ρ(구종 수)_hi': C.ci(bt)[1],
                     '전·후반 안정성 ρ': st, '안정성_lo': C.ci(bt2)[0], '안정성_hi': C.ci(bt2)[1], '안정성 투수': len(both),
                     'ρ(run value/100)': r_rv, 'rv_lo': C.ci(bt3)[0], 'rv_hi': C.ci(bt3)[1],
                     'ρ(RE288 보상/100)': stats.spearmanr(x, IDX['RE288보상_per100'])[0], '중앙값': np.median(x)})
sii = pd.DataFrame(sii_rows)
save(sii, 'sii_vs_ops.csv', index=False)
save(IDX, 'sii_pitcher.csv')
for r in sii_rows:
    log(f"  {r['지표']:>16} : ρ(구종수) {r['ρ(구종 수)']:+.3f} [{r['ρ(구종 수)_lo']:+.3f}, {r['ρ(구종 수)_hi']:+.3f}] | 전·후반 안정성 {r['전·후반 안정성 ρ']:.3f} "
        f"[{r['안정성_lo']:.3f}, {r['안정성_hi']:.3f}] | ρ(rv) {r['ρ(run value/100)']:+.3f} | 중앙값 {r['중앙값']:.3f}")
# 같은 투수 표본에서 안정성 차이 (SII_B3 − 운영 flow), 쌍 부트스트랩
for c in [x for x in sii_cols if x != '운영_예측도(flow)']:
    a1_, b1_ = h1.loc[both, c].to_numpy(), h2.loc[both, c].to_numpy()
    a2_, b2_ = h1.loc[both, '운영_예측도(flow)'].to_numpy(), h2.loc[both, '운영_예측도(flow)'].to_numpy()
    bt = C.boot_stat(both, lambda i: stats.spearmanr(a1_[i], b1_[i])[0] - stats.spearmanr(a2_[i], b2_[i])[0], B)
    log(f'  안정성 차이 {c} − 운영 flow : {stats.spearmanr(a1_, b1_)[0] - stats.spearmanr(a2_, b2_)[0]:+.3f} [{C.ci(bt)[0]:+.3f}, {C.ci(bt)[1]:+.3f}]')

# ---------------------------------------------------------------------------
# 7. MC 가치 (H4) : G_t 회귀 · 즉시 보상(bandit) 비교
# ---------------------------------------------------------------------------
S0 = ['count', 'outs_when_up', 'runners', 'p_hand', 'b_hand', 'platoon']
S1 = S0 + ['pt_m1', 'pt_m2', 'resp_m1', 'resp_m2', 'pitch_number', 'tto', 'pnum', 'sdiff', 'inn', 'b_chase', 'b_whiff', 'b_zswing', 'b_ev'] + REP_F
REG_P = dict(objective='regression', learning_rate=0.1 if SMOKE else 0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, seed=C.SEED, num_threads=0, verbose=-1)
specs = {'V(s) S0 (행동 없음)': (S0, False, 'G'), 'Q S0 (+행동)': (S0, True, 'G'), 'Q S1 (+행동, +이력)': (S1, True, 'G'),
         'bandit S0 (+행동, 즉시 보상)': (S0, True, 'r')}
MC = {}
for nm, (feats, act, tgt) in specs.items():
    f = feats + (['pt'] if act else [])
    cats = [c for c in f if c in ('count', 'outs_when_up', 'runners', 'pt', 'pt_m1', 'pt_m2', 'resp_m1', 'resp_m2')]
    t0 = time.time()
    d1 = lgb.Dataset(X25.loc[tr25, f], ep25.loc[tr25, tgt], categorical_feature=cats, free_raw_data=False)
    d2 = lgb.Dataset(X25.loc[ho25, f], ep25.loc[ho25, tgt], categorical_feature=cats, reference=d1)
    m = lgb.train(REG_P, d1, 200 if SMOKE else 3000, valid_sets=[d2], callbacks=[lgb.early_stopping(100, verbose=False)])
    MC[nm] = m.predict(X26[f], num_iteration=m.best_iteration)
    TIMES[f'MC {nm} 학습 (CPU)'] = time.time() - t0
    log(f'  MC {nm} : {m.best_iteration} 라운드 {time.time() - t0:.0f}초')
G26 = ep26['G'].to_numpy()
gg = ep26['game_pk'].to_numpy()
mc_rows = [{'모델': '상수 (2025 평균)', 'MSE': np.mean((G26 - ep25.loc[tr25, 'G'].mean()) ** 2)},
           {'모델': 'RE 표만 (G ≈ 0)', 'MSE': np.mean(G26 ** 2)}]
for nm in ('V(s) S0 (행동 없음)', 'Q S0 (+행동)', 'Q S1 (+행동, +이력)'):
    e = (G26 - MC[nm]) ** 2
    slope = np.polyfit(MC[nm], G26, 1)[0]
    mc_rows.append({'모델': nm, 'MSE': e.mean(), '보정 기울기': slope, '평균 예측': MC[nm].mean(), '평균 G': G26.mean()})
for a, b_ in (('Q S0 (+행동)', 'V(s) S0 (행동 없음)'), ('Q S1 (+행동, +이력)', 'Q S0 (+행동)')):
    d = (G26 - MC[a]) ** 2 - (G26 - MC[b_]) ** 2
    bt = C.boot_mean(d, gg, B)
    mc_rows.append({'모델': f'{a} − {b_} (MSE 차, 경기 군집)', 'MSE': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
mc = pd.DataFrame(mc_rows)
save(mc, 'mc_value.csv', index=False)
for r in mc_rows:
    log(f"  [MC 2026] {r['모델']} : MSE {r['MSE']:.6f}" + (f" [{r['lo']:.6f}, {r['hi']:.6f}]" if 'lo' in r else '') + (f" 보정기울기 {r['보정 기울기']:.3f}" if '보정 기울기' in r else ''))
# 보정 : 카운트별 · 구종별 평균 예측 vs 평균 G
cal_rows = []
for by in ('count', 'pt'):
    t = pd.DataFrame({by: ep26[by], 'G': G26, 'S0': MC['Q S0 (+행동)'], 'S1': MC['Q S1 (+행동, +이력)']}).groupby(by).mean()
    t['n'] = ep26.groupby(by).size(); t.insert(0, '기준', by)
    cal_rows.append(t.reset_index().rename(columns={by: '값'}))
save(pd.concat(cal_rows), 'mc_calibration.csv', index=False)
np.savez_compressed(os.path.join(C.CACHE, f'p1_mc{SUF}.npz'), **{k.split(' ')[0] + '_' + k.split(' ')[1]: v.astype(np.float32) for k, v in MC.items()})
# bandit vs return : 같은 카운트 안 구종 가치 순위 (2025 전체, 칸 n ≥ 300)
A = ep25.groupby(['count', 'pt']).agg(n=('r', 'size'), 즉시보상=('r', 'mean'), return_=('G', 'mean'))
A = A[A['n'] >= (60 if SMOKE else 300)].reset_index()
rk = []
for c, x in A.groupby('count'):
    if len(x) >= 3:
        rk.append({'count': c, '구종 수': len(x), 'Spearman(즉시, return)': stats.spearmanr(x['즉시보상'], x['return_'])[0],
                   '1위 같음': x['즉시보상'].idxmax() == x['return_'].idxmax()})
rk = pd.DataFrame(rk)
save(A, 'bandit_vs_return_cells.csv', index=False)
save(rk, 'bandit_vs_return_rank.csv', index=False)
log(f"bandit vs return (2025, 카운트 {len(rk)}) : 순위상관 중앙값 {rk['Spearman(즉시, return)'].median():.3f}, 1위 같은 카운트 {rk['1위 같음'].mean():.2f}")
save(pd.DataFrame([{'단계': k, '초': round(v, 2)} for k, v in TIMES.items()] + [{'단계': '장치', '초': str(DEVINFO)}]), 'timing.csv', index=False)
log('끝')
