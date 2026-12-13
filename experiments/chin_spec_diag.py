"""CHIN 사양 충실 재실행 : 운영 LGBM v4 를 넘지 못한 원인 진단 (새 CHIN 학습 없음).
저장된 체크포인트 (outputs/chin_spec/ckpt) 와 캐시만 쓴다. LightGBM 은 분해용으로 v4 하이퍼파라미터 그대로 다시 적합한다 (seed 42).
진단
  1. LGBM 격차 분해 : 목표 (캐시 y3 / 창별 y3) × 입력 (캐시 특성 / 창별 특성) 2×2, final 창
  2. 목표 비교 : 캐시 y3 대 창별 y3 (학습 행)
  3. 모델 간 그룹 점수 일치도 (final va 그룹)
  4. 잡음 천장 : va whiff% 절반 나눔 신뢰도, 학습기간 whiff% 기준선
  5. 검정력 : bootstrap CI 폭 → 최소 검출 차이
  6. 구종별 ρ
실행 : python experiments/chin_spec_diag.py
산출 : outputs/chin_spec/diag/*.csv
"""
import os
import sys

sys.argv = [sys.argv[0], '--part', 'unit', '--device', 'auto']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chin_spec_experiment as X  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

D, log, SEED = X.D, X.log, 42
OUT = os.path.join(X.OUT, 'diag')
os.makedirs(OUT, exist_ok=True)
sr = lambda a, b: float(stats.spearmanr(a, b, nan_policy='omit').statistic)


def save(df, name, index=True):
    df.to_csv(os.path.join(OUT, name), index=index, encoding='utf-8-sig')
    log(f'{name}\n' + df.round(4).to_string())


X.data()
fw, wc = X.W('final'), X.ctx('final')
g = wc.ev_groups
FR = X.FR
d25 = FR[2025]
ev = wc.ev_all                                                        # va 전체 투구 (waste 포함, Groups 가 점수에서만 제외)
v4 = D.v4()

# ---------------------------------------------------------------------------
# 1 · 2. 목표 × 입력 분해
# ---------------------------------------------------------------------------
T = d25[d25['split'].isin(['tr', 'es']) & d25['y3'].notna()].copy()
yw = pd.concat([fw.fit, fw.es]).set_index('key')['y']
T['y_win'] = yw.reindex(T['key'].to_numpy()).to_numpy()
T = T[T['y_win'].notna()]
log(f'학습 행 {len(T):,} (캐시 y3 · 창별 y3 둘 다 있음)')

raw25 = pd.read_parquet(os.path.join(D.CACHE, 'frame_2025.parquet'), columns=v4.input_features)
mf = lambda keys: v4.model_frame(raw25.loc[keys - 2025 * 10_000_000])
mf_T, mf_ev = mf(T['key'].to_numpy()), mf(ev['key'].to_numpy())
np_T, np_ev = fw.np_nan(T), fw.np_nan(ev)

ip = T['y3'] > 0
cmp_y = pd.DataFrame({
    '행 수': [len(T), int(ip.sum())],
    'corr(캐시 y3, 창별 y3)': [float(np.corrcoef(T['y3'], T['y_win'])[0, 1]), float(np.corrcoef(T.loc[ip, 'y3'], T.loc[ip, 'y_win'])[0, 1])],
    '캐시 y3 평균': [T['y3'].mean(), T.loc[ip, 'y3'].mean()], '창별 y3 평균': [T['y_win'].mean(), T.loc[ip, 'y_win'].mean()],
    '캐시 y3 sd': [T['y3'].std(), T.loc[ip, 'y3'].std()], '창별 y3 sd': [T['y_win'].std(), T.loc[ip, 'y_win'].std()],
    '0 일치율': [float(((T['y3'] == 0) == (T['y_win'] == 0)).mean()), np.nan]}, index=['학습 행 전체', '캐시 y3 > 0 (타구)'])
save(cmp_y, 'target_compare.csv')

z = np.load(os.path.join(X.OUT, 'repro_preds.npz'))
v4s = pd.Series(z['lgbm_v4_2025'], index=2025 * 10_000_000 + z['index_2025'])
pred = {'운영 v4 (저장 예측)': v4s.reindex(ev['key'].to_numpy()).to_numpy()}
p = v4.lgbm.get_params()
fits = {'A 캐시 특성 · 캐시 y3': ('cache', 'y3'), 'B 캐시 특성 · 창별 y3': ('cache', 'y_win'),
        'C 창별 특성 · 캐시 y3': ('win', 'y3'), 'D 창별 특성 · 창별 y3 (재학습 LGBM)': ('win', 'y_win')}
for nm, (feat, tgt) in fits.items():
    y = T[tgt].to_numpy()
    if feat == 'cache':
        m = lgb.LGBMRegressor(**p).fit(mf_T, y)
        pred[nm] = m.predict(mf_ev)
    else:
        m = D.LGBMMSE(8).fit(np_T, y)
        pred[nm] = m.predict(np_ev)
    log(f'{nm} 적합')

# CHIN 후보 (체크포인트 로드, 학습 없음)
REG = X.REG
chin = {}
for st in ('E10s', 'E11in', 'E12', 'E14', 'E16_E12', 'E18'):
    cfg = REG.get('final_v3', {}).get(st)
    if cfg:
        chin[f'CHIN {st}'] = cfg
if 'E19' in REG.get('selected', {}):
    chin['CHIN E19'] = REG['selected']['E19']
for nm, cfg in chin.items():
    c = X.chin_cand(nm, 'final', cfg, 'CHIN')
    pred[nm] = c.predict_df(ev)
    log(f'{nm} 예측')

S = {k: g.means(-v) for k, v in pred.items()}
rows = []
for k, s in S.items():
    r = g.metrics(-pred[k])
    rows.append({'모델': k, 'ρ whiff%': r['rho'], 'ρ xwOBAcon': r['rho_xw'], 'macro ρ': r['rho_macro'], '투수 ρ': r['rho_pitcher']})
save(pd.DataFrame(rows).set_index('모델'), 'decomp_rho.csv')

# paired bootstrap (투수 군집)
pits = np.unique(g.pitcher)
gidx = {q: np.where(g.pitcher == q)[0] for q in pits}
rng = np.random.default_rng(SEED)
A, B_, C, Dk = list(fits)
v4k = '운영 v4 (저장 예측)'
pairs = [(v4k, A), (A, B_), (A, C), (A, Dk), (C, Dk), (B_, Dk), (v4k, Dk)] + [(k, v4k) for k in S if k.startswith('CHIN')] + \
        [(k, Dk) for k in S if k.startswith('CHIN')] + [(k, A) for k in S if k.startswith('CHIN')]
base = {k: sr(v, g.wr) for k, v in S.items()}
boot = {pq: [] for pq in pairs}
for _ in range(1000):
    ix = np.concatenate([gidx[q] for q in rng.choice(pits, len(pits))])
    rr = {k: sr(v[ix], g.wr[ix]) for k, v in S.items()}
    for a, b in pairs:
        boot[(a, b)].append(rr[a] - rr[b])
bt = pd.DataFrame([{'A': a, 'B': b, 'Δρ (A−B)': base[a] - base[b], 'CI 하한': float(np.quantile(v, .025)), 'CI 상한': float(np.quantile(v, .975)),
                    'CI 반폭': float((np.quantile(v, .975) - np.quantile(v, .025)) / 2)} for (a, b), v in boot.items()])
save(bt, 'decomp_bootstrap.csv', index=False)

# ---------------------------------------------------------------------------
# 3. 일치도
# ---------------------------------------------------------------------------
keys = list(S)
agree = pd.DataFrame([[sr(S[a], S[b]) for b in keys] for a in keys], index=keys, columns=keys)
save(agree, 'agreement.csv')
# v4 대비 순위 차이가 큰 그룹이 whiff% 와 어떤 관계인지 : 잔차 진단
rk = lambda s: stats.rankdata(s) / len(s)
wr_r = rk(g.wr)
res = pd.DataFrame({k: [float(np.mean(np.abs(rk(S[k]) - wr_r))), float(np.corrcoef(rk(S[k]) - rk(S[v4k]), wr_r - rk(S[v4k]))[0, 1])]
                    for k in keys if k != v4k}, index=['평균 |순위 오차|', 'corr(v4 대비 순위 이동, v4 의 남은 오차)']).T
save(res, 'rank_shift.csv')

# ---------------------------------------------------------------------------
# 4. 잡음 천장 · 기준선
# ---------------------------------------------------------------------------
key_g = ev['pitcher'].astype('int64').astype(str).to_numpy() + '|' + ev['pt'].to_numpy()
gk = pd.Series(np.arange(g.G), index=[f'{a}|{b}' for a, b in zip(g.pitcher, g.pt)])
code = gk.reindex(key_g).to_numpy()
okc = np.isfinite(code)
sw, wh = ev['swing'].to_numpy(float), ev['whiff'].to_numpy(float)
halves = []
for rep in range(20):
    h = np.random.default_rng(SEED + rep).random(len(ev)) < 0.5
    wr_h = []
    for m in (h, ~h):
        mm = okc & m
        s_ = np.bincount(code[mm].astype(int), weights=sw[mm], minlength=g.G)
        w_ = np.bincount(code[mm].astype(int), weights=wh[mm], minlength=g.G)
        wr_h.append(np.where(s_ > 0, w_ / np.maximum(s_, 1), np.nan))
    r = sr(*wr_h)
    halves.append(r)
r_half = float(np.mean(halves))
rel = 2 * r_half / (1 + r_half)
trp = d25[d25['split'].isin(['tr', 'es'])]
tk = trp['pitcher'].astype('int64').astype(str).to_numpy() + '|' + trp['pt'].to_numpy()
tg = pd.DataFrame({'k': tk, 'sw': trp['swing'].to_numpy(float), 'wh': trp['whiff'].to_numpy(float)}).groupby('k').sum()
tr_wr = (tg['wh'] / tg['sw'].where(tg['sw'] > 0)).reindex(gk.index).to_numpy()
okt = np.isfinite(tr_wr)
ceil = pd.DataFrame({'값': {
    'va 그룹 수': g.G, 'va 스윙 수 중앙값 (그룹)': float(np.median(np.bincount(code[okc].astype(int), weights=sw[okc], minlength=g.G))),
    '절반 나눔 ρ (20회 평균)': r_half, 'Spearman-Brown 신뢰도': rel, '도달 가능 ρ 상한 ≈ √신뢰도': float(np.sqrt(rel)),
    '학습기간 whiff% → va whiff% ρ': sr(tr_wr[okt], g.wr[okt]), '학습기간 whiff% 있는 그룹': int(okt.sum()),
    '운영 v4 ρ (같은 그룹)': sr(S[v4k][okt], g.wr[okt]),
    'E14 ρ (같은 그룹)': sr(S['CHIN E14'][okt], g.wr[okt]) if 'CHIN E14' in S else np.nan}})
save(ceil, 'noise_ceiling.csv')

# ---------------------------------------------------------------------------
# 5. 검정력 : 최소 검출 차이 (양측 5%, 검정력 80%) ≈ 2.8 × SE, SE ≈ CI 반폭 / 1.96
# ---------------------------------------------------------------------------
fb = pd.read_csv(os.path.join(X.OUT, 'tables', 'final_bootstrap_rho.csv'), encoding='utf-8-sig')
fb['반폭'] = (fb['CI 상한'] - fb['CI 하한']) / 2
grp = {'CHIN vs LGBM MSE': fb[(fb['B'] == 'LightGBM MSE') & ~fb['A'].str.startswith(('LightGBM', 'E13 · LightGBM', '참고'))],
       'CHIN vs 운영 v4': fb[fb['B'].str.startswith('참고 · LGBM v4')],
       'CHIN 내부 검정': fb[~fb['B'].str.startswith(('LightGBM', '참고'))]}
pw = pd.DataFrame({k: {'쌍 수': len(v), 'CI 반폭 중앙값': float(v['반폭'].median()), '최소 검출 차이 (80%)': float(v['반폭'].median() / 1.96 * 2.8)}
                   for k, v in grp.items()}).T
save(pw, 'power.csv')

# 창 간 변동 : 재학습 LGBM MSE 의 outer 창별 ρ
ow = {w: X.lgbm_eval(w, 'mse')['rho'] for w in X.OUTER}
save(pd.DataFrame({'LGBM MSE ρ': ow}), 'outer_lgbm.csv')

# ---------------------------------------------------------------------------
# 6. 구종별 ρ
# ---------------------------------------------------------------------------
pts = [t for t in np.unique(g.pt) if (g.pt == t).sum() >= 15]
pt_tab = pd.DataFrame({k: {t: sr(S[k][g.pt == t], g.wr[g.pt == t]) for t in pts} for k in S})
pt_tab['그룹 수'] = [int((g.pt == t).sum()) for t in pts]
save(pt_tab, 'by_pitch_type.csv')
# 구종 간 평균 차이 (그룹 ρ 중 구종 간 성분)
between = pd.DataFrame({k: {'구종 평균 점수 ↔ 구종 평균 whiff% ρ': sr(pd.Series(S[k]).groupby(g.pt).mean(), pd.Series(g.wr).groupby(g.pt).mean()),
                            '구종 안 ρ (가중 평균)': float(np.average([sr(S[k][g.pt == t], g.wr[g.pt == t]) for t in pts],
                                                                weights=[(g.pt == t).sum() for t in pts]))} for k in S}).T
save(between, 'between_within.csv')
log('끝')
