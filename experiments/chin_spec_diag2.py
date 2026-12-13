"""chin_spec_diag.py 후속 : 특성 차이 (캐시 대 창별) 를 패스트볼 기준 3개 · vaa_aa 로 나눈다. 새 CHIN 학습 없음, LightGBM 만 v4 하이퍼파라미터로 적합 (seed 42).
산출 : outputs/chin_spec/diag/feature_decomp.csv, feature_decomp_bootstrap.csv, feature_gap.csv"""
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
sr = lambda a, b: float(stats.spearmanr(a, b, nan_policy='omit').statistic)
X.data()
fw, wc = X.W('final'), X.ctx('final')
g, d25, ev, v4 = wc.ev_groups, X.FR[2025], wc.ev_all, D.v4()
T = d25[d25['split'].isin(['tr', 'es']) & d25['y3'].notna()]
y = T['y3'].to_numpy()
raw25 = pd.read_parquet(os.path.join(D.CACHE, 'frame_2025.parquet'), columns=v4.input_features)
mf = lambda d: v4.model_frame(raw25.loc[d['key'].to_numpy() - 2025 * 10_000_000]).reset_index(drop=True)
FB = ['velo_diff', 'hb_diff', 'ivb_diff']
wf = lambda d: fw.features(d).reset_index(drop=True)
cT, cE, wT, wE = mf(T), mf(ev), wf(T), wf(ev)

# 특성 차이 크기
gap = pd.DataFrame({c: {'va 결측 (창별)': float(wE[c].isna().mean()), 'va 결측 (캐시)': float(pd.isna(cE[c]).mean()),
                        'va |차이| 중앙값': float(np.nanmedian(np.abs(wE[c].to_numpy(float) - cE[c].to_numpy(float)))),
                        'va corr': float(pd.Series(wE[c].to_numpy(float)).corr(pd.Series(cE[c].to_numpy(float)))),
                        '학습 |차이| 중앙값': float(np.nanmedian(np.abs(wT[c].to_numpy(float) - cT[c].to_numpy(float))))} for c in FB + ['vaa_aa']}).T
seen = set(T['pitcher'])
gap['va 투구 중 학습 구간 미관측 투수 비율'] = float((~ev['pitcher'].isin(seen)).mean())
gap.to_csv(os.path.join(OUT, 'feature_gap.csv'), encoding='utf-8-sig')
log('feature_gap\n' + gap.round(4).to_string())

p = v4.lgbm.get_params()
variants = {'A 캐시 특성 전부': [], 'E 캐시 + 패스트볼 기준만 창별': FB, 'F 캐시 + vaa_aa 만 창별': ['vaa_aa'], 'G 캐시 + 둘 다 창별 (= 창별 특성)': FB + ['vaa_aa']}
pred = {}
for nm, cols in variants.items():
    a, b = cT.copy(), cE.copy()
    for c in cols:
        a[c], b[c] = wT[c].to_numpy(), wE[c].to_numpy()
    pred[nm] = lgb.LGBMRegressor(**p).fit(a, y).predict(b)
# 창별 특성 + va 패스트볼 기준을 '같은 시즌 전체 (va 포함)' 로 (원 파이프라인 규칙) — 학습 행은 창별 그대로
a, b = cT.copy(), cE.copy()
for c in FB + ['vaa_aa']:
    a[c] = wT[c].to_numpy()
b['vaa_aa'] = wE['vaa_aa'].to_numpy()
pred['H 창별 특성, 평가 행 패스트볼 기준만 시즌 전체'] = lgb.LGBMRegressor(**p).fit(a, y).predict(b)
S = {k: g.means(-v) for k, v in pred.items()}
rows = [{'구성': k, 'ρ whiff%': g.metrics(-v)['rho'], 'ρ xwOBAcon': g.metrics(-v)['rho_xw']} for k, v in pred.items()]
tab = pd.DataFrame(rows).set_index('구성')
# 학습 구간에서 본 투수만 (미관측 투수 그룹 제외)
sg = np.isin(g.pitcher, list(seen))
tab['ρ (관측 투수 그룹만)'] = [sr(S[k][sg], g.wr[sg]) for k in S]
tab['그룹 수 (관측 투수)'] = int(sg.sum())
tab.to_csv(os.path.join(OUT, 'feature_decomp.csv'), encoding='utf-8-sig')
log('feature_decomp\n' + tab.round(4).to_string())

pits = np.unique(g.pitcher)
gidx = {q: np.where(g.pitcher == q)[0] for q in pits}
rng = np.random.default_rng(SEED)
ks = list(S)
pairs = [(ks[0], k) for k in ks[1:]] + [(ks[4], ks[3])]
base = {k: sr(v, g.wr) for k, v in S.items()}
boot = {pq: [] for pq in pairs}
for _ in range(1000):
    ix = np.concatenate([gidx[q] for q in rng.choice(pits, len(pits))])
    rr = {k: sr(v[ix], g.wr[ix]) for k, v in S.items()}
    for a_, b_ in pairs:
        boot[(a_, b_)].append(rr[a_] - rr[b_])
bt = pd.DataFrame([{'A': a_, 'B': b_, 'Δρ': base[a_] - base[b_], 'CI 하한': float(np.quantile(v, .025)), 'CI 상한': float(np.quantile(v, .975))}
                   for (a_, b_), v in boot.items()])
bt.to_csv(os.path.join(OUT, 'feature_decomp_bootstrap.csv'), index=False, encoding='utf-8-sig')
log('bootstrap\n' + bt.round(4).to_string())
log('끝')
