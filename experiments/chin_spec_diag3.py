"""chin_spec_diag2.py 후속 : 저장된 CHIN · 재학습 LGBM 을 '평가 행 패스트볼 기준 = 시즌 전체 (운영 v4 와 같은 규칙)' 로 다시 점수화한다.
재학습 없음 (체크포인트 · 이미 적합한 LGBM 재사용). 관측 투수 그룹만의 비교도 함께.
산출 : outputs/chin_spec/diag/rescore.csv, rescore_bootstrap.csv"""
import os
import sys

sys.argv = [sys.argv[0], '--part', 'unit', '--device', 'auto']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chin_spec_experiment as X  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

D, cs, cv, log, SEED = X.D, X.cs, X.cv, X.log, 42
OUT = os.path.join(X.OUT, 'diag')
sr = lambda a, b: float(stats.spearmanr(a, b, nan_policy='omit').statistic)
X.data()
fw, wc = X.W('final'), X.ctx('final')
g, d25, ev, v4 = wc.ev_groups, X.FR[2025], wc.ev_all, D.v4()
FB = ['velo_diff', 'hb_diff', 'ivb_diff']
raw25 = pd.read_parquet(os.path.join(D.CACHE, 'frame_2025.parquet'), columns=v4.input_features)
cE = v4.model_frame(raw25.loc[ev['key'].to_numpy() - 2025 * 10_000_000])
F_win = fw.features(ev)
F_sea = F_win.copy()
for c in FB:
    F_sea[c] = cE[c].to_numpy()
xm = {'창별': cv.to_xm(*fw.prep(F_win)), '시즌 전체': cv.to_xm(*fw.prep(F_sea))}
npn = {}
for k, (Xt, Mt) in xm.items():
    a = Xt.numpy().astype('float64').copy()
    a[Mt.numpy() > 0.5] = np.nan
    npn[k] = a

z = np.load(os.path.join(X.OUT, 'repro_preds.npz'))
v4p = pd.Series(z['lgbm_v4_2025'], index=2025 * 10_000_000 + z['index_2025']).reindex(ev['key'].to_numpy()).to_numpy()
pred = {'운영 v4': v4p}
m_lg, _ = X.lgbm_model('final', 'mse')
m_l2, _ = X.lgbm_model('final', 'twopart')
for k in xm:
    pred[f'LGBM MSE · {k}'] = m_lg.predict(npn[k])
    pred[f'LGBM two-part · {k}'] = m_l2.predict(npn[k])
REG = X.REG
chin = {st: REG['final_v3'][st] for st in ('E10s', 'E11in', 'E12', 'E14', 'E15', 'E16_E12', 'E17', 'E18') if st in REG.get('final_v3', {})}
if 'E19' in REG.get('selected', {}):
    chin['E19'] = REG['selected']['E19']
for st in ('E02', 'E04a'):
    if st in REG.get('selected_v2', {}):
        chin[f'v2 {st}'] = REG['selected_v2'][st]
for st, cfg in chin.items():
    m, _ = X.run('final', cfg)
    kind = X.KIND(cfg)
    for k, (Xt, Mt) in xm.items():
        pred[f'CHIN {st} · {k}'] = cs.predict(m, Xt, Mt, kind, wc.ym, wc.ys)['mean']
    log(f'CHIN {st}')
S = {k: g.means(-v) for k, v in pred.items()}
seen = set(pd.concat([fw.all_fit, fw.all_es])['pitcher'])
sg = np.isin(g.pitcher, list(seen))
rows = []
for k, v in pred.items():
    r = g.metrics(-v)
    rows.append({'구성': k, 'ρ whiff%': r['rho'], 'ρ xwOBAcon': r['rho_xw'], 'macro ρ': r['rho_macro'], 'ρ 관측 투수 그룹': sr(S[k][sg], g.wr[sg]),
                 'ρ 미관측 투수 그룹': sr(S[k][~sg], g.wr[~sg])})
tab = pd.DataFrame(rows).set_index('구성')
tab.attrs['groups'] = (int(sg.sum()), int((~sg).sum()))
tab.to_csv(os.path.join(OUT, 'rescore.csv'), encoding='utf-8-sig')
log(f'rescore (관측 {sg.sum()} · 미관측 {(~sg).sum()} 그룹)\n' + tab.round(4).to_string())

pits = np.unique(g.pitcher)
gidx = {q: np.where(g.pitcher == q)[0] for q in pits}
rng = np.random.default_rng(SEED)
ref_all = [k for k in S if k.endswith('시즌 전체') and k.startswith(('CHIN', 'LGBM'))]
pairs = [(k, '운영 v4') for k in ref_all] + [(k, 'LGBM MSE · 시즌 전체') for k in ref_all if k.startswith('CHIN')]
base = {k: sr(v, g.wr) for k, v in S.items()}
base_s = {k: sr(v[sg], g.wr[sg]) for k, v in S.items()}
boot, boot_s = {pq: [] for pq in pairs}, {pq: [] for pq in pairs}
pits_s = np.unique(g.pitcher[sg])
gidx_s = {q: np.where((g.pitcher == q) & sg)[0] for q in pits_s}
for _ in range(1000):
    ix = np.concatenate([gidx[q] for q in rng.choice(pits, len(pits))])
    ixs = np.concatenate([gidx_s[q] for q in rng.choice(pits_s, len(pits_s))])
    rr = {k: sr(v[ix], g.wr[ix]) for k, v in S.items()}
    rs = {k: sr(v[ixs], g.wr[ixs]) for k, v in S.items()}
    for a_, b_ in pairs:
        boot[(a_, b_)].append(rr[a_] - rr[b_])
        boot_s[(a_, b_)].append(rs[a_] - rs[b_])
q = lambda v, p_: float(np.quantile(v, p_))
bt = pd.DataFrame([{'A': a_, 'B': b_, 'Δρ 전체': base[a_] - base[b_], '전체 CI 하한': q(boot[(a_, b_)], .025), '전체 CI 상한': q(boot[(a_, b_)], .975),
                    'Δρ 관측 투수': base_s[a_] - base_s[b_], '관측 CI 하한': q(boot_s[(a_, b_)], .025), '관측 CI 상한': q(boot_s[(a_, b_)], .975)}
                   for (a_, b_) in pairs])
bt.to_csv(os.path.join(OUT, 'rescore_bootstrap.csv'), index=False, encoding='utf-8-sig')
log('bootstrap\n' + bt.round(4).to_string())
log('끝')
