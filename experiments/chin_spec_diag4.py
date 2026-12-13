"""학습 구간 기준 특성 (fold-local, 재실행 그대로) 에서 CHIN 대 LGBM (v4 하이퍼파라미터) 비교 — 미관측 투수 그룹 분리.
재학습 없음 : 저장된 CHIN 체크포인트와 final 창 LGBM (MSE · two-part) 을 그대로 쓴다.
산출 : outputs/chin_spec/diag/trainref_compare.csv, trainref_bootstrap.csv"""
import os
import sys

sys.argv = [sys.argv[0], '--part', 'unit', '--device', 'auto']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chin_spec_experiment as X  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

D, cs, log, SEED = X.D, X.cs, X.log, 42
OUT = os.path.join(X.OUT, 'diag')
sr = lambda a, b: float(stats.spearmanr(a, b, nan_policy='omit').statistic)
X.data()
fw, wc = X.W('final'), X.ctx('final')
g, ev = wc.ev_groups, wc.ev_all
Xa = fw.np_nan(ev)
Xt, Mt = fw.xm(ev)
pred = {'LGBM MSE': X.lgbm_model('final', 'mse')[0].predict(Xa), 'LGBM two-part': X.lgbm_model('final', 'twopart')[0].predict(Xa)}
REG = X.REG
chin = {st: REG['final_v3'][st] for st in ('E10s', 'E11', 'E11in', 'E12', 'E14', 'E15', 'E16_E12', 'E17', 'E18') if st in REG.get('final_v3', {})}
if 'E19' in REG.get('selected', {}):
    chin['E19'] = REG['selected']['E19']
for st, cfg in chin.items():
    m, _ = X.run('final', cfg)
    pred[f'CHIN {st}'] = cs.predict(m, Xt, Mt, X.KIND(cfg), wc.ym, wc.ys)['mean']
S = {k: g.means(-v) for k, v in pred.items()}
seen = set(pd.concat([fw.all_fit, fw.all_es])['pitcher'])
sg = np.isin(g.pitcher, list(seen))
rows = []
for k, v in pred.items():
    rows.append({'구성': k, 'ρ 전체 (341)': sr(S[k], g.wr), 'ρ 관측 투수': sr(S[k][sg], g.wr[sg]), 'ρ 미관측 투수': sr(S[k][~sg], g.wr[~sg]),
                 'xw ρ 전체': sr(S[k], g.xc), 'xw ρ 관측 투수': sr(S[k][sg], g.xc[sg])})
tab = pd.DataFrame(rows).set_index('구성')
tab['관측 그룹 수'], tab['미관측 그룹 수'] = int(sg.sum()), int((~sg).sum())
tab.to_csv(os.path.join(OUT, 'trainref_compare.csv'), encoding='utf-8-sig')
log('trainref_compare\n' + tab.round(4).to_string())

rng = np.random.default_rng(SEED)
pits_a, pits_s = np.unique(g.pitcher), np.unique(g.pitcher[sg])
gi_a = {q: np.where(g.pitcher == q)[0] for q in pits_a}
gi_s = {q: np.where((g.pitcher == q) & sg)[0] for q in pits_s}
pairs = [(k, b) for k in S if k.startswith('CHIN') for b in ('LGBM MSE', 'LGBM two-part')]
bw = {p: [] for p in pairs}
bs = {p: [] for p in pairs}
bx = {p: [] for p in pairs}
for _ in range(1000):
    ia = np.concatenate([gi_a[q] for q in rng.choice(pits_a, len(pits_a))])
    is_ = np.concatenate([gi_s[q] for q in rng.choice(pits_s, len(pits_s))])
    ra = {k: sr(v[ia], g.wr[ia]) for k, v in S.items()}
    rs = {k: sr(v[is_], g.wr[is_]) for k, v in S.items()}
    rx = {k: sr(v[is_], g.xc[is_]) for k, v in S.items()}
    for a, b in pairs:
        bw[(a, b)].append(ra[a] - ra[b]); bs[(a, b)].append(rs[a] - rs[b]); bx[(a, b)].append(rx[a] - rx[b])
q = lambda v, p_: float(np.quantile(v, p_))
bt = pd.DataFrame([{'A': a, 'B': b,
                    'Δρ 전체': tab.loc[a, 'ρ 전체 (341)'] - tab.loc[b, 'ρ 전체 (341)'], '전체 CI 하한': q(bw[(a, b)], .025), '전체 CI 상한': q(bw[(a, b)], .975),
                    'Δρ 관측': tab.loc[a, 'ρ 관측 투수'] - tab.loc[b, 'ρ 관측 투수'], '관측 CI 하한': q(bs[(a, b)], .025), '관측 CI 상한': q(bs[(a, b)], .975),
                    'xw 열화 관측 (A−B)': tab.loc[a, 'xw ρ 관측 투수'] - tab.loc[b, 'xw ρ 관측 투수']} for a, b in pairs])
bt.to_csv(os.path.join(OUT, 'trainref_bootstrap.csv'), index=False, encoding='utf-8-sig')
log('bootstrap\n' + bt.round(4).to_string())
log('끝')
