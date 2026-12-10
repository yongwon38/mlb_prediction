"""
CHIN v2 성능 격차 원인 진단 — chin_v2_experiment.py 의 저장 체크포인트를 불러 통제된 점검만 한다 (새 후보 모델을 만들지 않음)

실행 : python experiments/chin_v2_diagnosis.py [--device auto|cpu|cuda] [--threads 8]
입력 : outputs/chin_v2/chin_{stage}_seed42.pt, models/v4, outputs/hofnet_r/hofnet_r_seed42.pt, outputs/vaa_exp/cache/
출력 : outputs/chin_v2/diag/*.csv, diag_log.txt
진단
  A 학습 표본   : LGBM v4 하이퍼파라미터로 tr 만 재학습 (CHIN 과 같은 표본) · CHIN E02 학습 곡선 (tr 50% · 75%)
  B 잔차 구조   : CHIN E02 의 학습 잔차를 LGBM 으로 다시 학습 (깊이 1 = 주효과, 2 = 2차, 3, 제한 없음) → 남은 구조의 차수
  C 지는 곳     : 구종 안 투수 순위 ρ, 스플라인 경계 밖 투구 비율과 그 구간의 오차, 그룹 점수 불일치
  D 목적 vs 지표 : 그룹 평균 y3 와 whiff% 의 순위 일치, 그룹 수준 판별력 (그룹 간 분산 비중)
"""
import _root  # noqa: F401
import argparse, json, os, sys, time, warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count()))
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chin_v2 as cv  # noqa: E402
import stuff_pipeline as sp  # noqa: E402
import stuff_model as sm  # noqa: E402
import export_web_data as ew  # noqa: E402
import hof_net as hn  # noqa: E402
import hof_net_r as hr  # noqa: E402

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
ap.add_argument('--threads', type=int, default=8)
ARGS = ap.parse_args()
SEED = 42
SRC = os.path.join('outputs', 'chin_v2')
OUT = os.path.join(SRC, 'diag')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, 'diag_log.txt'), 'a', encoding='utf-8')


def log(*a):
    s = f'[{time.time() - T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


DEV, DEV_INFO = cv.pick_device(ARGS.device, ARGS.threads, log=log)

# ---------------------------------------------------------------------------
# 데이터 (chin_v2_experiment.py 와 같은 캐시 · split · 변수)
# ---------------------------------------------------------------------------
CACHE = os.path.join('outputs', 'vaa_exp', 'cache')
v4 = sm.load_model(os.path.join('models', 'v4'))
FEATS = list(v4.features)
NUM = [f for f in FEATS if f not in sp.STUFF_CAT_FEATURES]
CAT = [c for c in sp.STUFF_CAT_FEATURES if c in FEATS]
cols = sorted(set(v4.input_features) | {'pitcher', 'game_date', 'description', 'type', 'estimated_woba_using_speedangle', 'zone', 'waste'})
fr = {}
for y in (2025, 2026):
    fr[y] = pd.read_parquet(os.path.join(CACHE, f'frame_{y}.parquet'), columns=cols + (['y3', 'split'] if y == 2025 else []))
    fr[y]['vaa_aa'] = v4.model_frame(fr[y][v4.input_features])['vaa_aa'].to_numpy()
d25 = fr[2025]
samp = d25[d25['y3'].notna()]
tr_rows, es_rows, va_rows = samp[samp['split'] == 'tr'], samp[samp['split'] == 'es'], samp[samp['split'] == 'va']
prep = hn.Prep(tr_rows, NUM, CAT)
T = lambda df: prep(df[FEATS])
XM = lambda df: cv.to_xm(*T(df))
y_tr, y_es, y_va = (r['y3'].to_numpy() for r in (tr_rows, es_rows, va_rows))
(Xtr, Mtr), (Xes, Mes), (Xva, Mva) = XM(tr_rows), XM(es_rows), XM(va_rows)
KINDS = [cv.CIRC if f == 'spin_axis' else cv.SPLINE for f in NUM] + [cv.CAT] * len(CAT)
ia = NUM.index('spin_axis')
basis = cv.BasisBank(Xtr, Mtr, KINDS, circ_ms={ia: (float(prep.mean['spin_axis']), float(prep.std['spin_axis']))})


def load_chin(st):
    ck = torch.load(os.path.join(SRC, f'chin_{st}_seed42.pt'), map_location='cpu', weights_only=False)
    m = cv.CHIN(basis, **ck['cfg'], seed=SEED)
    m.load_state_dict(ck['state'])
    return m.to(DEV).eval(), ck


CH = {}
for st in ('E01', 'E02', 'E04b'):
    CH[st], ck = load_chin(st)
Y_MEAN, Y_STD = ck['y_mean'], ck['y_std']
chin_pred = lambda m, X, M: cv.predict(m, X, M) * Y_STD + Y_MEAN

ckh = torch.load(os.path.join('outputs', 'hofnet_r', 'hofnet_r_seed42.pt'), map_location='cpu', weights_only=False)
prep_h = hn.Prep.from_state(NUM, CAT, ckh['mean'], ckh['std'], ckh['cats'])
hnet = hr.HOFNetR(len(NUM), prep.cat_cards); hnet.load_state_dict(ckh['net']); hnet.to(DEV).eval()
zh = hr.ZIBHead(hnet.K * hnet.w.shape[1], hnet.d_r); zh.load_state_dict(ckh['zib']); zh.to(DEV).eval()

pred_va = {'LGBM v4': v4.predict(va_rows[v4.input_features]),
           'HOF-Net-R P4': hr.zib_predict_net(hnet, zh, prep_h(va_rows[FEATS]), seed=SEED)['mean']}
for st, m in CH.items():
    pred_va[f'CHIN {st}'] = chin_pred(m, Xva, Mva)

# 그룹 (투수×구종, 검증 기간 · waste 제외 · 100구 이상) — chin_v2_experiment.py ρ bootstrap 과 같은 정의
va_all = d25[d25['game_date'] >= pd.Timestamp(pd.read_json(os.path.join(CACHE, 'meta.json'), typ='series')['valid_start'])].copy()
WASTE = va_all['waste'].to_numpy()    # 그룹 투구 수는 waste 포함, 점수 평균은 waste 제외 (chin_v2_experiment.py 와 같은 정의)
va_all['swing'], va_all['whiff'] = va_all['description'].isin(ew.SWING_DESC), va_all['description'].isin(sp.WHIFF_DESC)
Xall, Mall = XM(va_all)
score_all = {'LGBM v4': -v4.predict(va_all[v4.input_features]),
             'HOF-Net-R P4': -hr.zib_predict_net(hnet, zh, prep_h(va_all[FEATS]), M=4, seed=SEED)['mean']}
for st, m in CH.items():
    score_all[f'CHIN {st}'] = -chin_pred(m, Xall, Mall)
for k, v in score_all.items():
    va_all[k] = np.where(WASTE, np.nan, v)
MODELS = list(score_all)


def groups(df, extra=None):
    agg = dict(n=('swing', 'size'), sw=('swing', 'sum'), wh=('whiff', 'sum'), **{k: (k, 'mean') for k in MODELS})
    if extra:
        agg.update(extra)
    g = df.groupby(['pitcher', 'pitch_type'], observed=True).agg(**agg).query('n >= 100').reset_index()
    g['wr'] = g['wh'] / g['sw']
    return g


rho = lambda a, b: float(stats.spearmanr(a, b).statistic)
pp = groups(va_all)


def grho(col):
    g = groups(va_all, {col: (col, 'mean')})
    return rho(g[col], g['wr'])


log('투수×구종 그룹', len(pp), {k: round(rho(pp[k], pp['wr']), 4) for k in MODELS})
summary = {'device': DEV_INFO, 'groups': len(pp), 'rho_whiff': {k: rho(pp[k], pp['wr']) for k in MODELS}}

# ===========================================================================
# A. 학습 표본
# ===========================================================================
lgb_params = v4.lgbm.get_params()
Xtr_frame = v4.model_frame(tr_rows[v4.input_features])
lg_tr = sm.AngleAdjustedStuffModel(lgb.LGBMRegressor(**lgb_params).fit(Xtr_frame[FEATS], tr_rows['y3']), FEATS, v4.vaa_coef,
                                   vaa_default=getattr(v4, 'vaa_default', None))
va_all['LGBM tr만'] = np.where(WASTE, np.nan, -lg_tr.predict(va_all[v4.input_features]))
p_lg_tr = lg_tr.predict(va_rows[v4.input_features])
rowsA = [{'모델': 'LGBM v4 (데이터 기준 모델, tr+es 166,896구)', '학습 표본': len(tr_rows) + len(es_rows),
          'ρ whiff': summary['rho_whiff']['LGBM v4'], 'RMSE': float(np.sqrt(np.mean((y_va - pred_va['LGBM v4']) ** 2)))},
         {'모델': 'LGBM v4 하이퍼파라미터, tr 만', '학습 표본': len(tr_rows),
          'ρ whiff': grho('LGBM tr만'),
          'RMSE': float(np.sqrt(np.mean((y_va - p_lg_tr) ** 2)))}]
log('A1', rowsA[-1])
# CHIN E02 학습 곡선 (λ = 본 실험(chin_v2_experiment)에서 es 로 고른 값 0.1, 같은 학습 절차)
lam = {'s': 1e-3, 'o2': 0.1, 'o3': 0.3}
ystd = lambda y: torch.tensor((y - Y_MEAN) / Y_STD, dtype=torch.float32)
es = (Xes.to(DEV), Mes.to(DEV), ystd(y_es).to(DEV))
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(tr_rows))
for frac in (0.5, 0.75):
    idx = torch.from_numpy(np.sort(perm[:int(frac * len(perm))]))
    m = cv.CHIN(basis, use_pair=True, use_triple=True, use_gate=False, seed=SEED)
    cv.fit(m, (Xtr[idx].to(DEV), Mtr[idx].to(DEV), ystd(y_tr[idx.numpy()]).to(DEV)), es, lam, DEV, seed=SEED, log=lambda *a: None)
    va_all['_c'] = np.where(WASTE, np.nan, -chin_pred(m, Xall, Mall))
    rowsA.append({'모델': f'CHIN E02, tr {int(frac * 100)}%', '학습 표본': len(idx),
                  'ρ whiff': grho('_c'),
                  'RMSE': float(np.sqrt(np.mean((y_va - chin_pred(m, Xva, Mva)) ** 2)))})
    log('A2', rowsA[-1])
rowsA.append({'모델': 'CHIN E02, tr 100%', '학습 표본': len(tr_rows), 'ρ whiff': summary['rho_whiff']['CHIN E02'],
              'RMSE': float(np.sqrt(np.mean((y_va - pred_va['CHIN E02']) ** 2)))})
save(pd.DataFrame(rowsA), 'A_sample_size.csv', index=False)

# ===========================================================================
# B. 잔차 구조 : CHIN E02 가 남긴 잔차를 LGBM 이 더 배울 수 있는가, 몇 차 구조인가
# ===========================================================================
base_tr = chin_pred(CH['E02'], Xtr, Mtr)
base_es = chin_pred(CH['E02'], Xes, Mes)
base_va = pred_va['CHIN E02']
base_all = -score_all['CHIN E02']
Fes, Fva, Fall = (v4.model_frame(d[v4.input_features])[FEATS] for d in (es_rows, va_rows, va_all))
rowsB, imp = [], {}
for name, kw in [('깊이 1 (주효과)', dict(max_depth=1, num_leaves=2)), ('깊이 2 (2차)', dict(max_depth=2, num_leaves=4)),
                 ('깊이 3 (3차)', dict(max_depth=3, num_leaves=8)), ('제한 없음 (63잎)', dict(num_leaves=63))]:
    rm = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.02, min_child_samples=200, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, random_state=SEED, verbose=-1, **kw)
    rm.fit(Xtr_frame[FEATS], y_tr - base_tr, eval_set=[(Fes, y_es - base_es)], callbacks=[lgb.early_stopping(100, verbose=False)])
    va_all['_r'] = np.where(WASTE, np.nan, -(base_all + rm.predict(Fall)))
    comb_va = base_va + rm.predict(Fva)
    rowsB.append({'잔차 모델': name, '트리 수': rm.best_iteration_, 'RMSE (CHIN+잔차)': float(np.sqrt(np.mean((y_va - comb_va) ** 2))),
                  'RMSE 개선': float(np.sqrt(np.mean((y_va - base_va) ** 2)) - np.sqrt(np.mean((y_va - comb_va) ** 2))),
                  'ρ whiff (CHIN+잔차)': grho('_r')})
    imp[name] = pd.Series(rm.booster_.feature_importance('gain'), index=FEATS)
    log('B', rowsB[-1])
save(pd.DataFrame(rowsB), 'B_residual.csv', index=False)
impB = pd.DataFrame(imp)
impB = impB / impB.sum()
save(impB, 'B_residual_importance.csv')
log('B 잔차 중요도 (제한 없음)\n' + impB['제한 없음 (63잎)'].sort_values(ascending=False).round(3).to_string())

# ===========================================================================
# C. 어디서 지는가
# ===========================================================================
# C1 구종 안 투수 순위
rowsC1 = []
for t, g in pp.groupby('pitch_type', observed=True):
    if len(g) < 12:
        continue
    rowsC1.append({'구종': t, '그룹 수': len(g), **{k: rho(g[k], g['wr']) for k in MODELS}})
c1 = pd.DataFrame(rowsC1).sort_values('그룹 수', ascending=False)
c1['CHIN E02 − LGBM'] = c1['CHIN E02'] - c1['LGBM v4']
save(c1, 'C1_within_type_rho.csv', index=False)
log('C1 구종 안 ρ\n' + c1.round(3).to_string(index=False))
# 구종 간 / 구종 안 분해 : 그룹 점수를 구종 평균으로 빼면 ρ 가 어떻게 되나
for k in MODELS:
    pp[f'{k}_within'] = pp[k] - pp.groupby('pitch_type', observed=True)[k].transform('mean')
pp['wr_within'] = pp['wr'] - pp.groupby('pitch_type', observed=True)['wr'].transform('mean')
dec = pd.DataFrame({k: {'ρ 전체': rho(pp[k], pp['wr']), 'ρ 구종 평균 제거 (구종 안)': rho(pp[f'{k}_within'], pp['wr_within']),
                        'ρ 구종 평균끼리 (구종 간)': rho(pp.groupby('pitch_type', observed=True)[k].mean(), pp.groupby('pitch_type', observed=True)['wr'].mean())}
                    for k in MODELS}).T
save(dec, 'C1_between_within.csv')
log('C1 구종 간·안 분해\n' + dec.round(3).to_string())

# C2 스플라인 경계 밖 투구
kn = basis.knots.cpu().numpy()
lo, hi = kn[:, 3], kn[:, -4]
sp_feats = [NUM[j] for j in basis.sp_idx]


def outside(X):
    Z = X[:, basis.sp_idx].numpy()
    return (Z < lo) | (Z > hi)


X26, M26 = XM(fr[2026])
ob = pd.DataFrame({'2025 학습': outside(Xtr).mean(0), '2025 검증': outside(Xall).mean(0), '2026': outside(X26).mean(0)}, index=sp_feats)
save(ob, 'C2_outside_knots.csv')
log('C2 스플라인 경계 밖 비율\n' + ob.round(4).to_string())
out_any = outside(Xva).any(1)
err = {k: (y_va - v) ** 2 for k, v in pred_va.items()}
rowsC2 = []
for name, msk in (('경계 안', ~out_any), ('경계 밖 (1개 이상 변수)', out_any)):
    rowsC2.append({'구간': name, '투구 비율': float(msk.mean()), **{f'RMSE {k}': float(np.sqrt(err[k][msk].mean())) for k in pred_va}})
c2 = pd.DataFrame(rowsC2)
save(c2, 'C2_error_by_support.csv', index=False)
log('C2 오차\n' + c2.round(5).to_string(index=False))
# 그룹 중 경계 밖 투구 비율이 높은 그룹에서 순위 오차
va_all['_out'] = outside(Xall).any(1).astype(float)
pp2 = groups(va_all, {'_out': ('_out', 'mean')})
pp2['극단 그룹'] = pp2['_out'] >= 0.1
c2b = pd.DataFrame({name: {'그룹 수': int(len(g)), **{k: rho(g[k], g['wr']) for k in MODELS}}
                    for name, g in (('경계 밖 투구 10% 이상', pp2[pp2['극단 그룹']]), ('나머지', pp2[~pp2['극단 그룹']]))}).T
save(c2b, 'C2_rho_by_extreme_group.csv')
log('C2 극단 그룹 ρ\n' + c2b.round(3).to_string())

# C3 그룹 순위 불일치 : CHIN E02 와 LGBM 의 순위 차이가 큰 그룹
pp['rank_gap'] = pp['CHIN E02'].rank(pct=True) - pp['LGBM v4'].rank(pct=True)
pp['wr_rank'] = pp['wr'].rank(pct=True)
pp['LGBM 오차'] = (pp['LGBM v4'].rank(pct=True) - pp['wr_rank']).abs()
pp['CHIN 오차'] = (pp['CHIN E02'].rank(pct=True) - pp['wr_rank']).abs()
c3 = pp.groupby('pitch_type', observed=True).agg(그룹=('n', 'size'), LGBM_순위오차=('LGBM 오차', 'mean'), CHIN_순위오차=('CHIN 오차', 'mean'),
                                                 평균_순위차=('rank_gap', lambda s: s.abs().mean())).query('그룹 >= 12')
c3['CHIN − LGBM'] = c3['CHIN_순위오차'] - c3['LGBM_순위오차']
save(c3, 'C3_rank_error_by_type.csv')
log('C3 구종별 순위 오차 (전체 순위 기준)\n' + c3.round(3).to_string())

# ===========================================================================
# D. 목적함수 vs 평가 지표
# ===========================================================================
va_all['y3'] = d25.loc[va_all.index, 'y3']
pp3 = groups(va_all, {'y3m': ('y3', 'mean'), 'y3n': ('y3', 'count')})
rowsD = {'실제 그룹 평균 y3 (부호 반전) vs whiff%': rho(-pp3['y3m'], pp3['wr'])}
for k in MODELS:
    rowsD[f'{k} : 그룹 점수 vs 실제 그룹 평균 −y3'] = rho(pp3[k], -pp3['y3m'])
d1 = pd.Series(rowsD)
save(d1.to_frame('Spearman ρ'), 'D1_target_vs_metric.csv')
log('D1\n' + d1.round(3).to_string())
# 그룹 수준 판별력 : 그룹 간 분산 / 투구 분산 (같은 표본, waste 제외)
key = va_all['pitcher'].astype(str) + '_' + va_all['pitch_type'].astype(str)
keep = key.isin((pp['pitcher'].astype(str) + '_' + pp['pitch_type'].astype(str)).values)
rowsD2 = {}
for k in MODELS:
    s = va_all.loc[keep, k]
    gm = s.groupby(key[keep]).transform('mean')
    rowsD2[k] = {'그룹 간 분산 비중': float(gm.var() / s.var()), '점수 sd (원점수)': float(s.std())}
d2 = pd.DataFrame(rowsD2).T
save(d2, 'D2_between_group_share.csv')
log('D2\n' + d2.round(4).to_string())
summary['total_sec'] = time.time() - T0
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
log('끝')
