"""
PLL v4 Track A — A3 surprise · 터널링 (GA2, 예외 실행) : R2a 이력 위에 궤적 분리 · 모델상 예측 위반이 정보를 더하는가

실행 : python experiments/pitch_v4_p3_deception.py [--smoke]
- GA1 미통과 상태에서 사용자 결정 (12/13) 으로 하는 예외 실행. 학습 2024~25 (튜닝 = 2025 마지막 2주), 평가 2026, seed 42
- 터널링 (같은 타석 lag 1 · 2) : 23.8 ft 평면 (주) · 홈 도착 150ms 전 (민감도) 의 xz 거리 (early), 홈 거리 (late),
  증가량, 비행시간 차, 릴리스 3D 거리, 릴리스 직후 방향각 차. 궤적은 plate 위치 기준 등가속 역산 (QA = 릴리스 재구성)
- surprise : 행동 모델 μ(구종 | 투구 전 정보) LightGBM 10-class. 2024~25 는 경기 단위 4-fold cross-fit OOF,
  2026 은 학습 구간 모델. bits = −log2 max(μ(a), 1e-6), 엔트로피, 상대 surprise
- 반응 모델 : P1A 와 같은 head 5개 · 하이퍼파라미터 · num_leaves. R1 · R2a (재현), R3t, R3t150, R3s, R3
- 사전 등록 판정 : GA2-터널링 = R3t − R2a 헛스윙 ll CI 상한 < 0 · 2026 전반/후반 같은 방향 · NLL 추정 ≤ 0
                   GA2-surprise = R3s − R2a 같은 규칙. 실질 기준 = R3 − R1 헛스윙 ll 개선 ≥ 0.001 nats
산출 : outputs/pitch_v4/p3/{log.txt, qa.csv, behavior.csv, metrics.csv, diffs.csv, tunnel_grid.csv, importance.csv, gate_report.json}
"""
import _root  # noqa: F401
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb

import pitch_v4_common as C
import pitch_lang_common as PL

ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
OUT = os.path.join(C.ROOT_OUT, 'p3' + ('/smoke' if args.smoke else ''))
os.makedirs(OUT, exist_ok=True)
log = C.Log(os.path.join(OUT, 'log.txt'))
B = 100 if args.smoke else 1000
MAX_ROUNDS = 300 if args.smoke else 5000
MIN_GAIN = 0.001
NL = {'N': 63, 'S': 63, 'T': 63, 'C': 255, 'F': 63}      # P1A 에서 R1 으로 고른 값 (고정)
BASE_PARAMS = dict(learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, seed=C.SEED, deterministic=True, verbose=-1, max_bin=255)
EPS_SUR = 1e-6

log('시작', 'smoke' if args.smoke else 'full')
df = C.build_dataset(smoke=args.smoke)
tr, tu, te = C.split_masks(df)
leaf = df['leaf'].to_numpy()
games = df['game_pk'].to_numpy()

# 0. 궤적 QA · 터널링 -------------------------------------------------------------
tp = C.traj_points(df)
qa = []
for y in C.YEARS:
    m = (df['year'] == y).to_numpy()
    ex = (tp.loc[m, 'xr'] - df.loc[m, 'release_pos_x']).abs()
    ez = (tp.loc[m, 'zr'] - df.loc[m, 'release_pos_z']).abs()
    qa.append({'year': y, 'rel_x_med': ex.median(), 'rel_z_med': ez.median(), 'rel_x_p95': ex.quantile(.95),
               'rel_z_p95': ez.quantile(.95), 'flight_ms_med': tp.loc[m, 'flight'].median() * 1000,
               'nan_rate': tp.loc[m, 'xd'].isna().mean()})
    log(f'QA {y} : 릴리스 재구성 오차 중앙 x {ex.median():.3f} z {ez.median():.3f} ft (p95 {ex.quantile(.95):.3f} / '
        f'{ez.quantile(.95):.3f}) | 비행 {tp.loc[m, "flight"].median() * 1000:.0f}ms | 궤적 결측 {tp.loc[m, "xd"].isna().mean():.3%}')
pd.DataFrame(qa).to_csv(os.path.join(OUT, 'qa.csv'), index=False)
qa_ok = all(r['rel_x_med'] < 0.1 and r['rel_z_med'] < 0.1 for r in qa)
log(f'궤적 QA (릴리스 재구성 중앙 오차 < 0.1 ft) : {"통과" if qa_ok else "실패"}')
if not qa_ok:
    sys.exit(1)
tun = C.tunnel_features(df)
first = (df['pitch_number'] == 1).to_numpy()
assert tun.loc[first, 'tun_early_m1'].isna().all(), '타석 첫 투구에 lag 이 있음'
df = pd.concat([df, tun, C.usage_asof(df)], axis=1)
log('터널링 (2026, lag1 있는 투구) 중앙값 : early %.2f ft · late %.2f ft · growth %.2f ft · 150ms early %.2f ft' % tuple(
    df.loc[te, c].median() for c in ('tun_early_m1', 'tun_late_m1', 'tun_growth_m1', 't150_early_m1')))

# 1. 행동 모델 · surprise -----------------------------------------------------------
assert 'pt' not in C.BEH_FEATURES and not set(C.BEH_FEATURES) & set(C.R1_PITCH), '행동 모델에 현재 투구 정보'
Xb = df[C.BEH_FEATURES].astype(np.float32)
yb = df['pt'].to_numpy()
bp = {**BASE_PARAMS, 'objective': 'multiclass', 'num_class': len(C.PLG.PT_GROUPS), 'num_leaves': 63}
cat_b = C.BEH_CATEGORICAL
t0 = time.time()
d1 = lgb.Dataset(Xb[tr], yb[tr], categorical_feature=cat_b)
d2 = lgb.Dataset(Xb[tu], yb[tu], categorical_feature=cat_b, reference=d1)
beh = lgb.train(bp, d1, MAX_ROUNDS, valid_sets=[d2], callbacks=[lgb.early_stopping(50, verbose=False)])
n_iter = beh.best_iteration
mu = np.full((len(df), bp['num_class']), np.nan)
mu[te] = beh.predict(Xb[te], num_iteration=n_iter)
log(f'행동 모델 (학습 구간) : iter {n_iter}, {time.time() - t0:.0f}초')
hist = tr | tu
ug = np.unique(games[hist])
fold_of = dict(zip(ug, np.random.default_rng(C.SEED).permutation(len(ug)) % 4))
fold = np.array([fold_of.get(g, -1) for g in games])
for k in range(4):
    t0 = time.time()
    fit_rows, pred_rows = hist & (fold != k), hist & (fold == k)
    assert not set(games[fit_rows]) & set(games[pred_rows]), 'cross-fit 경기 겹침'
    bk = lgb.train(bp, lgb.Dataset(Xb[fit_rows], yb[fit_rows], categorical_feature=cat_b), n_iter)
    mu[pred_rows] = bk.predict(Xb[pred_rows])
    log(f'  cross-fit fold {k} : 예측 {pred_rows.sum():,}행, {time.time() - t0:.0f}초')
p_a = np.clip(mu[np.arange(len(df)), yb], EPS_SUR, 1)
df['sur_bits'] = -np.log2(p_a)
df['sur_entropy'] = -(np.clip(mu, 1e-12, 1) * np.log2(np.clip(mu, 1e-12, 1))).sum(1)
df['sur_rel'] = df['sur_bits'] - df['sur_entropy']
brows = []
for name, m in (('2024~25 OOF', hist), ('2026', te)):
    ll = -np.log(np.clip(mu[m, :][np.arange(m.sum()), yb[m]], 1e-12, 1)).mean()
    acc = (mu[m].argmax(1) == yb[m]).mean()
    brows.append({'rows': name, 'logloss': ll, 'acc': acc, 'bits_mean': df.loc[m, 'sur_bits'].mean(),
                  'entropy_mean': df.loc[m, 'sur_entropy'].mean()})
    log(f'행동 모델 [{name}] : 로그손실 {ll:.4f} 정확도 {acc:.3f} | surprise 평균 {df.loc[m, "sur_bits"].mean():.3f} bits, '
        f'엔트로피 {df.loc[m, "sur_entropy"].mean():.3f} bits (v3.0 B3 2026 로그손실 1.534 참고)')
pd.DataFrame(brows).to_csv(os.path.join(OUT, 'behavior.csv'), index=False)

# 누수 점검 : 현재 행 구종 · 반응을 바꿔도 행동 모델 입력 불변 (smoke 표본)
base = C.load_all(smoke=True).reset_index(drop=True)
f0 = pd.concat([C.history_features(base), C.usage_asof(base)], axis=1)
rng = np.random.default_rng(C.SEED)
# 한 날짜 d0 에서 타석마다 한 투구만 변조 -> 그 투구의 lag (같은 타석 이전 투구) 와 as-of (전일까지) 는 바뀌면 안 됨
d0 = np.sort(base.loc[base['year'] == 2026, 'game_date'].unique())[30]
on_d0 = (base['game_date'] == d0).to_numpy()
pick = base[on_d0].groupby('pa').sample(1, random_state=C.SEED).index
cur = np.zeros(len(base), bool)
cur[pick] = True
pert = base.copy()
pert.loc[cur, 'pt'] = ((pert.loc[cur, 'pt'] + 3) % 10).astype(np.int8)
pert.loc[cur, 'leaf'] = ((pert.loc[cur, 'leaf'] + 1) % 6).astype(np.int8)
f1 = pd.concat([C.history_features(pert), C.usage_asof(pert)], axis=1)
bcols = [c for c in C.BEH_FEATURES if c in f0.columns]
ok_leak = np.allclose(f0.loc[cur, bcols].to_numpy(float), f1.loc[cur, bcols].to_numpy(float), equal_nan=True)
log(f'누수 점검 (현재 구종 · 반응 변조 -> 행동 모델 입력 불변, {cur.sum()}구) : {"통과" if ok_leak else "실패"}')
if not ok_leak:
    sys.exit(1)

# 2. 반응 모델 ----------------------------------------------------------------------
FS = {'R1': C.FEATURES['R1'], 'R2a': C.FEATURES['R2a'],
      'R3t': C.FEATURES['R2a'] + C.TUN23, 'R3t150': C.FEATURES['R2a'] + C.TUN150,
      'R3s': C.FEATURES['R2a'] + C.SURPRISE, 'R3': C.FEATURES['R2a'] + C.TUN23 + C.SURPRISE}
HT = C.head_targets(leaf)
models = {fs: {} for fs in FS}
for fs, cols in FS.items():
    cat = [c for c in cols if c in C.CATEGORICAL]
    for h in C.HEADS:
        act, y = HT[h]
        t0 = time.time()
        a_, b_ = tr & act, tu & act
        dtr = lgb.Dataset(df.loc[a_, cols].astype(np.float32), y[a_].astype(float), categorical_feature=cat)
        dtu = lgb.Dataset(df.loc[b_, cols].astype(np.float32), y[b_].astype(float), categorical_feature=cat, reference=dtr)
        models[fs][h] = lgb.train({**BASE_PARAMS, 'objective': 'binary', 'num_leaves': NL[h]}, dtr, MAX_ROUNDS,
                                  valid_sets=[dtu], callbacks=[lgb.early_stopping(100, verbose=False)])
    log(f'  {fs} 학습 끝 ({len(cols)}열)')

ev = te | tu
Pall = {}
for fs, cols in FS.items():
    X = df.loc[ev, cols].astype(np.float32)
    p = {h: models[fs][h].predict(X, num_iteration=models[fs][h].best_iteration) for h in C.HEADS}
    P = np.zeros((len(df), C.N_LEAF))
    P[ev] = C.leaf_probs(p)
    assert np.abs(P[ev].sum(1) - 1).max() < 1e-9
    Pall[fs] = P

y_wh = (leaf == 3).astype(float)
idx = np.arange(len(df))
L = {fs: {'whiff_ll': C.bin_ll(y_wh, P[:, 3]), 'nll': -np.log(np.clip(P[idx, np.clip(leaf, 0, 5)], 1e-12, 1)),
          'brier': (y_wh - P[:, 3]) ** 2} for fs, P in Pall.items()}
half = np.zeros(len(df), bool)
half[te] = PL.half_mask(df.loc[te])
rows_eval = {'2026': te, '2026 전반': te & half, '2026 후반': te & ~half, '2025 튜닝': tu}
mrows = []
for name, m in rows_eval.items():
    for fs in FS:
        slope, ece = C.calib(y_wh[m], Pall[fs][m, 3])
        mrows.append({'rows': name, 'model': fs, 'n': int(m.sum()), **{k: v[m].mean() for k, v in L[fs].items()},
                      'whiff_pred': Pall[fs][m, 3].mean(), 'whiff_rate': y_wh[m].mean(), 'calib_slope': slope, 'ece': ece})
        if name == '2026':
            r = mrows[-1]
            log(f'[2026] {fs:>6} : 헛스윙 ll {r["whiff_ll"]:.5f} · NLL {r["nll"]:.5f} · Brier {r["brier"]:.5f} | 기울기 {slope:.3f} ECE {ece:.4f}')
pd.DataFrame(mrows).to_csv(os.path.join(OUT, 'metrics.csv'), index=False)

PAIRS = [('R2a', 'R1'), ('R3t', 'R2a'), ('R3t150', 'R2a'), ('R3s', 'R2a'), ('R3', 'R2a'), ('R3', 'R1')]
drows = []
for name, m in rows_eval.items():
    for a, b in PAIRS:
        for k in ('whiff_ll', 'nll', 'brier'):
            est, lo, hi = C.boot_diff(L[a][k][m], L[b][k][m], games[m], B=B)
            drows.append({'rows': name, 'pair': f'{a}−{b}', 'metric': k, 'est': est, 'lo': lo, 'hi': hi})
            if k == 'whiff_ll' or name == '2026':
                log(f'[{name}] {a}−{b} {k} : {PL.fmt_ci(est, lo, hi, 5)}')
diffs = pd.DataFrame(drows)
diffs.to_csv(os.path.join(OUT, 'diffs.csv'), index=False)

# 3. 설명용 3×3 잔차 표 (2026, 직전 공과 구종이 다른 투구) ------------------------------
g = te & (df['pt_m1'].to_numpy() >= 0) & (df['pt_m1'].to_numpy() != df['pt'].to_numpy()) & df['tun_early_m1'].notna().to_numpy()
sub = pd.DataFrame({'early': df.loc[g, 'tun_early_m1'], 'late': df.loc[g, 'tun_late_m1'], 'wh': y_wh[g],
                    'p_wh': Pall['R2a'][g, 3], 'sw': np.isin(leaf[g], (3, 4, 5)) * 1.0,
                    'p_sw': Pall['R2a'][g][:, 3:].sum(1)})
sub['e3'] = pd.qcut(sub['early'], 3, labels=['early 하', 'early 중', 'early 상'])
sub['l3'] = pd.qcut(sub['late'], 3, labels=['late 하', 'late 중', 'late 상'])
grid = sub.groupby(['e3', 'l3'], observed=True).agg(n=('wh', 'size'), whiff=('wh', 'mean'), res_whiff=('wh', 'mean'),
                                                     p_whiff=('p_wh', 'mean'), swing=('sw', 'mean'), p_swing=('p_sw', 'mean'))
grid['res_whiff'] = (grid['whiff'] - grid['p_whiff']) * 100
grid['res_swing'] = (grid['swing'] - grid['p_swing']) * 100
grid['se_whiff'] = np.sqrt(grid['whiff'] * (1 - grid['whiff']) / grid['n']) * 100
grid.to_csv(os.path.join(OUT, 'tunnel_grid.csv'))
log('3×3 잔차 (실제 − R2a 예측, %p) :\n' + grid[['n', 'res_whiff', 'se_whiff', 'res_swing']].round(3).to_string())
log('구간 경계 : early ' + ', '.join(f'{v:.2f}' for v in sub['early'].quantile([1 / 3, 2 / 3])) +
    ' ft | late ' + ', '.join(f'{v:.2f}' for v in sub['late'].quantile([1 / 3, 2 / 3])) + ' ft')

# 4. 중요도 ------------------------------------------------------------------------
irows = []
for h in C.HEADS:
    bst = models['R3'][h]
    share = pd.Series(bst.feature_importance('gain'), index=FS['R3'])
    share = share / share.sum()
    for f_, s in share.items():
        irows.append({'head': h, 'feature': f_, 'share': s,
                      'group': 'tunnel' if f_ in C.TUN23 else 'surprise' if f_ in C.SURPRISE else
                      'history' if f_ in C.R2A_HIST else 'base'})
    t_ = share[C.TUN23].sum()
    s_ = share[C.SURPRISE].sum()
    top = share[C.TUN23 + C.SURPRISE].sort_values(ascending=False).head(4)
    log(f'중요도 R3 {h} : 터널링 {t_:.2%} · surprise {s_:.2%} | 상위 ' + ', '.join(f'{k} {v:.2%}' for k, v in top.items()))
pd.DataFrame(irows).to_csv(os.path.join(OUT, 'importance.csv'), index=False)


# 5. 판정 ---------------------------------------------------------------------------
def dget(rows, pair, metric):
    r = diffs[(diffs['rows'] == rows) & (diffs['pair'] == pair) & (diffs['metric'] == metric)].iloc[0]
    return float(r['est']), float(r['lo']), float(r['hi'])


def ga2(pair):
    w = dget('2026', pair, 'whiff_ll')
    n_ = dget('2026', pair, 'nll')
    h1, h2 = dget('2026 전반', pair, 'whiff_ll'), dget('2026 후반', pair, 'whiff_ll')
    crit = {'CI 상한 < 0': w[2] < 0, '전반·후반 같은 방향': h1[0] < 0 and h2[0] < 0, 'NLL 추정 ≤ 0': n_[0] <= 0}
    return all(crit.values()), crit, w


gate = {'smoke': args.smoke, 'qa': qa_ok, 'leak_behavior': ok_leak}
for nm, pair in (('GA2_tunnel', 'R3t−R2a'), ('GA2_tunnel150', 'R3t150−R2a'), ('GA2_surprise', 'R3s−R2a')):
    ok, crit, w = ga2(pair)
    gate[nm] = {'pass': ok, 'criteria': crit, 'whiff_ll': w}
    log(f'{nm} ({pair}) : {"통과" if ok else "미통과"} | ' + ', '.join(f'{k} {"O" if v else "X"}' for k, v in crit.items())
        + f' | 헛스윙 ll {PL.fmt_ci(*w, 5)}')
tot = dget('2026', 'R3−R1', 'whiff_ll')
gate['practical_R3_R1'] = {'pass': -tot[0] >= MIN_GAIN and tot[2] < 0, 'whiff_ll': tot}
log(f'실질 기준 (R3 − R1 개선 ≥ {MIN_GAIN}) : {"통과" if gate["practical_R3_R1"]["pass"] else "미통과"} | {PL.fmt_ci(*tot, 5)}')
gate['note'] = 'GA1 미통과 상태의 예외 실행 (사용자 결정 12/13). 평가 2026 은 회고 데이터. seed 42 단일'
with open(os.path.join(OUT, 'gate_report.json'), 'w', encoding='utf-8') as f:
    json.dump(gate, f, ensure_ascii=False, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
log('끝')
