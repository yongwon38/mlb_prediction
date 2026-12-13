"""
PLL v4 Track A — P1A 타자 반응 (GA1) : LightGBM 반응 트리 R1 / R2a / R2b, 동일 행 비교 (2026)

실행 : python experiments/pitch_v4_p1_response.py [--smoke]   (P0 GA0 통과 후)
- 학습 2024~25 (2025 마지막 2주 제외), 튜닝 = 2025 마지막 2주 (early stop · num_leaves 격자, R1 에서 고르고 고정), 평가 2026
- head 5개 (N · S|N · T|take · C|S · F|C) -> leaf 6개 확률. 비교용 flat 6-class softmax (R2a 피처)
- 주 지표 : 투구당 헛스윙 로그손실, 전체 반응 NLL. 보조 : Brier, calibration 기울기 · ECE
- 차이 CI = 경기 군집 bootstrap 1,000회. 방향 일치 = 2026 전반 / 후반 + 2025 튜닝 구간
- GA1 (사전 등록) : 헛스윙 로그손실 R2a − R1 의 CI 상한 < 0 이고 개선 ≥ 0.001 nats, NLL · Brier 차이 추정 ≤ 0,
  2026 전반 · 후반 방향 일치. R2b 는 진단용
- SWA (참고) : 투수별 평균 (p_whiff R2a − R1) %p, 2026 400구 이상, split-half 상관. 순위 공개 안 함
- 음성 대조 : 2026 에서 R2a 이력 열을 같은 카운트 · 손 · 타석 내 위치 칸 안에서 다른 투구 것으로 바꿔치기
산출 : outputs/pitch_v4/p1/{log.txt, heads.csv, metrics.csv, diffs.csv, swa_pitcher.csv, swa_summary.csv,
       importance.csv, gate_report.json, pred_2026.npz}
"""
import _root  # noqa: F401
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

import pitch_v4_common as C
import pitch_lang_common as PL

ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
OUT = os.path.join(C.ROOT_OUT, 'p1' + ('/smoke' if args.smoke else ''))
os.makedirs(OUT, exist_ok=True)
log = C.Log(os.path.join(OUT, 'log.txt'))
B = 100 if args.smoke else 1000
MAX_ROUNDS = 300 if args.smoke else 5000
GRID = (63, 255)
MIN_GAIN = 0.001          # GA1 실질 개선 (nats)
MIN_PITCH = 100 if args.smoke else 400
FS = ['R1', 'R2a', 'R2b']
BASE_PARAMS = dict(learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=1.0, seed=C.SEED, deterministic=True, verbose=-1, max_bin=255)

log('시작', 'smoke' if args.smoke else 'full')
df = C.build_dataset(smoke=args.smoke)
tr, tu, te = C.split_masks(df)
leaf = df['leaf'].to_numpy()
HT = C.head_targets(leaf)
log(f'행 : 학습 {tr.sum():,} 튜닝 {tu.sum():,} 평가 {te.sum():,} | 피처 R1 {len(C.FEATURES["R1"])} '
    f'R2a {len(C.FEATURES["R2a"])} R2b {len(C.FEATURES["R2b"])}')


def matrix(cols, rows=None):
    X = df.loc[rows if rows is not None else slice(None), cols].astype(np.float32)
    return X


def fit_head(fs, h, nl, rec):
    act, y = HT[h]
    cols = C.FEATURES[fs]
    cat = [c for c in cols if c in C.CATEGORICAL]
    m_tr, m_tu = tr & act, tu & act
    t0 = time.time()
    dtr = lgb.Dataset(matrix(cols, m_tr), y[m_tr].astype(float), categorical_feature=cat, free_raw_data=True)
    dtu = lgb.Dataset(matrix(cols, m_tu), y[m_tu].astype(float), categorical_feature=cat, reference=dtr)
    bst = lgb.train({**BASE_PARAMS, 'objective': 'binary', 'num_leaves': nl}, dtr, MAX_ROUNDS, valid_sets=[dtu],
                    callbacks=[lgb.early_stopping(100, verbose=False)])
    p_tu = bst.predict(matrix(cols, m_tu), num_iteration=bst.best_iteration)
    loss = C.bin_ll(y[m_tu], p_tu).mean()
    rec.append({'fs': fs, 'head': h, 'num_leaves': nl, 'best_iter': bst.best_iteration, 'tune_ll': loss,
                'n_train': int(m_tr.sum()), 'sec': time.time() - t0})
    log(f'  {fs} {h} nl={nl} : 튜닝 로그손실 {loss:.5f} (iter {bst.best_iteration}, 학습 {m_tr.sum():,}행, {time.time() - t0:.0f}초)')
    return bst, loss


# 1. 학습 ---------------------------------------------------------------------
recs, models, chosen = [], {fs: {} for fs in FS}, {}
for h in C.HEADS:          # R1 에서 num_leaves 선택
    best = None
    for nl in GRID:
        bst, loss = fit_head('R1', h, nl, recs)
        if best is None or loss < best[1]:
            best = (bst, loss, nl)
    models['R1'][h], chosen[h] = best[0], best[2]
log('선택 num_leaves : ' + ', '.join(f'{h}={chosen[h]}' for h in C.HEADS))
for fs in ('R2a', 'R2b'):
    for h in C.HEADS:
        models[fs][h], _ = fit_head(fs, h, chosen[h], recs)
pd.DataFrame(recs).to_csv(os.path.join(OUT, 'heads.csv'), index=False)


def predict(fs, rows, X=None):
    X = matrix(C.FEATURES[fs], rows) if X is None else X
    p = {h: models[fs][h].predict(X, num_iteration=models[fs][h].best_iteration) for h in C.HEADS}
    P = C.leaf_probs(p)
    assert np.abs(P.sum(1) - 1).max() < 1e-9
    return P, p


# flat 6-class (R2a 피처)
t0 = time.time()
cols = C.FEATURES['R2a']
cat = [c for c in cols if c in C.CATEGORICAL]
dtr = lgb.Dataset(matrix(cols, tr), leaf[tr], categorical_feature=cat)
dtu = lgb.Dataset(matrix(cols, tu), leaf[tu], categorical_feature=cat, reference=dtr)
flat = lgb.train({**BASE_PARAMS, 'objective': 'multiclass', 'num_class': C.N_LEAF, 'num_leaves': 63}, dtr, MAX_ROUNDS,
                 valid_sets=[dtu], callbacks=[lgb.early_stopping(100, verbose=False)])
log(f'flat 6-class (R2a) : iter {flat.best_iteration}, {time.time() - t0:.0f}초')

# 2. 평가 ---------------------------------------------------------------------
rows_eval = {'2026': te, '2025 튜닝': tu}
games = df['game_pk'].to_numpy()
half = np.zeros(len(df), bool)
half[te] = PL.half_mask(df.loc[te])
rows_eval['2026 전반'] = te & half
rows_eval['2026 후반'] = te & ~half

Pall = {fs: np.zeros((len(df), C.N_LEAF)) for fs in FS}
Hall = {fs: {} for fs in FS}
ev = te | tu
for fs in FS:
    P, p = predict(fs, ev)
    Pall[fs][ev] = P
    for h in C.HEADS:
        Hall[fs][h] = np.full(len(df), np.nan)
        Hall[fs][h][ev] = p[h]
Pflat = np.zeros((len(df), C.N_LEAF))
Pflat[ev] = flat.predict(matrix(cols, ev), num_iteration=flat.best_iteration)

y_wh = (leaf == 3).astype(float)
idx = np.arange(len(df))


def losses(P):
    return {'whiff_ll': C.bin_ll(y_wh, P[:, 3]), 'nll': -np.log(np.clip(P[idx, np.clip(leaf, 0, 5)], 1e-12, 1)),
            'brier': (y_wh - P[:, 3]) ** 2}


L = {fs: losses(Pall[fs]) for fs in FS}
L['flat'] = losses(Pflat)
mrows = []
for name, m in rows_eval.items():
    for fs in FS + ['flat']:
        P = Pall[fs] if fs != 'flat' else Pflat
        slope, ece = C.calib(y_wh[m], P[m, 3])
        r = {'rows': name, 'model': fs, 'n': int(m.sum()), **{k: v[m].mean() for k, v in L[fs].items()},
             'whiff_rate': y_wh[m].mean(), 'whiff_pred': P[m, 3].mean(), 'calib_slope': slope, 'ece': ece}
        if fs != 'flat':      # head 별 활성 행 손실 (C = 헛스윙/스윙)
            for h in C.HEADS:
                act, yy = HT[h]
                mm = m & act
                r[f'll_{h}'] = C.bin_ll(yy[mm], Hall[fs][h][mm]).mean()
        mrows.append(r)
        log(f'[{name}] {fs:>4} : 헛스윙 ll {r["whiff_ll"]:.5f} · NLL {r["nll"]:.5f} · Brier {r["brier"]:.5f} | '
            f'헛스윙 {r["whiff_rate"]:.4f} vs 예측 {r["whiff_pred"]:.4f} | 기울기 {slope:.3f} ECE {ece:.4f}'
            + (f' | 헛스윙/스윙 ll {r["ll_C"]:.5f}' if fs != 'flat' else ''))
metrics = pd.DataFrame(mrows)
metrics.to_csv(os.path.join(OUT, 'metrics.csv'), index=False)

PAIRS = [('R2a', 'R1'), ('R2b', 'R2a'), ('R2b', 'R1'), ('R2a', 'flat')]
drows = []
for name, m in rows_eval.items():
    for a, b in PAIRS:
        for k in ('whiff_ll', 'nll', 'brier'):
            est, lo, hi = C.boot_diff(L[a][k][m], L[b][k][m], games[m], B=B)
            drows.append({'rows': name, 'pair': f'{a}−{b}', 'metric': k, 'est': est, 'lo': lo, 'hi': hi,
                          'rel': est / L[b][k][m].mean()})
            log(f'[{name}] {a}−{b} {k} : {PL.fmt_ci(est, lo, hi, 5)} (상대 {est / L[b][k][m].mean():+.3%})')
diffs = pd.DataFrame(drows)
diffs.to_csv(os.path.join(OUT, 'diffs.csv'), index=False)

# 3. 음성 대조 : R2a 이력 열 바꿔치기 (2026) ------------------------------------
rng = np.random.default_rng(C.SEED)
sub = df.loc[te, ['count_id', 'b_hand', 'p_hand', 'pnum']].copy()
key = sub.astype(int).astype(str).agg('-'.join, axis=1).to_numpy()
src = np.arange(len(sub))
for k_ in np.unique(key):
    ii = np.where(key == k_)[0]
    src[ii] = ii[rng.permutation(len(ii))]
Xs = matrix(C.FEATURES['R2a'], te).reset_index(drop=True)
H = [c for c in C.R2A_HIST]
Xs.loc[:, H] = Xs.loc[src, H].to_numpy()
same_pa = (df.loc[te, 'pa'].to_numpy()[src] == df.loc[te, 'pa'].to_numpy())
Pneg, _ = predict('R2a', te, Xs)
wl_neg = C.bin_ll(y_wh[te], Pneg[:, 3])
est, lo, hi = C.boot_diff(wl_neg, L['R1']['whiff_ll'][te], games[te], B=B)
log(f'음성 대조 (바꿔치기 R2a − R1) 헛스윙 ll : {PL.fmt_ci(est, lo, hi, 5)} | 같은 타석에서 온 행 {same_pa.mean():.3%}')
neg = {'est': est, 'lo': lo, 'hi': hi}

# 4. SWA (참고) -----------------------------------------------------------------
t = df.loc[te, ['pitcher', 'game_pk']].copy()
t['swa_a'] = (Pall['R2a'][te, 3] - Pall['R1'][te, 3]) * 100
t['swa_b'] = (Pall['R2b'][te, 3] - Pall['R1'][te, 3]) * 100
t['half'] = half[te]
t['odd'] = (pd.factorize(t['game_pk'])[0] % 2).astype(bool)
cnt = t.groupby('pitcher').size()
keep = cnt.index[cnt >= MIN_PITCH]
t = t[t['pitcher'].isin(keep)]
g = t.groupby('pitcher')
sw = pd.DataFrame({'n': g.size(), 'swa_a': g['swa_a'].mean(), 'swa_b': g['swa_b'].mean()})
for tag, col in (('half', 'half'), ('odd', 'odd')):
    for v in ('swa_a', 'swa_b'):
        s = t.groupby(['pitcher', col])[v].mean().unstack()
        sw[f'{v}_{tag}1'], sw[f'{v}_{tag}0'] = s.get(True), s.get(False)
sw.to_csv(os.path.join(OUT, 'swa_pitcher.csv'))
srows = []
for v in ('swa_a', 'swa_b'):
    for tag in ('half', 'odd'):
        a_, b_ = sw[f'{v}_{tag}1'].to_numpy(), sw[f'{v}_{tag}0'].to_numpy()
        ok = np.isfinite(a_) & np.isfinite(b_)
        a_, b_ = a_[ok], b_[ok]
        rho = spearmanr(a_, b_).correlation
        bs = []
        for _ in range(B):
            j = rng.integers(0, len(a_), len(a_))
            bs.append(spearmanr(a_[j], b_[j]).correlation)
        lo, hi = np.quantile(bs, [0.025, 0.975])
        srows.append({'swa': v, 'split': tag, 'pitchers': int(ok.sum()), 'rho': rho, 'lo': lo, 'hi': hi,
                      'sd': sw[v].std(), 'p10': sw[v].quantile(0.1), 'p90': sw[v].quantile(0.9)})
        log(f'SWA {v} ({"전반/후반" if tag == "half" else "홀짝 경기"}) : 투수 {ok.sum()} | split-half ρ {PL.fmt_ci(rho, lo, hi, 3)} | '
            f'SD {sw[v].std():.3f}%p (10~90% {sw[v].quantile(0.1):+.3f} ~ {sw[v].quantile(0.9):+.3f})')
pd.DataFrame(srows).to_csv(os.path.join(OUT, 'swa_summary.csv'), index=False)

# 5. 중요도 (R2a 의 S · C head 에서 이력 열 gain 비중) -------------------------------
irows = []
for h in C.HEADS:
    bst = models['R2a'][h]
    gain = pd.Series(bst.feature_importance('gain'), index=C.FEATURES['R2a'])
    share = gain / gain.sum()
    irows += [{'head': h, 'feature': f, 'share': s, 'hist': f in C.R2A_HIST} for f, s in share.items()]
    hs = share[[f for f in C.R2A_HIST]]
    log(f'중요도 R2a {h} : 이력 열 gain 비중 {hs.sum():.2%} | 상위 ' +
        ', '.join(f'{f} {s:.2%}' for f, s in hs.sort_values(ascending=False).head(5).items()))
pd.DataFrame(irows).to_csv(os.path.join(OUT, 'importance.csv'), index=False)

# 6. GA1 판정 -------------------------------------------------------------------
def dget(rows, pair, metric):
    r = diffs[(diffs['rows'] == rows) & (diffs['pair'] == pair) & (diffs['metric'] == metric)].iloc[0]
    return r['est'], r['lo'], r['hi']


w = dget('2026', 'R2a−R1', 'whiff_ll')
n_ = dget('2026', 'R2a−R1', 'nll')
b_ = dget('2026', 'R2a−R1', 'brier')
h1, h2 = dget('2026 전반', 'R2a−R1', 'whiff_ll'), dget('2026 후반', 'R2a−R1', 'whiff_ll')
tun = dget('2025 튜닝', 'R2a−R1', 'whiff_ll')
crit = {'CI 상한 < 0': w[2] < 0, f'개선 ≥ {MIN_GAIN} nats': -w[0] >= MIN_GAIN, 'NLL 비악화': n_[0] <= 0,
        'Brier 비악화': b_[0] <= 0, '2026 전반·후반 방향 일치': h1[0] < 0 and h2[0] < 0}
ga1 = all(crit.values())
log('GA1 : ' + ('통과' if ga1 else '미통과') + ' | ' + ', '.join(f'{k} {"O" if v else "X"}' for k, v in crit.items())
    + f' | 참고 2025 튜닝 방향 {"같음" if tun[0] < 0 else "다름"}')
gate = {'GA1': ga1, 'criteria': crit, 'whiff_ll_R2a_R1': w, 'nll_R2a_R1': n_, 'brier_R2a_R1': b_,
        'halves': [h1, h2], 'tune_2025': tun, 'whiff_ll_R2b_R2a': dget('2026', 'R2b−R2a', 'whiff_ll'),
        'negative_control': neg, 'num_leaves': chosen, 'smoke': args.smoke,
        'note': '평가 시즌 2026 은 v3 · v4 설계에 쓰인 회고 데이터 (확증 아님). seed 42 단일. 학습 2024~25.'}
with open(os.path.join(OUT, 'gate_report.json'), 'w', encoding='utf-8') as f:
    json.dump(gate, f, ensure_ascii=False, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))
np.savez_compressed(os.path.join(OUT, 'pred_2026.npz'), **{fs: Pall[fs][te].astype(np.float32) for fs in FS},
                    flat=Pflat[te].astype(np.float32), leaf=leaf[te], game=games[te], pitcher=df.loc[te, 'pitcher'].to_numpy())
log('끝')
