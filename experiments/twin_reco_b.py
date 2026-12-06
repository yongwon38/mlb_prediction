"""
구위 쌍둥이 성적 차이 : 추천시스템 B단계 검증
기획 : docs/plans/구위 쌍둥이 성적 차이 – 추천시스템 접근 계획_261206.md  (A단계 : experiments/twin_reco_eval.py)

실행 : python experiments/twin_reco_b.py [--season 2026]
출력 : outputs/twin_reco/{b_reliability.csv, b_reliability_pt.csv, b_predict.csv, b_predict_diff.csv, b_summary.json, log_b.txt}

시즌을 날짜 중앙값으로 전반(H1) · 후반(H2)으로 나눈다. 투수×구종 집합과 구위 이웃은 A단계와 같다
(HOF-Net-R ZIB 은닉 평균, 같은 구종 안 코사인 상위 10, 같은 투수 제외). 구위 벡터는 물리량만 보므로 시즌 전체로 계산해도
성적 정보가 새지 않는다.

1. 평점 신뢰도 : 평점 후보마다 H1 값과 H2 값의 상관 (구종 평균을 뺀 값, 투수 군집 부트스트랩 95% CI)
   - 후보 : run value/100구, 헛스윙률(스윙당), CSW%(투구당), xwOBA(타석 종료 투구), 인플레이 xwOBA
   - 같은 방식으로 '구위 이웃 대비 갭'(자기 값 − 이웃 평균)의 H1·H2 상관 : 갭이 투수 고유의 성질인지
2. 예측 검증 : H1 정보로 H2 값을 맞힌다 (H2 표본 수 가중 RMSE, 차이의 투수 군집 부트스트랩 CI)
   (a) 리그 : H1 같은 구종 평균
   (b) 본인 : H1 본인 값을 리그 쪽으로 수축 (경험적 베이즈)
   (c) 구위 이웃 : H1 본인 값을 구위 이웃 H1 평균 쪽으로 수축 (협업 필터링 사전값)
   (d) 구위 이웃 + 사용법 : (c) 에서 이웃 가중을 '구위 유사도 × H1 사용 프로필 유사도' 로
   (d) 가 (c) 보다 나으면 사용법이 성적 정보를 담고 있다는 뜻 → 사용법 차이 추천의 전제를 지지
3. 통과 기준(기획안) : 개선폭의 95% CI 가 0 을 넘는다

seed 42, B=1000, 정규시즌만. 결과는 관찰된 관계 (인과 아님).
"""
import _root  # noqa: F401
import argparse, json, os, sys, time

import joblib
import numpy as np
import pandas as pd

import export_similar as es
import export_web_data as ew
import stuff_model as sm
import stuff_pipeline as sp

sys.stdout.reconfigure(encoding='utf-8')
ap = argparse.ArgumentParser()
ap.add_argument('--season', type=int, default=2026)
ARGS = ap.parse_args()
SEASON = ARGS.season
OUT = os.path.join('outputs', 'twin_reco')
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, 'log_b.txt'), 'w', encoding='utf-8')
T0 = time.time()
SEED, B, K = 42, 1000, 10
MIN_CTX = 30
rng = np.random.default_rng(SEED)


def log(*a):
    line = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(line)
    LOG.write(line + '\n'); LOG.flush()


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding='utf-8-sig')
    log(f'  저장 {name} ({len(df):,}행)')


# ---------------------------------------------------------------------------
# 데이터 : 투수×구종 집합, 구위 이웃, 투구 단위 값
# ---------------------------------------------------------------------------
mdir = ew.MODELS[es.MODEL]['dir']
model = sm.load_model(mdir)
scaler = joblib.load(os.path.join(mdir, 'stage4_stuff_scaler.joblib'))
meta, vm, _, as_of, _ = es.season_groups(SEASON, model, scaler)
idx = pd.MultiIndex.from_frame(meta[['pitcher', 'pt']])
pts, pid = meta['pt'].to_numpy(), meta['pitcher'].to_numpy()
NG = len(meta)
U, _, _ = es.standardize(vm)
nb_idx, nb_sim = np.full((NG, K), -1), np.full((NG, K), np.nan)
for i in range(NG):
    cand = np.where((pts == pts[i]) & (pid != pid[i]))[0]
    if len(cand) == 0:
        continue
    s = U[cand] @ U[i]
    o = np.lexsort((cand, -s))[:K]
    nb_idx[i, :len(o)], nb_sim[i, :len(o)] = cand[o], s[o]
log(f'{SEASON} 투수×구종 {NG:,}, 구위 이웃 평균 코사인 {np.nanmean(nb_sim):.3f}')

raw = sp.load_season(ew.SEASONS[SEASON], year=SEASON)
d = raw[raw['game_type'] == 'R'].sort_values(['game_pk', 'at_bat_number', 'pitch_number']).reset_index(drop=True)
d['pt'] = d['pitch_type'].astype(str)
same_pa = (d['game_pk'].eq(d['game_pk'].shift()) & d['at_bat_number'].eq(d['at_bat_number'].shift())).fillna(False).to_numpy(bool)
FAM = {'FF': 'fb', 'SI': 'fb', 'FC': 'fb', 'SL': 'br', 'ST': 'br', 'SV': 'br', 'CU': 'br', 'KC': 'br', 'CS': 'br',
       'CH': 'os', 'FS': 'os', 'FO': 'os', 'SC': 'os'}
# 직전 공 : 투수 필터 전에 계산 (타석 도중 교체된 투수의 공도 직전 공으로 본다)
prev_pt = d['pt'].shift().where(same_pa)
d['prev'] = np.select([~same_pa, prev_pt.eq(d['pt']).fillna(False).to_numpy(bool)], ['first', 'same'], prev_pt.map(FAM).fillna('etc').to_numpy(str))
d = d[d['pitcher'].isin(meta['pitcher'])].reset_index(drop=True)
b_, k_ = d['balls'].to_numpy(), d['strikes'].to_numpy()
d['cnt'] = np.select([(b_ == 0) & (k_ == 0), k_ == 2, b_ < k_, b_ == k_], ['first', 'two', 'ahead', 'even'], 'behind')
zz = pd.to_numeric(d['zone'], errors='coerce')
d['zn'] = zz.fillna(0).astype(int).astype(str).where(zz.notna(), 'na')
d['samehand'] = (d['stand'].astype(str) == d['p_throws'].astype(str))
# 평점 후보의 투구 단위 값 (NaN = 그 지표의 분모에 들지 않는 투구)
d['m_rv'] = -d['delta_run_exp']
swing = d['description'].isin(ew.SWING_DESC)
d['m_whiff'] = d['description'].isin(sp.WHIFF_DESC).astype(float).where(swing)
d['m_csw'] = (d['description'].isin(sp.WHIFF_DESC) | d['description'].eq('called_strike')).astype(float)
inplay = d['type'].astype(str).eq('X')
xw = pd.Series(np.where(inplay, d['estimated_woba_using_speedangle'], d['woba_value']), index=d.index)
d['m_xwoba'] = xw.where(pd.to_numeric(d['woba_denom'], errors='coerce').eq(1))
d['m_xwobacon'] = d['estimated_woba_using_speedangle'].where(inplay)
METRICS = {'rv': 'run value/100구', 'whiff': '헛스윙률', 'csw': 'CSW%', 'xwoba': 'xwOBA', 'xwobacon': '인플레이 xwOBA'}
GOOD = {'rv': 1, 'whiff': 1, 'csw': 1, 'xwoba': -1, 'xwobacon': -1}       # 투수에게 좋은 방향
mid = d['game_date'].median()
d['half'] = np.where(d['game_date'] <= mid, 1, 2)
log(f'  정규시즌 투구 {len(d):,}, 전·후반 기준일 {mid:%Y-%m-%d} (전반 {int((d["half"] == 1).sum()):,} / 후반 {int((d["half"] == 2).sum()):,})')

# ---------------------------------------------------------------------------
# 반기별 집계 : 지표 평균 · 표본 · 분산, 사용 프로필
# ---------------------------------------------------------------------------
CNT = ['first', 'ahead', 'even', 'behind', 'two']
PREV = ['first', 'same', 'fb', 'br', 'os']
ZONES = [str(i) for i in range(1, 10)] + ['11', '12', '13', '14']


def half_stats(h):
    x = d[d['half'] == h]
    g = x.groupby(['pitcher', 'pt'])
    out = {}
    for m in METRICS:
        c = f'm_{m}'
        st = g[c].agg(['mean', 'count', 'var']).reindex(idx)
        out[m] = (st['mean'].to_numpy() * (100 if m == 'rv' else 1), st['count'].fillna(0).to_numpy(),
                  st['var'].to_numpy() * (1e4 if m == 'rv' else 1))
    # 사용 프로필 (A단계와 같은 25칸)
    tot_c = x.groupby(['pitcher', 'cnt']).size().unstack(fill_value=0).reindex(columns=CNT, fill_value=0)
    tot_h = x.groupby(['pitcher', 'samehand']).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
    gc = x.groupby(['pitcher', 'pt', 'cnt']).size().unstack(fill_value=0).reindex(columns=CNT, fill_value=0).reindex(idx).fillna(0).to_numpy()
    gh = x.groupby(['pitcher', 'pt', 'samehand']).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0).reindex(idx).fillna(0).to_numpy()
    gp = x.groupby(['pitcher', 'pt', 'prev']).size().unstack(fill_value=0).reindex(columns=PREV, fill_value=0).reindex(idx).fillna(0).to_numpy()
    gz = x.groupby(['pitcher', 'pt', 'zn']).size().unstack(fill_value=0).reindex(columns=ZONES, fill_value=0).reindex(idx).fillna(0).to_numpy()
    dc = tot_c.reindex(idx.get_level_values(0)).fillna(0).to_numpy()
    dh = tot_h.reindex(idx.get_level_values(0)).fillna(0).to_numpy()
    P = np.column_stack([
        np.where(dc >= MIN_CTX, gc / np.maximum(dc, 1), np.nan),
        gp / np.maximum(gp.sum(1, keepdims=True), 1),
        gz / np.maximum(gz.sum(1, keepdims=True), 1),
        np.where(dh >= MIN_CTX, gh / np.maximum(dh, 1), np.nan),
    ])
    n_pt = g.size().reindex(idx).fillna(0).to_numpy()
    P[n_pt < 40] = np.nan
    return out, P, n_pt


S1, P1, N1 = half_stats(1)
S2, P2, N2 = half_stats(2)
log(f'  반기별 집계 완료 (전반 40구 이상 {int((N1 >= 40).sum()):,} / 후반 {int((N2 >= 40).sum()):,} 투수×구종)')

# 사용 프로필 유사도 (전반) : 같은 구종 표준편차로 나눈 RMS 거리 → 가우시안 가중
sd_pt = {p: np.nanstd(P1[pts == p], 0) for p in np.unique(pts)}
pdist = np.full((NG, K), np.nan)
for i in range(NG):
    sd = np.where(sd_pt[pts[i]] > 0.005, sd_pt[pts[i]], np.nan)
    for r, j in enumerate(nb_idx[i]):
        if j < 0:
            continue
        dz = (P1[j] - P1[i]) / sd
        if np.isfinite(dz).sum() >= 10:
            pdist[i, r] = np.sqrt(np.nanmean(dz ** 2))
SIG = np.nanmedian(pdist)
usage_w = np.exp(-0.5 * (pdist / SIG) ** 2)
log(f'  이웃과의 사용 프로필 거리 중앙값 {SIG:.2f} (표준편차 단위)')

# 부트스트랩 : 투수 단위 재표본 → 그룹 가중치
pu, pinv = np.unique(pid, return_inverse=True)
BW = rng.multinomial(len(pu), np.full(len(pu), 1 / len(pu)), size=B)[:, pinv].astype(float)    # (B, NG)


def wcorr(x, y, w):
    m = np.isfinite(x) & np.isfinite(y) & (w > 0)
    x, y, w = x[m], y[m], w[m]
    if w.sum() == 0:
        return np.nan
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    return cov / np.sqrt(np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))


def ci(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    return np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)


def demean(v, n):
    """구종별 (표본 가중) 평균을 뺀 값"""
    out = np.full(NG, np.nan)
    for p in np.unique(pts):
        m = (pts == p) & np.isfinite(v) & (n > 0)
        if m.sum():
            out[m] = v[m] - np.average(v[m], weights=n[m])
    return out


def nb_mean(v, extra=None):
    """이웃 값의 가중 평균 (가중 = 구위 코사인 [× 사용 유사도]), 값이 있는 이웃만"""
    w = np.clip(nb_sim, 0, None) * (1 if extra is None else extra)
    vals = np.where(nb_idx >= 0, v[np.maximum(nb_idx, 0)], np.nan)
    ok = np.isfinite(vals) & np.isfinite(w)
    ws = np.where(ok, w, 0).sum(1)
    return np.where(ws > 0, np.where(ok, vals * w, 0).sum(1) / np.maximum(ws, 1e-12), np.nan)


# ---------------------------------------------------------------------------
# 1. 평점 신뢰도 · 갭 안정성
# ---------------------------------------------------------------------------
MIN_DEN = {'rv': 40, 'whiff': 20, 'csw': 40, 'xwoba': 20, 'xwobacon': 15}
rel_rows, rel_pt_rows = [], []
for m, lab in METRICS.items():
    v1, n1, _ = S1[m]
    v2, n2, _ = S2[m]
    ok = (n1 >= MIN_DEN[m]) & (n2 >= MIN_DEN[m])
    a, b = np.where(ok, demean(v1, n1), np.nan), np.where(ok, demean(v2, n2), np.nan)
    g1, g2 = np.where(ok, v1 - nb_mean(np.where(n1 >= MIN_DEN[m], v1, np.nan)), np.nan), np.where(ok, v2 - nb_mean(np.where(n2 >= MIN_DEN[m], v2, np.nan)), np.nan)
    w0 = np.ones(NG)
    r, rg = wcorr(a, b, w0), wcorr(g1, g2, w0)
    br = [wcorr(a, b, BW[t]) for t in range(B)]
    bg = [wcorr(g1, g2, BW[t]) for t in range(B)]
    lo, hi = ci(br); glo, ghi = ci(bg)
    rel_rows.append({'지표': lab, 'key': m, '그룹 수': int(ok.sum()), '전·후반 상관': r, 'lo': lo, 'hi': hi,
                     '시즌 신뢰도(SB)': 2 * r / (1 + r), '갭 전·후반 상관': rg, '갭 lo': glo, '갭 hi': ghi})
    for p in np.unique(pts):
        mp = ok & (pts == p)
        if mp.sum() >= 20:
            rel_pt_rows.append({'지표': lab, '구종': p, '그룹 수': int(mp.sum()), '전·후반 상관': wcorr(a, b, mp.astype(float)),
                                '갭 전·후반 상관': wcorr(g1, g2, mp.astype(float))})
REL = pd.DataFrame(rel_rows)
log('평점 신뢰도 (구종 평균을 뺀 값의 전·후반 상관 [95% CI] · 구위 이웃 대비 갭의 전·후반 상관)')
for r in REL.itertuples():
    log(f'  {r.지표:<14} n={r._3:4d}  r {r._4:.3f} [{r.lo:.3f}, {r.hi:.3f}]  시즌 신뢰도 {r._7:.3f}  |  갭 r {r._8:.3f} [{r._9:.3f}, {r._10:.3f}]')
save(REL.round(4), 'b_reliability.csv')
save(pd.DataFrame(rel_pt_rows).round(4), 'b_reliability_pt.csv')

# ---------------------------------------------------------------------------
# 2. 예측 검증 : H1 → H2
# ---------------------------------------------------------------------------


def eb(x, n, s2, prior):
    """사전값 prior 쪽 경험적 베이즈 수축 (구종별 method of moments : tau² = var(x − prior) − mean(s²/n))"""
    out = np.full(NG, np.nan)
    for p in np.unique(pts):
        m = (pts == p) & np.isfinite(x) & np.isfinite(prior) & (n > 0)
        if m.sum() < 5:
            continue
        s2m = np.nanmean(s2[m])
        tau2 = max(np.var(x[m] - prior[m]) - np.nanmean(s2[m] / n[m]), 1e-9)
        n0 = s2m / tau2
        out[m] = (n[m] * x[m] + n0 * prior[m]) / (n[m] + n0)
    return out


pred_rows, diff_rows = [], []
for m, lab in METRICS.items():
    v1, n1, s21 = S1[m]
    v2, n2, _ = S2[m]
    use1 = n1 >= MIN_DEN[m]
    x1 = np.where(use1, v1, np.nan)
    league = np.full(NG, np.nan)
    for p in np.unique(pts):
        mp = (pts == p) & use1
        if mp.any():
            league[pts == p] = np.average(v1[mp], weights=n1[mp])
    s2 = np.where(np.isfinite(s21), s21, np.nanmean(s21))
    pr_b = eb(x1, n1, s2, league)
    nbm = nb_mean(x1)
    nbm_u = nb_mean(x1, usage_w)
    pr_c = eb(x1, n1, s2, np.where(np.isfinite(nbm), nbm, league))
    pr_d = eb(x1, n1, s2, np.where(np.isfinite(nbm_u), nbm_u, np.where(np.isfinite(nbm), nbm, league)))
    preds = {'(a) 리그 평균': league, '(b) 본인 전반': pr_b, '(c) 구위 이웃': pr_c, '(d) 구위 이웃 + 사용법': pr_d}
    ok = use1 & (n2 >= MIN_DEN[m]) & np.all([np.isfinite(p) for p in preds.values()], 0) & np.isfinite(v2)
    w = np.where(ok, n2, 0.0)
    se = {k: np.where(ok, (p - v2) ** 2, 0.0) for k, p in preds.items()}
    rmse = lambda e, ww: np.sqrt((e * ww).sum() / ww.sum())
    for k, p in preds.items():
        bs = [rmse(se[k], w * BW[t]) for t in range(B)]
        lo, hi = ci(bs)
        pred_rows.append({'지표': lab, 'key': m, '방법': k, '그룹 수': int(ok.sum()), 'RMSE': rmse(se[k], w), 'lo': lo, 'hi': hi,
                          '순위상관': float(pd.Series(p[ok]).corr(pd.Series(v2[ok]), method='spearman'))})
    for a_, b_ in [('(b) 본인 전반', '(a) 리그 평균'), ('(c) 구위 이웃', '(b) 본인 전반'), ('(d) 구위 이웃 + 사용법', '(c) 구위 이웃'), ('(d) 구위 이웃 + 사용법', '(b) 본인 전반')]:
        dv = rmse(se[a_], w) - rmse(se[b_], w)
        bs = [rmse(se[a_], w * BW[t]) - rmse(se[b_], w * BW[t]) for t in range(B)]
        lo, hi = ci(bs)
        diff_rows.append({'지표': lab, 'key': m, '비교': f'{a_} − {b_}', 'ΔRMSE': dv, 'lo': lo, 'hi': hi,
                          '개선 (CI 가 0 미만)': bool(hi < 0)})
PRED, DIFF = pd.DataFrame(pred_rows), pd.DataFrame(diff_rows)
log('예측 검증 (H2 RMSE, H2 표본 가중)')
for r in PRED.itertuples():
    log(f'  {r.지표:<14} {r.방법:<18} RMSE {r.RMSE:.4f} [{r.lo:.4f}, {r.hi:.4f}]  순위상관 {r.순위상관:.3f}  (n={r._4})')
log('차이 (음수 = 앞쪽이 더 정확)')
for r in DIFF.itertuples():
    log(f'  {r.지표:<14} {r.비교:<36} {r.ΔRMSE:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]{"  ← 개선" if r._7 else ""}')
save(PRED.round(5), 'b_predict.csv')
save(DIFF.round(5), 'b_predict_diff.csv')

json.dump({'season': SEASON, 'as_of': as_of, 'split': f'{mid:%Y-%m-%d}', 'groups': NG, 'k': K, 'B': B, 'seed': SEED,
           'usage_sigma': round(float(SIG), 3), 'min_den': MIN_DEN,
           'reliability': REL.round(4).to_dict('records'), 'predict_diff': DIFF.round(5).to_dict('records')},
          open(os.path.join(OUT, 'b_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
log('끝')
