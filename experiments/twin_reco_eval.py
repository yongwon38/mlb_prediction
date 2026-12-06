"""
구위 쌍둥이 성적 차이 : 태뷸러 추천시스템 A단계 프로토타입
기획 : docs/plans/구위 쌍둥이 성적 차이 – 추천시스템 접근 계획_261206.md

실행 : python experiments/twin_reco_eval.py [--season 2026] [--smoke]
출력 : outputs/twin_reco/{groups.csv, recos.csv, cases.csv, summary.json, log.txt}

구조 (이웃 기반 kNN-CF 변형)
- 사용자 = 투수×구종 (정규시즌, 사이트가 점수를 매기는 투구 100구 이상 : export_similar.season_groups 와 같은 집합)
- 사용자 유사도 = HOF-Net-R ZIB 은닉 64 평균의 표준화 코사인 (/similar 의 '결과가 비슷한 공' 공간), 같은 구종 안에서만, 같은 투수 제외
- 아이템 = 사용 패턴 칸 (아래 PROFILE) : 카운트 상황별 구사율, 직전 공, 존 분포, 타자 손별 구사율
- 평점 = 투수 기준 run value/100구 (경험적 베이즈 수축, 같은 구종 평균 쪽으로)
- 추천 = 대상보다 성적(수축 RV)이 좋은 이웃만 유사도 × 성적 차이로 가중 평균한 프로필과 대상 프로필의 차이,
         같은 구종 투수들 사이의 표준편차로 나눈 크기 상위 3개
- 성적 갭 = 대상 수축 RV − 이웃 10명 수축 RV 평균 (음수일수록 "구위는 비슷한데 성적이 나쁜" 쪽)

결과는 관찰된 차이다 (인과 아님 : 커맨드·상대 타자·상황 교란). 검증(시즌 전·후반 예측)은 B단계.
seed 42 (부트스트랩 없음, 결정적 계산), 정규시즌만.
"""
import _root  # noqa: F401  프로젝트 루트 기준으로 실행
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
ap.add_argument('--smoke', action='store_true', help='투수 일부만 (빠른 점검)')
ARGS = ap.parse_args()
SEASON = ARGS.season
OUT = os.path.join('outputs', 'twin_reco', *(['smoke'] if ARGS.smoke else []))
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8')
T0 = time.time()
np.random.seed(42)

K = 10                 # 구위 이웃 수
MIN_CTX = 30           # 카운트·타자 손 구사율 칸의 최소 분모 (그 투수가 그 상황에 던진 공 수)
TOP = 3                # 추천 차이 포인트 수
MIN_DIFF = 0.05        # 차이 포인트 최소 절대 차이 (5%p) : 비율이 작은 칸의 미세한 차이가 표준편차로 부풀지 않게
N_CASES = 12           # 사례 표 쌍 수


def log(*a):
    s = ' '.join(str(x) for x in a)
    line = f'[{time.time() - T0:7.0f}s] {s}'
    print(line)
    LOG.write(line + '\n'); LOG.flush()


def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False, encoding='utf-8-sig')
    log(f'  저장 {name} ({len(df):,}행)')


# ---------------------------------------------------------------------------
# 1. 투수×구종 집합과 구위 벡터 (export_similar 재사용)
# ---------------------------------------------------------------------------
mdir = ew.MODELS[es.MODEL]['dir']
model = sm.load_model(mdir)
scaler = joblib.load(os.path.join(mdir, 'stage4_stuff_scaler.joblib'))
log(f'{SEASON} 구위 벡터 계산 (HOF-Net-R ZIB 은닉)')
meta, vm, _, as_of, _ = es.season_groups(SEASON, model, scaler)
if ARGS.smoke:
    keep = meta['pitcher'].isin(meta['pitcher'].drop_duplicates().sample(150, random_state=42))
    meta, vm = meta[keep].reset_index(drop=True), vm[keep.to_numpy()]
log(f'  투수×구종 {len(meta):,}개 (100구+), 기준일 {as_of}')

# ---------------------------------------------------------------------------
# 2. 투구 단위 패턴 (정규시즌 전체 투구 : 사용 패턴은 점수 없는 공도 포함)
# ---------------------------------------------------------------------------
raw = sp.load_season(ew.SEASONS[SEASON], year=SEASON)
d = raw[raw['game_type'] == 'R'].sort_values(['game_pk', 'at_bat_number', 'pitch_number']).reset_index(drop=True)
d['pt'] = d['pitch_type'].astype(str)
d = d[d['pitcher'].isin(meta['pitcher'])].reset_index(drop=True)
FAM = {'FF': 'fb', 'SI': 'fb', 'FC': 'fb', 'SL': 'br', 'ST': 'br', 'SV': 'br', 'CU': 'br', 'KC': 'br', 'CS': 'br',
       'CH': 'os', 'FS': 'os', 'FO': 'os', 'SC': 'os'}
same_pa = (d['game_pk'].eq(d['game_pk'].shift()) & d['at_bat_number'].eq(d['at_bat_number'].shift())).fillna(False).to_numpy(bool)
prev_pt = d['pt'].shift().where(same_pa)
d['prev'] = np.select([~same_pa, prev_pt.eq(d['pt']).fillna(False).to_numpy(bool)], ['first', 'same'], prev_pt.map(FAM).fillna('etc').to_numpy(str))
b, k = d['balls'].to_numpy(), d['strikes'].to_numpy()
d['cnt'] = np.select([(b == 0) & (k == 0), k == 2, b < k, b == k], ['first', 'two', 'ahead', 'even'], 'behind')
z = pd.to_numeric(d['zone'], errors='coerce')
d['zn'] = z.fillna(0).astype(int).astype(str).where(z.notna(), 'na')
d['samehand'] = (d['stand'].astype(str) == d['p_throws'].astype(str))
d['re_p'] = -d['delta_run_exp']
d['swing'] = d['description'].isin(ew.SWING_DESC)
d['whiff'] = d['description'].isin(sp.WHIFF_DESC)
d['csw'] = d['whiff'] | d['description'].eq('called_strike')
log(f'  정규시즌 투구 {len(d):,}')

CNT = ['first', 'ahead', 'even', 'behind', 'two']
PREV = ['first', 'same', 'fb', 'br', 'os']
ZONES = [str(i) for i in range(1, 10)] + ['11', '12', '13', '14']
LAB = {
    **{f'cnt_{c}': n for c, n in zip(CNT, ['초구(0-0)', '투수 유리 카운트', '동률 카운트', '타자 유리 카운트', '2스트라이크'])},
    **{f'prev_{p}': n for p, n in zip(PREV, ['타석 첫 공', '같은 구종', '패스트볼', '브레이킹볼', '오프스피드'])},
    **{f'zone_{z}': n for z, n in zip(ZONES, ['존 상단 3루 쪽', '존 상단 가운데', '존 상단 1루 쪽', '존 중단 3루 쪽', '존 한가운데', '존 중단 1루 쪽',
                                              '존 하단 3루 쪽', '존 하단 가운데', '존 하단 1루 쪽', '존 밖 위·3루 쪽', '존 밖 위·1루 쪽', '존 밖 아래·3루 쪽', '존 밖 아래·1루 쪽'])},
    'hand_same': '같은 손 타자', 'hand_opp': '반대 손 타자',
}
KIND = {**{f'cnt_{c}': 'rate' for c in CNT}, **{f'prev_{p}': 'share' for p in PREV}, **{f'zone_{z}': 'share' for z in ZONES},
        'hand_same': 'rate', 'hand_opp': 'rate'}
FEATS = list(LAB)

# 2-1. 구사율 (rate) : 그 투수가 그 상황에 던진 공 가운데 이 구종 비율 (분모 = 투수 전체, MIN_CTX 미만이면 결측)
tot_cnt = d.groupby(['pitcher', 'cnt']).size().unstack(fill_value=0).reindex(columns=CNT, fill_value=0)
tot_hand = d.groupby(['pitcher', 'samehand']).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
g_cnt = d.groupby(['pitcher', 'pt', 'cnt']).size().unstack(fill_value=0).reindex(columns=CNT, fill_value=0)
g_hand = d.groupby(['pitcher', 'pt', 'samehand']).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
# 2-2. 분포 (share) : 이 구종 투구 가운데 직전 공 종류 · 존 비율
g_prev = d.groupby(['pitcher', 'pt', 'prev']).size().unstack(fill_value=0).reindex(columns=PREV, fill_value=0)
g_zone = d.groupby(['pitcher', 'pt', 'zn']).size().unstack(fill_value=0).reindex(columns=ZONES, fill_value=0)
g_all = d.groupby(['pitcher', 'pt']).agg(n_all=('re_p', 'size'), rv=('re_p', 'sum'), rv_n=('re_p', 'count'),
                                        sw=('swing', 'sum'), wh=('whiff', 'sum'), csw=('csw', 'sum'))

idx = pd.MultiIndex.from_frame(meta[['pitcher', 'pt']])
P = pd.DataFrame(index=idx)
den_c = tot_cnt.reindex(idx.get_level_values(0)).to_numpy()
num_c = g_cnt.reindex(idx).fillna(0).to_numpy()
for j, c in enumerate(CNT):
    P[f'cnt_{c}'] = np.where(den_c[:, j] >= MIN_CTX, num_c[:, j] / np.maximum(den_c[:, j], 1), np.nan)
pr = g_prev.reindex(idx).fillna(0).to_numpy()
pr = pr / np.maximum(pr.sum(1, keepdims=True), 1)
for j, p in enumerate(PREV):
    P[f'prev_{p}'] = pr[:, j]
zo = g_zone.reindex(idx).fillna(0).to_numpy()
zo = zo / np.maximum(zo.sum(1, keepdims=True), 1)
for j, zz in enumerate(ZONES):
    P[f'zone_{zz}'] = zo[:, j]
den_h = tot_hand.reindex(idx.get_level_values(0)).to_numpy()
num_h = g_hand.reindex(idx).fillna(0).to_numpy()
for j, h in enumerate(['same', 'opp']):
    P[f'hand_{h}'] = np.where(den_h[:, j] >= MIN_CTX, num_h[:, j] / np.maximum(den_h[:, j], 1), np.nan)
P = P[FEATS]
log(f'  사용 프로필 {P.shape[1]}차원 (카운트 구사율 5 · 직전 공 5 · 존 13 · 타자 손 구사율 2)')

# ---------------------------------------------------------------------------
# 3. 성적 (평점) : run value/100구, 같은 구종 평균 쪽으로 경험적 베이즈 수축
# ---------------------------------------------------------------------------
G = meta.drop(columns=['sw', 'wh', 'whiff']).join(g_all, on=['pitcher', 'pt'])
G['rv100'] = G['rv'] / G['rv_n'] * 100
G['whiff'] = G['wh'] / G['sw'].where(G['sw'] > 0)
G['csw_rate'] = G['csw'] / G['n_all']
s2 = d.groupby(['pitcher', 'pt'])['re_p'].var().reindex(idx).to_numpy()      # 투구 단위 분산
G['s2'] = s2


def shrink(G, val, n, s2col, by='pt'):
    """method of moments : tau² = var(그룹 평균) − mean(s²/n) (구종별), n0 = 평균 s² / tau²"""
    out, n0s = np.empty(len(G)), {}
    for pt, g in G.groupby(by):
        x, m, v = g[val].to_numpy(), g[n].to_numpy(), g[s2col].to_numpy()
        mu = np.average(x, weights=m)
        tau2 = max(np.var(x) - np.nanmean(v / m), 1e-6)
        n0 = np.nanmean(v) / tau2
        out[g.index] = (m * x + n0 * mu) / (m + n0)
        n0s[pt] = round(float(n0), 1)
    return out, n0s


G['rv_x'] = G['rv100'] / 100                     # 투구당 단위로 수축 후 다시 100구 단위
G['rv_shr'], N0 = shrink(G, 'rv_x', 'rv_n', 's2')
G['rv_shr'] *= 100
log(f'  run value 수축 n0 (구종별, 투구 수) : {N0}')

# ---------------------------------------------------------------------------
# 4. 구위 이웃 (같은 구종, 같은 투수 제외) · 성적 갭 · kNN-CF 추천
# ---------------------------------------------------------------------------
U, _, _ = es.standardize(vm)
pts, pid = G['pt'].to_numpy(), G['pitcher'].to_numpy()
Pm = P.to_numpy()
sd_pt = {pt: np.nanstd(Pm[pts == pt], 0) for pt in np.unique(pts)}       # 같은 구종 투수들 사이의 표준편차 (차이 크기 단위)
nb_idx, nb_sim = np.full((len(G), K), -1), np.full((len(G), K), np.nan)
for i in range(len(G)):
    cand = np.where((pts == pts[i]) & (pid != pid[i]))[0]
    if len(cand) == 0:
        continue
    s = U[cand] @ U[i]
    o = np.lexsort((cand, -s))[:K]
    nb_idx[i, :len(o)], nb_sim[i, :len(o)] = cand[o], s[o]
rv = G['rv_shr'].to_numpy()
nb_rv = np.where(nb_idx >= 0, rv[np.maximum(nb_idx, 0)], np.nan)
G['n_nb'] = (nb_idx >= 0).sum(1)
G['nb_sim_mean'] = np.nanmean(nb_sim, 1)
G['nb_rv_mean'] = np.nanmean(nb_rv, 1)
G['gap'] = G['rv_shr'] - G['nb_rv_mean']
log(f'  이웃 {K}명 평균 코사인 {np.nanmean(nb_sim):.3f}, 갭 표준편차 {G["gap"].std():.2f} (RV/100구)')

rows = []
for i in range(len(G)):
    m = nb_idx[i] >= 0
    j, sim = nb_idx[i][m], nb_sim[i][m]
    better = rv[j] - rv[i]
    w = np.clip(sim, 0, None) * np.clip(better, 0, None)
    if w.sum() <= 0:
        continue
    prof = Pm[j]
    ok = ~np.isnan(prof)
    wf = (w[:, None] * ok)
    target = np.where(wf.sum(0) > 0, np.nansum(np.where(ok, prof, 0) * w[:, None], 0) / np.maximum(wf.sum(0), 1e-12), np.nan)
    diff = target - Pm[i]
    zdiff = diff / np.where(sd_pt[pts[i]] > 0.005, sd_pt[pts[i]], np.nan)
    zdiff[np.abs(diff) < MIN_DIFF] = np.nan
    order = np.argsort(-np.nan_to_num(np.abs(zdiff), nan=-1))[:TOP]
    for r, f in enumerate(order):
        if np.isnan(zdiff[f]):
            continue
        rows.append({'pitcher': pid[i], 'pt': pts[i], 'rank': r + 1, 'feature': FEATS[f], 'label': LAB[FEATS[f]], 'kind': KIND[FEATS[f]],
                     'self': Pm[i, f], 'better_nb': target[f], 'diff': diff[f], 'z': zdiff[f],
                     'n_better': int((better > 0).sum()), 'w_sum': float(w.sum())})
R = pd.DataFrame(rows)
log(f'  추천이 나온 투수×구종 {R[["pitcher", "pt"]].drop_duplicates().shape[0]:,} / {len(G):,} (더 좋은 이웃이 없으면 추천 없음)')


def sentence(r):
    """서술형 한 문장 (명령·코칭 어투 없음)"""
    a, b = f'{r.better_nb:.0%}', f'{r.self:.0%}'
    if r.feature.startswith('hand_'):
        return f'{r.label} 상대로 이 구종을 던진 비율 : 성적이 더 좋은 이웃 {a}, 이 투수 {b}'
    if r.kind == 'rate':
        return f'{r.label}에서 이 구종을 던진 비율 : 성적이 더 좋은 이웃 {a}, 이 투수 {b}'
    if r.feature == 'prev_first':
        return f'타석 첫 공으로 던진 비율 : 성적이 더 좋은 이웃 {a}, 이 투수 {b}'
    if r.feature.startswith('prev_'):
        return f'직전 공이 {r.label}인 비율 : 성적이 더 좋은 이웃 {a}, 이 투수 {b}'
    return f'{r.label}에 던진 비율 : 성적이 더 좋은 이웃 {a}, 이 투수 {b}'


R['text'] = [sentence(r) for r in R.itertuples()]

# ---------------------------------------------------------------------------
# 5. 사례 : 구종별로 갭이 가장 큰(음수) 300구 이상 투수×구종, 가장 성적이 좋은 이웃과 쌍
# ---------------------------------------------------------------------------
gi = G.reset_index(drop=True)
cand = gi[(gi['n_all'] >= 300) & gi['gap'].notna()].copy()
cand['ptn'] = cand.groupby('pt')['pt'].transform('size')
cand = cand[cand['ptn'] >= 20]
picks = cand.sort_values('gap').groupby('pt').head(2).sort_values('gap').head(N_CASES)
cases = []
for i, r in picks.iterrows():
    m = nb_idx[i] >= 0
    j = nb_idx[i][m]
    best = j[np.argmax(rv[j])]
    rec = R[(R['pitcher'] == r['pitcher']) & (R['pt'] == r['pt'])].sort_values('rank')
    cases.append({
        'pt': r['pt'], 'pitcher': r['pitcher'], 'name': r['name'], 'n': int(r['n_all']), 'stuff': round(r['stuff'], 1),
        'rv100': round(r['rv100'], 2), 'rv_shr': round(r['rv_shr'], 2), 'whiff': round(r['whiff'], 3),
        'nb_rv_mean': round(r['nb_rv_mean'], 2), 'gap': round(r['gap'], 2), 'nb_sim_mean': round(r['nb_sim_mean'], 3),
        'twin': gi.loc[best, 'name'], 'twin_n': int(gi.loc[best, 'n_all']), 'twin_stuff': round(gi.loc[best, 'stuff'], 1),
        'twin_rv_shr': round(rv[best], 2), 'twin_whiff': round(gi.loc[best, 'whiff'], 3),
        'twin_sim': round(float(nb_sim[i][list(nb_idx[i]).index(best)]), 3),
        **{f'diff{t + 1}': (rec.iloc[t]['text'] if t < len(rec) else '') for t in range(TOP)},
    })
C = pd.DataFrame(cases)

# ---------------------------------------------------------------------------
# 6. 간단 점검 (B단계 전 기술 통계) : 갭과 구위·표본·프로필 거리의 관계
# ---------------------------------------------------------------------------
pdist = np.full(len(G), np.nan)
for i in range(len(G)):
    m = nb_idx[i] >= 0
    if not m.any():
        continue
    zi = Pm[i] / np.where(sd_pt[pts[i]] > 0.005, sd_pt[pts[i]], np.nan)
    zj = Pm[nb_idx[i][m]] / np.where(sd_pt[pts[i]] > 0.005, sd_pt[pts[i]], np.nan)
    pdist[i] = np.nanmean(np.sqrt(np.nanmean((zj - zi) ** 2, 1)))
G['profile_dist'] = pdist
spear = lambda a, b: float(pd.Series(G[a]).corr(pd.Series(G[b]), method='spearman'))
checks = {
    'gap~|구위 평균 차|': float(pd.Series(G['gap']).corr((G['stuff'] - G['stuff'].mean()).abs(), method='spearman')),
    'gap~stuff': spear('gap', 'stuff'),
    'rv_shr~stuff': spear('rv_shr', 'stuff'),
    '|gap|~profile_dist': float(G['gap'].abs().corr(G['profile_dist'], method='spearman')),
    'gap~n': spear('gap', 'n_all'),
}
log('점검 (Spearman) :', {k: round(v, 3) for k, v in checks.items()})

save(G.drop(columns=['s2', 'rv_x']).round(4), 'groups.csv')
save(R.round(4), 'recos.csv')
save(C, 'cases.csv')
summary = {
    'season': SEASON, 'as_of': as_of, 'groups': int(len(G)), 'pitchers': int(G['pitcher'].nunique()), 'k': K,
    'neighbor_space': 'HOF-Net-R ZIB 은닉 64 평균, 차원별 표준화 코사인, 같은 구종',
    'profile_features': FEATS, 'min_ctx': MIN_CTX, 'min_diff': MIN_DIFF, 'shrink_n0': N0,
    'nb_sim_mean': round(float(np.nanmean(nb_sim)), 3), 'gap_sd': round(float(G['gap'].std()), 3),
    'with_reco': int(R[['pitcher', 'pt']].drop_duplicates().shape[0]), 'checks': {k: round(v, 3) for k, v in checks.items()},
}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
log('사례')
for c in cases:
    log(f"  [{c['pt']}] {c['name']} RV {c['rv_shr']:+.2f} (이웃 평균 {c['nb_rv_mean']:+.2f}, 갭 {c['gap']:+.2f}) ↔ {c['twin']} RV {c['twin_rv_shr']:+.2f} (코사인 {c['twin_sim']})")
    for t in range(TOP):
        if c[f'diff{t + 1}']:
            log(f"      - {c[f'diff{t + 1}']}")
log('끝')
