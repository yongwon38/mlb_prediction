"""
SABR 연구상 출품용 검증 패키지 : 웹 기본 CHIN E20-F vs LGBM v4 vs HOF-Net-R (같은 표본 · 같은 지표)

실행 : python experiments/sabr_validation.py
  V1 타당성      : 투수×구종 (100구+) 평균 구위 vs whiff% · xwOBAcon Spearman ρ
                   (2025 검증 1개월 = 12/13 G1 대조, 2024 · 2026 = 표본 밖 시즌 전체), 2026 Δρ 투수 군집 bootstrap 1000
  V2 연도 간 안정성 : 투수×구종 평균 구위 r (2024→25, 25→26) vs 같은 쌍의 whiff% r
  V3 다음 시즌 예측력 : ρ(N 시즌 구위, N+1 whiff%) vs ρ(N 시즌 whiff%, N+1 whiff%) — 같은 투수×구종 집합
  V4 반분 신뢰도 (2026) : 투수별 등판일 홀짝으로 나눈 평균 구위 · whiff% 의 r -> 신뢰도 0.5 에 필요한 투구 · 스윙 수
  근거 (CHIN, 2026) : 투수×구종 헛스윙 경로 · 약한 타구 경로 점수, 리그 상호작용 집합 평균 |LIC|, 구종별 평균 구위
학습 구간 = 2025 정규시즌 2025-08-28 까지 (meta.json valid_start). 정규시즌만 (프레임 캐시 = 정규시즌), waste 볼 제외, seed 42
출력 : outputs/sabr/ (metrics_*.csv · leaders_*.csv · interactions.csv · by_pitch_type.csv · summary.json · log.txt)
"""
import _root  # noqa: F401  프로젝트 루트 기준으로 실행 (experiments/_root.py)
import json, os, sys, time, warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count()))
import joblib
import numpy as np
import pandas as pd
from scipy import stats

import export_web_data as ew
import stuff_model as sm
import stuff_pipeline as sp

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
OUT = os.path.join('outputs', 'sabr')
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join('outputs', 'vaa_exp', 'cache')
SEED = 42
MIN_N = 100
T0 = time.time()
LOG = open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8')
rng = np.random.default_rng(SEED)


def log(*a):
    s = f'[{time.time() - T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


MODELS = {'CHIN E20-F': 'chin', 'LGBM v4': 'v4', 'HOF-Net-R': 'hof_r'}
loaded = {k: (sm.load_model(os.path.join('models', d)), joblib.load(os.path.join('models', d, 'stage4_stuff_scaler.joblib')))
          for k, d in MODELS.items()}
FEATS = loaded['LGBM v4'][0].input_features
cols = sorted(set(FEATS) | {'pitcher', 'game_date', 'description', 'type', 'estimated_woba_using_speedangle', 'waste', 'pitch_type'})
fr = {y: pd.read_parquet(os.path.join(CACHE, f'frame_{y}.parquet'), columns=cols) for y in (2024, 2025, 2026)}
valid_start = pd.Timestamp(pd.read_json(os.path.join(CACHE, 'meta.json'), typ='series')['valid_start'])
for y, d in fr.items():
    d['pitch_type'] = d['pitch_type'].astype(str)
    d['swing'] = d['description'].isin(ew.SWING_DESC)
    d['whiff'] = d['description'].isin(sp.WHIFF_DESC)
    d['xc'] = d['estimated_woba_using_speedangle'].where(d['type'] == 'X')
    log(y, len(d), '구', d['game_date'].min().date(), '~', d['game_date'].max().date())
is_tr = (fr[2025]['game_date'] < valid_start).to_numpy()

# ---------------------------------------------------------------- 점수 (20~80, waste 제외)
for name, (m, sc) in loaded.items():
    for y, d in fr.items():
        pred = m.predict(d[FEATS])
        d[name] = pd.Series(sc.transform(pred).astype('float64'), index=d.index).where(~d['waste'])
    log('점수', name, {y: round(float(fr[y][name].mean()), 2) for y in fr})


def groups(d, min_n=MIN_N):
    """투수×구종 집계 (투구 수 min_n 이상) : 모델별 평균 구위, whiff%, xwOBAcon"""
    agg = {'n': ('swing', 'size'), 'sw': ('swing', 'sum'), 'wh': ('whiff', 'sum'), 'xc': ('xc', 'mean')}
    agg.update({k: (k, 'mean') for k in MODELS})
    g = d.groupby(['pitcher', 'pitch_type'], observed=True).agg(**agg)
    g = g[g['n'] >= min_n]
    g['whiff%'] = g['wh'] / g['sw']
    return g


rho = lambda a, b: float(stats.spearmanr(a, b, nan_policy='omit').statistic)

# ---------------------------------------------------------------- V1 타당성
samples = {'2025 검증 1개월 (표본 밖)': fr[2025][~is_tr], '2025 시즌 전체 (대부분 학습)': fr[2025],
           '2024 시즌 (표본 밖)': fr[2024], '2026 시즌 (표본 밖)': fr[2026]}
v1 = []
for lab, d in samples.items():
    g = groups(d)
    for k in MODELS:
        v1.append({'sample': lab, 'model': k, 'groups': len(g), 'rho_whiff': rho(g[k], g['whiff%']), 'rho_xwobacon': rho(g[k], g['xc'])})
v1 = pd.DataFrame(v1)
save(v1, 'metrics_validity.csv', index=False)
log('V1 타당성\n' + v1.round(3).to_string())

# 2026 Δρ (CHIN − 비교 모델) 투수 군집 bootstrap
g26 = groups(fr[2026]).reset_index()
pids = g26['pitcher'].unique()
by_p = {p: i for p, i in g26.groupby('pitcher').indices.items()}
boot = {f'CHIN − {k}': [] for k in ('LGBM v4', 'HOF-Net-R')}
for _ in range(1000):
    idx = np.concatenate([by_p[p] for p in rng.choice(pids, len(pids))])
    s = g26.iloc[idx]
    rc = rho(s['CHIN E20-F'], s['whiff%'])
    for k in ('LGBM v4', 'HOF-Net-R'):
        boot[f'CHIN − {k}'].append(rc - rho(s[k], s['whiff%']))
delta = pd.DataFrame([{'pair': k, 'delta_mean': np.mean(v), 'ci_lo': np.percentile(v, 2.5), 'ci_hi': np.percentile(v, 97.5)}
                      for k, v in boot.items()])
save(delta, 'metrics_validity_delta_2026.csv', index=False)
log('V1 2026 Δρ bootstrap\n' + delta.round(3).to_string())

# ---------------------------------------------------------------- V2 안정성 · V3 예측력
gy = {y: groups(d) for y, d in fr.items()}
v23 = []
for a, b in [(2024, 2025), (2025, 2026)]:
    j = gy[a].join(gy[b], how='inner', lsuffix='_a', rsuffix='_b')
    r = {'pair': f'{a}→{b}', 'groups': len(j),
         'r_whiff_self': float(np.corrcoef(j['whiff%_a'], j['whiff%_b'])[0, 1]),
         'rho_whiff_next_from_whiff': rho(j['whiff%_a'], j['whiff%_b'])}
    for k in MODELS:
        r[f'r_stuff_self | {k}'] = float(np.corrcoef(j[f'{k}_a'], j[f'{k}_b'])[0, 1])
        r[f'rho_whiff_next_from_stuff | {k}'] = rho(j[f'{k}_a'], j['whiff%_b'])
    v23.append(r)
v23 = pd.DataFrame(v23).set_index('pair')
save(v23, 'metrics_stability_predictive.csv')
log('V2 · V3\n' + v23.T.round(3).to_string())

# ---------------------------------------------------------------- V4 반분 신뢰도 (2026)
d = fr[2026].copy()
day = d.groupby('pitcher')['game_date'].rank(method='dense').astype(int)
d['half'] = day % 2
agg = {'n': ('swing', 'size'), 'sw': ('swing', 'sum'), 'wh': ('whiff', 'sum')}
agg.update({k: (k, 'mean') for k in MODELS})
h = d.groupby(['pitcher', 'pitch_type', 'half'], observed=True).agg(**agg).unstack('half')
h = h[(h['n'][0] >= MIN_N // 2) & (h['n'][1] >= MIN_N // 2)]
ptype = h.index.get_level_values('pitch_type')
v4r = []
for within in (False, True):    # within = 구종 평균을 뺀 값 (구종 구성 차이가 신뢰도를 부풀리지 않게)
    for k in list(MODELS) + ['whiff%']:
        if k == 'whiff%':
            x0, x1, size = h['wh'][0] / h['sw'][0], h['wh'][1] / h['sw'][1], float((h['sw'][0] + h['sw'][1]).mean() / 2)
            unit = 'swings'
        else:
            x0, x1, size, unit = h[k][0], h[k][1], float(((h['n'][0] + h['n'][1]) / 2).mean()), 'pitches'
        ok = (x0.notna() & x1.notna()).to_numpy()
        x0, x1, pt_ = x0[ok], x1[ok], ptype[ok]
        if within:
            x0 = x0 - x0.groupby(pt_).transform('mean')
            x1 = x1 - x1.groupby(pt_).transform('mean')
        r = float(np.corrcoef(x0, x1)[0, 1])
        # 반쪽 평균 크기 m 에서 r = m / (m + K)  ->  K = 신뢰도 0.5 에 필요한 표본 수
        v4r.append({'metric': k, 'within_pitch_type': within, 'groups': len(x0), 'split_half_r': r, 'avg_half_size': size, 'unit': unit,
                    'n_for_reliability_0.5': size * (1 - r) / r if r > 0 else np.nan})
v4r = pd.DataFrame(v4r)
save(v4r, 'metrics_split_half_2026.csv', index=False)
log('V4 반분 신뢰도\n' + v4r.round(3).to_string())

# ---------------------------------------------------------------- 근거 : CHIN 고유 분해 (2026)
chin, chin_sc = loaded['CHIN E20-F']
d = fr[2026][~fr[2026]['waste']].reset_index(drop=True)
G = len(ew.EXPLAIN_GROUPS)
S0 = float(chin_sc.transform([chin.base])[0])
whiff_pts, lic_abs, lic_sum, names = np.zeros(len(d)), None, None, None
CH = 131072
for i in range(0, len(d), CH):
    sl = slice(i, min(len(d), i + CH))
    X = d.iloc[sl][FEATS]
    e = chin.explain_native(X)
    pred = e['pred']
    score = chin_sc.transform(pred)
    k, near = ew.score_factor(chin_sc, pred, score, S0, e['lfc'].sum(axis=1))
    whiff_pts[sl] = (e['lfc_w_g'] * k[:, None]).sum(1)
    lic = e['lic'] * k[:, None]
    lic_abs = np.abs(lic).sum(0) if lic_abs is None else lic_abs + np.abs(lic).sum(0)
    lic_sum = lic.sum(0) if lic_sum is None else lic_sum + lic.sum(0)
    names = e['set_names']
    log('분해', sl.stop, '/', len(d))
d['whiff_path'] = whiff_pts
d['contact_path'] = d['CHIN E20-F'] - S0 - d['whiff_path']
inter = pd.DataFrame({'set': [' × '.join(s) if isinstance(s, (list, tuple)) else str(s) for s in names],
                      'groups': [json.dumps([int(j) for j in s]) for s in chin.inter_sets],    # EXPLAIN_GROUPS 번호 (한 개 = 그룹 내부)
                      'mean_abs_pts': lic_abs / len(d), 'mean_pts': lic_sum / len(d)}).sort_values('mean_abs_pts', ascending=False)
save(inter, 'interactions.csv', index=False)
log('상호작용 상위\n' + inter.head(10).round(3).to_string())

people = json.load(open(os.path.join('web_cache', 'people.json'), encoding='utf-8'))
_idx = os.path.join('web', 'public', 'data', '2026', 'index.json')    # 웹 export 의 2026 투수 이름 (people.json 에 없는 선수 보완)
if os.path.exists(_idx):
    people.update({str(p['id']): p['name'] for p in json.load(open(_idx, encoding='utf-8'))['pitchers']})
L = d.groupby(['pitcher', 'pitch_type'], observed=True).agg(n=('swing', 'size'), stuff=('CHIN E20-F', 'mean'), whiff_path=('whiff_path', 'mean'),
                                                             contact_path=('contact_path', 'mean'), sw=('swing', 'sum'), wh=('whiff', 'sum'),
                                                             xc=('xc', 'mean')).query('n >= 300').reset_index()
L['whiff%'] = L['wh'] / L['sw']
L['name'] = L['pitcher'].astype(str).map(people).fillna(L['pitcher'].astype(str))
keep = ['name', 'pitcher', 'pitch_type', 'n', 'stuff', 'whiff_path', 'contact_path', 'whiff%', 'xc']
save(L.nlargest(15, 'stuff')[keep], 'leaders_stuff_2026.csv', index=False)
save(L.nlargest(15, 'whiff_path')[keep], 'leaders_whiff_path_2026.csv', index=False)
save(L.nlargest(15, 'contact_path')[keep], 'leaders_contact_path_2026.csv', index=False)
log('헛스윙 경로 상위\n' + L.nlargest(10, 'whiff_path')[keep].round(3).to_string())
log('약한 타구 경로 상위\n' + L.nlargest(10, 'contact_path')[keep].round(3).to_string())
path_rho = {'rho(whiff_path, whiff%)': rho(L['whiff_path'], L['whiff%']), 'rho(contact_path, xwOBAcon)': rho(L['contact_path'], L['xc']),
            'rho(whiff_path, xwOBAcon)': rho(L['whiff_path'], L['xc']), 'rho(contact_path, whiff%)': rho(L['contact_path'], L['whiff%']),
            'groups_300plus': int(len(L))}
log('경로 타당성', {k: round(v, 3) for k, v in path_rho.items()})

bpt = d.groupby('pitch_type').agg(n=('swing', 'size'), **{k: (k, 'mean') for k in MODELS}, whiff_path=('whiff_path', 'mean'),
                                  contact_path=('contact_path', 'mean'), sw=('swing', 'sum'), wh=('whiff', 'sum')).query('n >= 5000')
bpt['whiff%'] = bpt['wh'] / bpt['sw']
save(bpt.drop(columns=['sw', 'wh']).sort_values('CHIN E20-F', ascending=False), 'by_pitch_type.csv')
log('구종별\n' + bpt.round(3).to_string())

summary = {'S0': S0, 'valid_start': str(valid_start.date()), 'path_validity': path_rho,
           'n_pitches': {str(y): int((~fr[y]['waste']).sum()) for y in fr}}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
log('끝')
