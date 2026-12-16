"""
SABR 출품 원고 v2 검증 패키지 (2026-12-17 피드백 반영) : 웹 기본 CHIN E20-F 중심, LGBM v4 · HOF-Net-R 비교
v1 (experiments/sabr_validation.py -> outputs/sabr) 은 원본 원고 보존용으로 그대로 둔다.

실행 : python experiments/sabr_validation_v2.py   (프로젝트 루트, anaconda3 python)
  S0 (피드백 4.7) 표본 정의 통일 : eligible = 점수가 매겨진 투구 (waste 볼 · 사구 · 트래킹 결측 제외).
                  그룹 크기 · 평균 구위 · 결과를 모두 eligible 투구에서 계산 (v1 은 그룹 크기만 전체 투구)
  V1~V4         : v1 과 같은 계산을 S0 표본으로. V3 의 2024→25 는 소급 (모델이 2025 결과로 학습), 2025→26 이 시간 순서 검증 (4.4)
  H  (4.1, 4.2) : 헤드 원출력 π̂ (= P(헛스윙 | 헛스윙 ∪ 인플레이)) · μ̂ (인플레이 타구 가치 score). 실제 W/(W+B) · W/Swing 대비 보정
  A  (6-A)      : 구종 내 경로 타당성. {헛스윙 경로, 타구 경로, π̂, μ̂} × {whiff%, xwOBAcon, GB%, Barrel%}, 투수 군집 bootstrap
  B  (6-B)      : 같은 총점, 다른 구성. M0 y ~ 구종 + S + S², M1 = M0 + R (R = 헛스윙 경로 − 타구 경로). 2025 적합 -> 2026 표본 밖 R²
                  + 구종 × 총점 5분위 칸 안 R 삼분위 결과 차이 + 같은 구종 짝 비교
  C1 (5.1)      : 같은 점수 · 다른 경로 사례 (Meyer ST vs Bassitt CU, 같은 구종 짝)
  C2 (5.2)      : 싱커. 학습 타깃 대비 예측 편향, 실제 가치 (run value), 싱커 안 타구 억제
  C3 (5.3)      : 반례. 표본 잡음 · 로케이션 · 타깃 불일치 · 헤드 결합
  R  (4.6)      : 실측 안정화 곡선 (무작위 n 구 두 묶음, 구종 평균 제거)
  T  (4.5)      : 2026 좌표 민감도. plate 가운데(8.5/12 ft) 기준 좌표를 앞면(17/12 ft)으로 환산해 다시 채점 (재학습 없음)
학습 구간 = 2025 정규시즌 2025-08-28 까지 (meta.json valid_start). 정규시즌만, seed 42. 출력 : outputs/sabr_v2/
"""
import _root  # noqa: F401  프로젝트 루트 기준으로 실행 (experiments/_root.py)
import json, os, sys, time, warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count()))
import joblib
import numpy as np
import pandas as pd
import torch
from scipy import stats

import export_web_data as ew
import stuff_model as sm
import stuff_pipeline as sp

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
OUT = os.path.join('outputs', 'sabr_v2')
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join('outputs', 'vaa_exp', 'cache')
SEED = 42
MIN_N = 100       # 검증 그룹 (투수×구종 eligible 투구 수)
LEAD_N = 300      # 리더보드 · 경로 분석 그룹
NBOOT = 1000
CHK = 131072
T0 = time.time()
LOG = open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8')
rng = np.random.default_rng(SEED)


def log(*a):
    s = f'[{time.time() - T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


def rho(a, b):
    return float(stats.spearmanr(a, b, nan_policy='omit').statistic)


def wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan


def pitcher_boot(g, fn, B=NBOOT, seed=SEED):
    """투수 군집 bootstrap : 투수를 복원추출하고 그 투수의 그룹을 모두 넣는다. fn(sample) -> 1차원 배열"""
    r = np.random.default_rng(seed)
    gp = g.reset_index(drop=True)
    idx = gp.groupby('pitcher').indices
    pids = np.array(list(idx))
    out = []
    for _ in range(B):
        s = gp.iloc[np.concatenate([idx[p] for p in r.choice(pids, len(pids))])]
        out.append(np.atleast_1d(fn(s)))
    a = np.array(out, dtype=float)
    return np.nanpercentile(a, 2.5, axis=0), np.nanpercentile(a, 97.5, axis=0)


# ---------------------------------------------------------------- 모델 · 프레임
MODELS = {'CHIN E20-F': 'chin', 'LGBM v4': 'v4', 'HOF-Net-R': 'hof_r'}
CH = 'CHIN E20-F'
loaded = {k: (sm.load_model(os.path.join('models', d)), joblib.load(os.path.join('models', d, 'stage4_stuff_scaler.joblib')))
          for k, d in MODELS.items()}
FEATS = loaded['LGBM v4'][0].input_features
chin, chin_sc = loaded[CH]
S0 = float(chin_sc.transform([chin.base])[0])
PHYS = ['release_speed', 'pfx_x', 'pfx_z', 'vaa', 'vaa_adj', 'release_spin_rate', 'arm_angle', 'release_extension',
        'velo_diff', 'ivb_diff', 'hb_diff']
cols = sorted(set(FEATS) | set(PHYS) | {'pitcher', 'game_date', 'description', 'type', 'events', 'estimated_woba_using_speedangle',
                                        'waste', 'pitch_type', 'zone', 'plate_x', 'plate_z', 'plate_z_norm',
                                        'vx0', 'vy0', 'vz0', 'ax', 'ay', 'az'})
fr = {y: pd.read_parquet(os.path.join(CACHE, f'frame_{y}.parquet'), columns=cols + (['y3'] if y == 2025 else []))
      for y in (2024, 2025, 2026)}
valid_start = pd.Timestamp(pd.read_json(os.path.join(CACHE, 'meta.json'), typ='series')['valid_start'])
for y, d in fr.items():
    d['pitch_type'] = d['pitch_type'].astype(str)
    d['elig'] = ~d['waste'].fillna(True).astype(bool)
    d['swing'] = d['description'].isin(ew.SWING_DESC)
    d['whiff'] = d['description'].isin(sp.WHIFF_DESC)
    d['xc'] = d['estimated_woba_using_speedangle'].where(d['type'] == 'X')
    log(y, len(d), '구, eligible', int(d['elig'].sum()), d['game_date'].min().date(), '~', d['game_date'].max().date())

# ---------------------------------------------------------------- 원 Statcast 결합 (궤적 키)
KEY = ['pitcher', 'game_date', 'vy0', 'vz0', 'az', 'release_speed', 'description']
RAW = ['launch_speed', 'launch_angle', 'bb_type', 'launch_speed_angle', 'delta_run_exp', 'sz_top', 'sz_bot', 'hc_x', 'hc_y',
       'attack_angle', 'vx0', 'ax', 'plate_x', 'plate_z']


def attach_raw(y, pkl):
    d = fr[y]
    g = pd.read_pickle(pkl)
    g = g[g['game_type'] == 'R'].copy()
    g['game_date'] = pd.to_datetime(g['game_date'])
    g = g.drop_duplicates(KEY)[KEY + RAW].rename(columns={'vx0': 'vx0_raw', 'ax': 'ax_raw', 'plate_x': 'plate_x_raw', 'plate_z': 'plate_z_raw'})
    key = d[KEY].copy()
    key['_i'] = np.arange(len(d))
    m = key.merge(g, on=KEY, how='left').drop_duplicates('_i').sort_values('_i')
    assert len(m) == len(d)
    for c in g.columns:
        if c not in KEY:
            d[c] = m[c].to_numpy()
    ok = d['sz_top'].notna().mean()
    log(f'{y} 원 Statcast 결합 {ok:.5f} (plate_z 일치 {np.isclose(d["plate_z"], d["plate_z_raw"]).mean():.5f})')


attach_raw(2026, 'games_26.pkl')
attach_raw(2025, 'games_25_final.pkl')

# ---------------------------------------------------------------- 타구 가치 score (1·2단계, 학습 타깃과 같은 모델)
rf = joblib.load(os.path.join('models', 'stage1_hit_rf.joblib'))
cal = joblib.load(os.path.join('models', 'stage2_gamma_beta.joblib'))


def hit_score(d):
    bip = sp.inplay_mask(d) & d['launch_speed'].notna() & d['launch_angle'].notna()
    X = pd.DataFrame({'spray_angle': sp.spray_angle(d.loc[bip, 'hc_x'], d.loc[bip, 'hc_y']),
                      'launch_speed': d.loc[bip, 'launch_speed'], 'launch_angle': d.loc[bip, 'launch_angle'],
                      'attack_angle': d.loc[bip, 'attack_angle']})[sp.HIT_FEATURES]
    out = pd.Series(np.nan, index=d.index)
    out[bip] = cal.transform(sp.expected_value(rf.predict_proba(X)))
    return out


# 확인 : 2025 학습 타깃 y3 와 같은지 (인플레이 표본 2만 구)
_d25 = fr[2025]
_s = _d25[(_d25['type'] == 'X') & _d25['y3'].notna() & _d25['launch_speed'].notna()].sample(20000, random_state=SEED)
_hs = hit_score(_s)
log('타구 가치 재계산 vs 학습 타깃 y3 (2025 2만 구) : 최대 |차| %.2e, r %.6f' % (np.nanmax(np.abs(_hs - _s['y3'])), np.corrcoef(_hs.fillna(0), _s['y3'])[0, 1]))
fr[2026]['hit_score'] = hit_score(fr[2026])

# ---------------------------------------------------------------- 점수 (20~80, eligible 만)
for name, (m, sc) in loaded.items():
    for y, d in fr.items():
        pred = m.predict(d[FEATS])
        d[name] = pd.Series(sc.transform(pred).astype('float64'), index=d.index).where(d['elig'])
        if name == CH:
            d['pred'] = pred
    log('점수', name, {y: round(float(fr[y][name].mean()), 2) for y in fr})


def heads(X, size=8192):
    """CHIN 헤드 원출력 (member 평균) : π̂ = P(헛스윙 | 헛스윙 ∪ 인플레이), μ̂ = E[타구 가치 score | 인플레이]"""
    F = chin._frame(X)
    b = chin._bias()
    P, M = [], []
    with torch.no_grad():
        for T in chin._iter_terms(F, size):
            eta = b[None] + T.sum(-1)
            P.append(torch.sigmoid(eta[..., 0]).mean(1)); M.append(torch.sigmoid(eta[..., 1]).mean(1))
    return torch.cat(P).numpy(), torch.cat(M).numpy()


for y in (2025, 2026):
    d = fr[y]
    d['pi'], d['mu'] = heads(d[FEATS])
    log(y, 'π̂ 평균 %.4f, μ̂ 평균 %.4f, |pred − (1−π̂)μ̂| 최대 %.2e (member 평균 순서 차이)'
        % (d['pi'].mean(), d['mu'].mean(), np.abs(d['pred'] - (1 - d['pi']) * d['mu']).max()))


# ---------------------------------------------------------------- V1 타당성 (S0 표본)
def groups(d, min_n=MIN_N):
    d = d[d['elig']]
    agg = {'n': ('elig', 'size'), 'sw': ('swing', 'sum'), 'wh': ('whiff', 'sum'), 'xc': ('xc', 'mean')}
    agg.update({k: (k, 'mean') for k in MODELS})
    g = d.groupby(['pitcher', 'pitch_type'], observed=True).agg(**agg)
    g = g[g['n'] >= min_n]
    g['whiff%'] = g['wh'] / g['sw']
    return g


is_tr = (fr[2025]['game_date'] < valid_start).to_numpy()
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

g26 = groups(fr[2026]).reset_index()


def _delta(s):
    rc = rho(s[CH], s['whiff%'])
    return [rc - rho(s['LGBM v4'], s['whiff%']), rc - rho(s['HOF-Net-R'], s['whiff%'])]


lo, hi = pitcher_boot(g26, _delta)
pt = _delta(g26)
delta = pd.DataFrame({'pair': ['CHIN − LGBM v4', 'CHIN − HOF-Net-R'], 'delta': pt, 'ci_lo': lo, 'ci_hi': hi})
save(delta, 'metrics_validity_delta_2026.csv', index=False)
log('V1 2026 Δρ bootstrap\n' + delta.round(3).to_string())

# ---------------------------------------------------------------- V2 안정성 · V3 예측력
gy = {y: groups(d) for y, d in fr.items()}
v23 = []
for a, b in [(2024, 2025), (2025, 2026)]:
    j = gy[a].join(gy[b], how='inner', lsuffix='_a', rsuffix='_b')
    r = {'pair': f'{a}→{b}', 'kind': 'retrospective (모델이 2025 결과로 학습)' if a == 2024 else 'forward (시간 순서)', 'groups': len(j),
         'r_whiff_self': float(np.corrcoef(j['whiff%_a'], j['whiff%_b'])[0, 1]),
         'rho_whiff_next_from_whiff': rho(j['whiff%_a'], j['whiff%_b'])}
    for k in MODELS:
        r[f'r_stuff_self | {k}'] = float(np.corrcoef(j[f'{k}_a'], j[f'{k}_b'])[0, 1])
        r[f'rho_whiff_next_from_stuff | {k}'] = rho(j[f'{k}_a'], j['whiff%_b'])
    v23.append(r)
v23 = pd.DataFrame(v23).set_index('pair')
save(v23, 'metrics_stability_predictive.csv')
log('V2 · V3\n' + v23.T.to_string())

# ---------------------------------------------------------------- V4 반분 신뢰도 (2026, 모형 기반)
d = fr[2026][fr[2026]['elig']].copy()
d['half'] = d.groupby('pitcher')['game_date'].rank(method='dense').astype(int) % 2
agg = {'n': ('elig', 'size'), 'sw': ('swing', 'sum'), 'wh': ('whiff', 'sum')}
agg.update({k: (k, 'mean') for k in MODELS})
h = d.groupby(['pitcher', 'pitch_type', 'half'], observed=True).agg(**agg).unstack('half')
h = h[(h['n'][0] >= MIN_N // 2) & (h['n'][1] >= MIN_N // 2)]
ptype = h.index.get_level_values('pitch_type')
v4r = []
for within in (False, True):
    for k in list(MODELS) + ['whiff%']:
        if k == 'whiff%':
            x0, x1, size, unit = h['wh'][0] / h['sw'][0], h['wh'][1] / h['sw'][1], float((h['sw'][0] + h['sw'][1]).mean() / 2), 'swings'
        else:
            x0, x1, size, unit = h[k][0], h[k][1], float(((h['n'][0] + h['n'][1]) / 2).mean()), 'pitches'
        ok = (x0.notna() & x1.notna()).to_numpy()
        x0, x1, pt_ = x0[ok], x1[ok], ptype[ok]
        if within:
            x0 = x0 - x0.groupby(pt_).transform('mean')
            x1 = x1 - x1.groupby(pt_).transform('mean')
        r = float(np.corrcoef(x0, x1)[0, 1])
        v4r.append({'metric': k, 'within_pitch_type': within, 'groups': len(x0), 'split_half_r': r, 'avg_half_size': size, 'unit': unit,
                    'K_model_n_for_reliability_0.5': size * (1 - r) / r if r > 0 else np.nan})
v4r = pd.DataFrame(v4r)
save(v4r, 'metrics_split_half_2026.csv', index=False)
log('V4 반분 신뢰도 (모형 기반)\n' + v4r.round(3).to_string())

# ---------------------------------------------------------------- R 실측 안정화 곡선 (2026)
NS = [5, 10, 20, 50, 100]
REP = 200


def curve(rows, val, min_rows, label):
    """그룹마다 무작위로 2n 개를 뽑아 n 개씩 두 묶음 -> 묶음 평균의 그룹 간 r (구종 평균 제거), REP 회 평균"""
    big = rows.groupby(['pitcher', 'pitch_type'], observed=True)[val].transform('size') >= min_rows
    t = rows.loc[big, ['pitcher', 'pitch_type', val]].reset_index(drop=True)
    gid = t.groupby(['pitcher', 'pitch_type'], observed=True).ngroup().to_numpy()
    gpt = t.groupby(gid)['pitch_type'].first()
    v = t[val].to_numpy(float)
    rr = np.random.default_rng(SEED)
    res = {n: [] for n in NS}
    for _ in range(REP):
        order = np.lexsort((rr.random(len(t)), gid))
        rank = np.empty(len(t), int)
        gs = gid[order]
        start = np.r_[0, np.flatnonzero(np.diff(gs)) + 1]
        cnt = np.diff(np.r_[start, len(gs)])
        rank[order] = np.arange(len(gs)) - np.repeat(start, cnt)
        for n in NS:
            a = pd.Series(v[rank < n]).groupby(gid[rank < n]).mean()
            sel = (rank >= n) & (rank < 2 * n)
            b = pd.Series(v[sel]).groupby(gid[sel]).mean()
            a = a - a.groupby(gpt.loc[a.index].to_numpy()).transform('mean')
            b = b - b.groupby(gpt.loc[b.index].to_numpy()).transform('mean')
            res[n].append(np.corrcoef(a, b)[0, 1])
    return [{'metric': label, 'n': n, 'groups': int(gid.max() + 1), 'r_mean': float(np.mean(res[n])),
             'r_lo': float(np.percentile(res[n], 2.5)), 'r_hi': float(np.percentile(res[n], 97.5))} for n in NS]


d26e = fr[2026][fr[2026]['elig']].copy()
cur = curve(d26e, CH, 2 * max(NS), 'stuff (CHIN, per pitch)')
cur += curve(d26e[d26e['swing']].assign(wh=lambda x: x['whiff'].astype(float)), 'wh', 2 * max(NS), 'whiff% (per swing)')
cur = pd.DataFrame(cur)
Kst = v4r.query('within_pitch_type and metric == @CH')['K_model_n_for_reliability_0.5'].item()
Kwh = v4r.query("within_pitch_type and metric == 'whiff%'")['K_model_n_for_reliability_0.5'].item()
cur['r_model'] = np.where(cur['metric'].str.startswith('stuff'), cur['n'] / (cur['n'] + Kst), cur['n'] / (cur['n'] + Kwh))
save(cur, 'stability_curve_2026.csv', index=False)
log('R 실측 안정화 곡선\n' + cur.round(3).to_string())

# ---------------------------------------------------------------- CHIN 고유 분해 (2025 · 2026 eligible)
GN = [g[0] for g in ew.EXPLAIN_GROUPS]
G = len(GN)


def explain_year(d, gcode=None, ng=0):
    n = len(d)
    X = d[FEATS]
    fw, ft = np.zeros((n, G)), np.zeros((n, G))
    lic_abs = lic_sum = lic_g = None
    names = None
    for i in range(0, n, CHK):
        sl = slice(i, min(n, i + CHK))
        e = chin.explain_native(X.iloc[sl])
        pred = e['pred']
        score = chin_sc.transform(pred)
        k, _ = ew.score_factor(chin_sc, pred, score, S0, e['lfc'].sum(axis=1))
        fw[sl], ft[sl] = e['lfc_w_g'] * k[:, None], e['lfc_g'] * k[:, None]
        lic = e['lic'] * k[:, None]
        lic_abs = np.abs(lic).sum(0) if lic_abs is None else lic_abs + np.abs(lic).sum(0)
        lic_sum = lic.sum(0) if lic_sum is None else lic_sum + lic.sum(0)
        if gcode is not None:
            part = pd.DataFrame(lic).groupby(gcode[sl]).sum().reindex(range(ng), fill_value=0).to_numpy()
            lic_g = part if lic_g is None else lic_g + part
        names = e['set_names']
    return fw, ft, lic_abs, lic_sum, lic_g, names


d25 = fr[2025][fr[2025]['elig']].reset_index(drop=True)
fw25, ft25, *_ = explain_year(d25)
d25['whiff_path'] = fw25.sum(1)
d25['contact_path'] = d25[CH] - S0 - d25['whiff_path']
log('2025 분해 끝')

d = fr[2026][fr[2026]['elig']].reset_index(drop=True)
d['gcode'] = d.groupby(['pitcher', 'pitch_type'], observed=True).ngroup()
NG = int(d['gcode'].max() + 1)
fw, ft, lic_abs, lic_sum, lic_g, set_names = explain_year(d, d['gcode'].to_numpy(), NG)
d['whiff_path'] = fw.sum(1)
d['contact_path'] = d[CH] - S0 - d['whiff_path']
log('2026 분해 끝. 경로 합 확인 : 최대 |S − S0 − Σ기여| %.2e' % np.abs(d[CH] - S0 - ft.sum(1)).max())
inter = pd.DataFrame({'set': [' × '.join(s) if isinstance(s, (list, tuple)) else str(s) for s in set_names],
                      'groups': [json.dumps([int(j) for j in s]) for s in chin.inter_sets],
                      'mean_abs_pts': lic_abs / len(d), 'mean_pts': lic_sum / len(d)}).sort_values('mean_abs_pts', ascending=False)
save(inter, 'interactions.csv', index=False)
log('상호작용 상위\n' + inter.head(10).round(3).to_string())

# ---------------------------------------------------------------- 투구 단위 파생 (2026 eligible)
bip = sp.inplay_mask(d)
d['bip'] = bip
d['bip_s'] = bip & d['hit_score'].notna()
d['tgt'] = d['whiff'] | d['bip_s']
d['y_real'] = np.where(d['whiff'], 0.0, d['hit_score'].where(d['bip_s']))
d['pred_t'] = d['pred'].where(d['tgt'])
d['pi_t'] = d['pi'].where(d['tgt'])
d['mu_b'] = d['mu'].where(d['bip_s'])
d['gb'] = np.where(bip & d['bb_type'].notna(), (d['bb_type'] == 'ground_ball').astype(float), np.nan)
d['barrel'] = np.where(bip & d['launch_speed_angle'].notna(), (d['launch_speed_angle'] == 6).astype(float), np.nan)
d['ev'] = d['launch_speed'].where(bip)
d['la'] = d['launch_angle'].where(bip)
d['cs'] = d['description'] == 'called_strike'
d['foul'] = d['description'].isin(['foul', 'foul_tip', 'foul_bunt', 'bunt_foul_tip'])
d['rv'] = -d['delta_run_exp']                      # 투수 관점 (+ = 실점 억제)
d['rv_sw'] = d['rv'].where(d['swing'])
d['rv_t'] = d['rv'].where(d['tgt'])
d['inzone'] = d['zone'].between(1, 9).astype(float)
d['heart'] = ((d['plate_x'].abs() <= 6.7 / 12) & d['plate_z_norm'].between(1.5 + 1 / 3, 3.5 - 1 / 3)).astype(float)
d['absx'] = d['plate_x'].abs()

people = json.load(open(os.path.join('web_cache', 'people.json'), encoding='utf-8'))
_idx = os.path.join('web', 'public', 'data', '2026', 'index.json')
if os.path.exists(_idx):
    people.update({str(p['id']): p['name'] for p in json.load(open(_idx, encoding='utf-8'))['pitchers']})

AGG = dict(n=('elig', 'size'), stuff=(CH, 'mean'), lgbm=('LGBM v4', 'mean'), hof=('HOF-Net-R', 'mean'),
           whiff_path=('whiff_path', 'mean'), contact_path=('contact_path', 'mean'), pi=('pi', 'mean'), mu=('mu', 'mean'),
           pi_t=('pi_t', 'mean'), mu_b=('mu_b', 'mean'), pred_t=('pred_t', 'mean'), y_real=('y_real', 'mean'),
           sw=('swing', 'sum'), wh=('whiff', 'sum'), foul=('foul', 'sum'), cs=('cs', 'sum'), bip=('bip', 'sum'), nb=('bip_s', 'sum'),
           xc=('xc', 'mean'), xc_sd=('xc', 'std'), nxc=('xc', 'count'), gb=('gb', 'mean'), barrel=('barrel', 'mean'), ev=('ev', 'mean'),
           la=('la', 'mean'), rv=('rv', 'mean'), rv_sw=('rv_sw', 'mean'), rv_t=('rv_t', 'mean'),
           inzone=('inzone', 'mean'), heart=('heart', 'mean'), zn=('plate_z_norm', 'mean'), absx=('absx', 'mean'),
           **{f'ph_{c}': (c, 'mean') for c in PHYS})


def summarize(df, keys):
    g = df.groupby(keys, observed=True).agg(**AGG)
    g['whiff%'] = g['wh'] / g['sw']
    g['w_wb'] = g['wh'] / (g['wh'] + g['nb'])
    g['csw'] = (g['cs'] + g['wh']) / g['n']
    g['foul_sw'] = g['foul'] / g['sw']
    g['R'] = g['whiff_path'] - g['contact_path']
    for c in ('rv', 'rv_sw', 'rv_t'):
        g[c] = g[c] * 100
    return g


GA = summarize(d, ['gcode', 'pitcher', 'pitch_type']).reset_index()
GA['name'] = GA['pitcher'].astype(str).map(people).fillna(GA['pitcher'].astype(str))
fwg = pd.DataFrame(fw).groupby(d['gcode']).mean().reindex(GA['gcode'])
fcg = pd.DataFrame(ft - fw).groupby(d['gcode']).mean().reindex(GA['gcode'])
for j, nm in enumerate(GN):
    GA[f'w_{j}'] = fwg[j].to_numpy()
    GA[f'c_{j}'] = fcg[j].to_numpy()
LIC = lic_g[GA['gcode'].to_numpy()] / GA['n'].to_numpy()[:, None]
save(GA.drop(columns=['gcode']), 'groups_2026_all.csv', index=False)
L = GA[GA['n'] >= LEAD_N].copy()
M = GA[GA['n'] >= MIN_N].copy()
log(f'2026 그룹 : 100구+ {len(M)}, 300구+ {len(L)}')

keep = ['name', 'pitcher', 'pitch_type', 'n', 'stuff', 'whiff_path', 'contact_path', 'pi', 'mu', 'whiff%', 'xc', 'gb', 'barrel', 'nxc']
save(L.nlargest(15, 'stuff')[keep], 'leaders_stuff_2026.csv', index=False)
save(L.nlargest(15, 'whiff_path')[keep], 'leaders_whiff_path_2026.csv', index=False)
save(L.nlargest(15, 'contact_path')[keep], 'leaders_contact_path_2026.csv', index=False)
log('헛스윙 경로 상위\n' + L.nlargest(10, 'whiff_path')[keep].round(3).to_string())
log('타구 경로 상위\n' + L.nlargest(10, 'contact_path')[keep].round(3).to_string())
L[['name', 'pitcher', 'pitch_type', 'n', 'stuff', 'whiff_path', 'contact_path', 'whiff%', 'xc']].round(4).to_json(
    os.path.join(OUT, 'chart_paths.json'), orient='records', force_ascii=False)

# ---------------------------------------------------------------- H 헤드 보정 (4.1)
tg = d[d['tgt']]
dec = pd.qcut(tg['pi'], 10, labels=False)
calib = tg.groupby(dec).agg(pi_hat=('pi', 'mean'), whiff_among_wb=('whiff', 'mean'), n=('whiff', 'size')).reset_index(names='decile')
sw = d[d['swing']]
calib_sw = sw.groupby(pd.qcut(sw['pi'], 10, labels=False)).agg(pi_hat=('pi', 'mean'), whiff_per_swing=('whiff', 'mean')).reset_index(drop=True)
calib = pd.concat([calib, calib_sw[['whiff_per_swing']].rename(columns={'whiff_per_swing': 'whiff_per_swing_same_decile_on_swings'})], axis=1)
save(calib, 'head_calibration_2026.csv', index=False)
H = {'league_pi_hat_on_target': float(tg['pi'].mean()), 'league_W_over_WB': float(tg['whiff'].mean()),
     'league_pi_hat_on_swings': float(sw['pi'].mean()), 'league_W_over_swing': float(sw['whiff'].mean()),
     'league_mu_hat_on_bip': float(d.loc[d['bip_s'], 'mu'].mean()), 'league_hit_score_on_bip': float(d.loc[d['bip_s'], 'hit_score'].mean()),
     'groups300_rho_pi_W_WB': rho(L['pi'], L['w_wb']), 'groups300_rho_pi_whiff%': rho(L['pi'], L['whiff%']),
     'groups300_rho_mu_b_y_bip': rho(L['mu_b'], L['y_real'] / (L['nb'] / (L['wh'] + L['nb'])))}
log('H 헤드 보정', {k: round(v, 4) for k, v in H.items()})
log('H π̂ 십분위\n' + calib.round(3).to_string())

# ---------------------------------------------------------------- A 구종 내 경로 타당성 (6-A)
PRED = ['whiff_path', 'contact_path', 'pi', 'mu']
OUTC = ['whiff%', 'xc', 'gb', 'barrel']


def wrho(s, x, y, min_type=5):
    t = s[['pitch_type', x, y]].dropna()
    t = t[t.groupby('pitch_type')[x].transform('size') >= min_type]
    rx = t.groupby('pitch_type')[x].rank(pct=True)
    ry = t.groupby('pitch_type')[y].rank(pct=True)
    rx = rx - rx.groupby(t['pitch_type']).transform('mean')
    ry = ry - ry.groupby(t['pitch_type']).transform('mean')
    return float(np.corrcoef(rx, ry)[0, 1])


def _A(s):
    return [rho(s[x], s[y]) for x in PRED for y in OUTC] + [wrho(s, x, y) for x in PRED for y in OUTC]


A_pt = _A(L)
A_lo, A_hi = pitcher_boot(L, _A)
rows = []
for i, (kind, x, y) in enumerate([(k, x, y) for k in ('pooled', 'within_pitch_type') for x in PRED for y in OUTC]):
    rows.append({'kind': kind, 'predictor': x, 'outcome': y, 'rho': A_pt[i], 'ci_lo': A_lo[i], 'ci_hi': A_hi[i]})
A = pd.DataFrame(rows)
save(A, 'path_validity_within_type_2026.csv', index=False)
log('A 구종 내 경로 타당성 (300구+)\n' + A.pivot_table(index=['kind', 'predictor'], columns='outcome', values='rho').round(3).to_string())
byt = []
for p, t in L.groupby('pitch_type'):
    if len(t) >= 15:
        byt.append({'pitch_type': p, 'groups': len(t), **{f'{x}~{y}': rho(t[x], t[y]) for x, y in
                                                         [('whiff_path', 'whiff%'), ('pi', 'whiff%'), ('contact_path', 'xc'), ('mu', 'xc'),
                                                          ('contact_path', 'gb'), ('mu', 'gb')]}})
save(pd.DataFrame(byt), 'path_validity_by_type_2026.csv', index=False)
log('A 구종별\n' + pd.DataFrame(byt).round(3).to_string())

# ---------------------------------------------------------------- B 같은 총점, 다른 구성 (6-B)
G25 = summarize(d25.assign(gcode=0, pi_t=np.nan, mu_b=np.nan, pred_t=np.nan, y_real=np.nan, foul=False, cs=False, bip=False,
                           bip_s=False, gb=np.nan, barrel=np.nan, ev=np.nan, la=np.nan, rv=np.nan, rv_sw=np.nan, rv_t=np.nan,
                           inzone=np.nan, heart=np.nan, absx=np.nan),
                ['pitcher', 'pitch_type']).reset_index()
G25 = G25[G25['n'] >= MIN_N]
TYPES = sorted(set(G25['pitch_type']) & set(M['pitch_type']))


def design(g, with_r):
    X = [np.ones(len(g)), g['stuff'] - 50, (g['stuff'] - 50) ** 2]
    X += [(g['pitch_type'] == t).astype(float) for t in TYPES[1:]]
    if with_r:
        X.append(g['R'])
    return np.column_stack(X)


def wls(X, y, w):
    ok = np.isfinite(y) & np.isfinite(w) & (w > 0)
    sw_ = np.sqrt(w[ok])
    beta, *_ = np.linalg.lstsq(X[ok] * sw_[:, None], y[ok] * sw_, rcond=None)
    return beta


def r2w(y, yh, w):
    ok = np.isfinite(y) & np.isfinite(w) & (w > 0)
    y, yh, w = y[ok], yh[ok], w[ok]
    mu_ = (w * y).sum() / w.sum()
    return 1 - (w * (y - yh) ** 2).sum() / (w * (y - mu_) ** 2).sum()


Btr = G25[G25['pitch_type'].isin(TYPES)]
Bte = M[M['pitch_type'].isin(TYPES)].reset_index(drop=True)
Bres = []
for yv, wv in (('whiff%', 'sw'), ('xc', 'nxc')):
    b0 = wls(design(Btr, False), Btr[yv].to_numpy(float), Btr[wv].to_numpy(float))
    b1 = wls(design(Btr, True), Btr[yv].to_numpy(float), Btr[wv].to_numpy(float))
    yh0, yh1 = design(Bte, False) @ b0, design(Bte, True) @ b1
    Bte[f'yh0_{yv}'], Bte[f'yh1_{yv}'] = yh0, yh1

    def _dr2(s, yv=yv, wv=wv):
        y_, w_ = s[yv].to_numpy(float), s[wv].to_numpy(float)
        a, b = r2w(y_, s[f'yh0_{yv}'].to_numpy(), w_), r2w(y_, s[f'yh1_{yv}'].to_numpy(), w_)
        return [a, b, b - a]

    pt_ = _dr2(Bte)
    lo_, hi_ = pitcher_boot(Bte, _dr2)
    # 2026 안에서 다시 적합한 R 계수 (10점당), 투수 군집 bootstrap
    def _coef(s, yv=yv, wv=wv):
        return [wls(design(s, True), s[yv].to_numpy(float), s[wv].to_numpy(float))[-1] * 10]
    c_pt = _coef(Bte)[0]
    c_lo, c_hi = pitcher_boot(Bte, _coef)
    Bres.append({'outcome': yv, 'fit': '2025 (100+)', 'test': '2026 (100+)', 'n_train': len(Btr), 'n_test': len(Bte),
                 'R2_M0': pt_[0], 'R2_M1': pt_[1], 'dR2': pt_[2], 'dR2_lo': lo_[2], 'dR2_hi': hi_[2],
                 'coef_R_per10_2025fit': b1[-1] * 10, 'coef_R_per10_2026': c_pt, 'coef_lo': c_lo[0], 'coef_hi': c_hi[0]})
Bres = pd.DataFrame(Bres)
save(Bres, 'same_grade_regression.csv', index=False)
log('B 회귀 (2025 적합 -> 2026)\n' + Bres.round(4).to_string())

# 경로별 다음 시즌 예측 (2025 경로 -> 2026 결과, 두 시즌 모두 100구+) : 타구 경로가 '다음 시즌 타구 질'을 결과 자체보다 잘 맞히는가
J = G25.set_index(['pitcher', 'pitch_type']).join(M.set_index(['pitcher', 'pitch_type']), how='inner', lsuffix='_a', rsuffix='_b').reset_index()
NX = [('whiff_path_a', 'whiff%_b'), ('stuff_a', 'whiff%_b'), ('whiff%_a', 'whiff%_b'),
      ('contact_path_a', 'xc_b'), ('mu_a', 'xc_b'), ('stuff_a', 'xc_b'), ('xc_a', 'xc_b')]


def _nx(s):
    out = [rho(s[a], s[b]) for a, b in NX]
    out += [wrho(s, a, b) for a, b in NX]
    # 타구 경로는 음의 상관이 좋음 (높을수록 약한 타구) -> 부호를 뒤집어 |ρ| 끼리 비교
    out += [out[0] - out[2], -out[3] - out[6], out[7] - out[9], -out[10] - out[13]]
    return out


nx_pt = _nx(J)
nx_lo, nx_hi = pitcher_boot(J, _nx)
labels = [f'pooled {a}->{b}' for a, b in NX] + [f'within {a}->{b}' for a, b in NX] + \
         ['Δ pooled whiff_path−whiff%', 'Δ pooled (−contact_path)−xc', 'Δ within whiff_path−whiff%', 'Δ within (−contact_path)−xc']
NXT = pd.DataFrame({'stat': labels, 'value': nx_pt, 'ci_lo': nx_lo, 'ci_hi': nx_hi})
NXT['groups'] = len(J)
yoy = {f'r_{c}': float(np.corrcoef(J[f'{c}_a'], J[f'{c}_b'])[0, 1]) for c in ('whiff_path', 'contact_path', 'stuff', 'whiff%')}
ok_ = J['xc_a'].notna() & J['xc_b'].notna()
yoy['r_xc'] = float(np.corrcoef(J.loc[ok_, 'xc_a'], J.loc[ok_, 'xc_b'])[0, 1])
save(NXT, 'path_next_season_2025_2026.csv', index=False)
log(f'경로별 다음 시즌 예측 ({len(J)} 그룹)\n' + NXT.round(3).to_string() + '\n연도 간 r ' + str({k: round(v, 3) for k, v in yoy.items()}))

# 삼분위 (총점 보정) : 2026 안에서 y ~ 구종 + S + S² 의 잔차를, R 도 같은 식으로 잔차화한 뒤 구종 안 R 삼분위로 묶는다
T3 = M[M['pitch_type'].isin(TYPES)].reset_index(drop=True).copy()
X0 = design(T3, False)
for yv, wv in (('R', 'n'), ('whiff%', 'sw'), ('xc', 'nxc'), ('gb', 'nxc'), ('barrel', 'nxc'), ('stuff', 'n'),
               ('whiff_path', 'n'), ('contact_path', 'n'), ('csw', 'n'), ('rv', 'n'), ('ev', 'nxc')):
    y_ = T3[yv].to_numpy(float)
    if yv == 'stuff':
        T3['dev_stuff'] = y_ - T3.groupby('pitch_type')['stuff'].transform('mean')
        continue
    T3[f'dev_{yv}'] = y_ - X0 @ wls(X0, y_, T3[wv].to_numpy(float))
T3['ter'] = T3.groupby('pitch_type')['dev_R'].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False))
DEV = [('whiff%', 'sw'), ('xc', 'nxc'), ('gb', 'nxc'), ('barrel', 'nxc'), ('ev', 'nxc'), ('stuff', 'n'), ('R', 'n'),
       ('whiff_path', 'n'), ('contact_path', 'n'), ('csw', 'n'), ('rv', 'n')]


def _ter(s):
    return [wmean(s.loc[s['ter'] == k, f'dev_{yv}'], s.loc[s['ter'] == k, wv]) for k in (0, 1, 2) for yv, wv in DEV]


ter_pt = _ter(T3)
ter_lo, ter_hi = pitcher_boot(T3, _ter)
rows = []
for i, (k, (yv, wv)) in enumerate([(k, x) for k in (0, 1, 2) for x in DEV]):
    rows.append({'tercile': ['contact-leaning', 'middle', 'whiff-leaning'][k], 'metric': yv, 'dev': ter_pt[i], 'ci_lo': ter_lo[i], 'ci_hi': ter_hi[i],
                 'groups': int((T3['ter'] == k).sum())})
TER = pd.DataFrame(rows)
save(TER, 'same_grade_terciles_2026.csv', index=False)
log(f'B 삼분위 (2026 100+, {len(T3)} 그룹, 총점·구종 보정 잔차)\n' + TER.pivot_table(index='metric', columns='tercile', values='dev').round(4).to_string())

# 짝 비교 : 같은 구종, 총점 차 ≤ 1, R 차 ≥ 10 (300구+)


def _pairs(s, ds=1.0, dr=10.0):
    agree_w = agree_c = agree_g = tot = 0
    for _, t in s.groupby('pitch_type'):
        S_, R_ = t['stuff'].to_numpy(), t['R'].to_numpy()
        W_, X_, GB_ = t['whiff%'].to_numpy(), t['xc'].to_numpy(), t['gb'].to_numpy()
        i, j = np.triu_indices(len(t), 1)
        m_ = (np.abs(S_[i] - S_[j]) <= ds) & (np.abs(R_[i] - R_[j]) >= dr)
        i, j = i[m_], j[m_]
        wl = np.where(R_[i] > R_[j], i, j)   # 헛스윙 쪽
        cl = np.where(R_[i] > R_[j], j, i)   # 타구 쪽
        tot += len(i)
        agree_w += (W_[wl] > W_[cl]).sum()
        agree_c += (X_[cl] < X_[wl]).sum()
        agree_g += (GB_[cl] > GB_[wl]).sum()
    return [tot, agree_w / tot if tot else np.nan, agree_c / tot if tot else np.nan, agree_g / tot if tot else np.nan]


pp = _pairs(M)
plo, phi = pitcher_boot(M, _pairs, B=300)
PAIRS = pd.DataFrame([{'groups': '2026 100+', 'pairs': pp[0], 'whiff_leaning_higher_whiff%': pp[1], 'w_lo': plo[1], 'w_hi': phi[1],
                       'contact_leaning_lower_xwobacon': pp[2], 'c_lo': plo[2], 'c_hi': phi[2],
                       'contact_leaning_higher_gb%': pp[3], 'g_lo': plo[3], 'g_hi': phi[3]}])
save(PAIRS, 'same_grade_pairs_2026.csv', index=False)
log('B 짝 비교\n' + PAIRS.round(3).T.to_string())

# ---------------------------------------------------------------- C1 같은 점수, 다른 경로 사례 (5.1)
PROF = ['name', 'pitcher', 'pitch_type', 'n', 'stuff', 'whiff_path', 'contact_path', 'R', 'pi', 'mu', 'whiff%', 'w_wb', 'csw', 'foul_sw',
        'nxc', 'xc', 'barrel', 'gb', 'ev', 'la', 'rv', 'rv_sw', 'inzone', 'heart'] + [f'ph_{c}' for c in PHYS]


def profile(pid, ptp):
    r = GA[(GA['pitcher'] == pid) & (GA['pitch_type'] == ptp)]
    if r.empty:
        return None
    r = r.iloc[0]
    out = {c: r[c] for c in PROF}
    gi = r.name
    for j, nm in enumerate(GN):
        out[f'w_{j}'], out[f'c_{j}'] = r[f'w_{j}'], r[f'c_{j}']
    li = LIC[GA.index.get_loc(gi)]
    top = np.argsort(-np.abs(li))[:4]
    out['top_sets'] = json.dumps([{'groups': [int(x) for x in chin.inter_sets[t]], 'pts': round(float(li[t]), 3)} for t in top])
    return out


CASES = [(676974, 'ST'), (605135, 'CU')]
cand = []
for p_, t in L.groupby('pitch_type'):
    t = t.reset_index(drop=True)
    i, j = np.triu_indices(len(t), 1)
    dS, dR = np.abs(t['stuff'].to_numpy()[i] - t['stuff'].to_numpy()[j]), np.abs(t['R'].to_numpy()[i] - t['R'].to_numpy()[j])
    ok = dS <= 0.5
    for a, b, rr in zip(i[ok], j[ok], dR[ok]):
        cand.append((rr, p_, int(t.loc[a, 'pitcher']), int(t.loc[b, 'pitcher'])))
used = set()
pairs = []
for rr, p_, a, b in sorted(cand, reverse=True):
    if (a, p_) in used or (b, p_) in used:
        continue
    pairs.append((p_, a, b, rr)); used |= {(a, p_), (b, p_)}
    if len(pairs) == 4:
        break
prof = [dict(profile(*c), case='Meyer–Bassitt') for c in CASES]
for k, (p_, a, b, rr) in enumerate(pairs):
    prof += [dict(profile(a, p_), case=f'pair{k + 1}'), dict(profile(b, p_), case=f'pair{k + 1}')]
PROFILE = pd.DataFrame(prof)
save(PROFILE, 'case_pairs_2026.csv', index=False)
log('C1 사례\n' + PROFILE[['case', 'name', 'pitch_type', 'n', 'stuff', 'whiff_path', 'contact_path', 'pi', 'mu', 'whiff%', 'csw', 'xc',
                         'barrel', 'gb', 'ev', 'la', 'nxc']].round(3).to_string())

# ---------------------------------------------------------------- C2 싱커 (5.2)
BT = summarize(d.assign(_pt=d['pitch_type']), ['_pt'])
BT = BT[BT['n'] >= 5000].copy()
BT['bias_pred_minus_real'] = BT['pred_t'] - BT['y_real']     # 학습 타깃 단위 (+ = 모델이 실제보다 나쁘게 봄)
for c in ('stuff', 'whiff%', 'y_real', 'rv', 'rv_sw', 'rv_t', 'xc', 'gb'):
    asc = c in ('y_real', 'xc')
    BT[f'rank_{c}'] = BT[c].rank(ascending=asc) if c not in ('stuff', 'whiff%', 'rv', 'rv_sw', 'rv_t', 'gb') else BT[c].rank(ascending=False)
BT = BT.sort_values('stuff', ascending=False)
log('C2 구종별\n' + BT[['n', 'stuff', 'whiff_path', 'contact_path', 'whiff%', 'foul_sw', 'xc', 'gb', 'pred_t', 'y_real', 'bias_pred_minus_real',
                      'rv', 'rv_sw', 'rv_t']].round(4).to_string())
# 타깃 대비 편향을 점수로 환산 : 그 구종의 예측을 편향만큼 옮겼을 때 평균 점수 변화
gpts = {}
for p_ in BT.index:
    pr = d.loc[d['pitch_type'] == p_, 'pred'].to_numpy()
    gpts[p_] = float(np.mean(chin_sc.transform(pr - BT.loc[p_, 'bias_pred_minus_real'])) - np.mean(chin_sc.transform(pr)))
BT['bias_in_grade_pts'] = pd.Series(gpts)
# 스윙 결과별 run value 분해 (투수 관점, 100 스윙당) : 헛스윙 · 파울 · 인플레이
sw_ = d[d['swing']].copy()
sw_['cls'] = np.select([sw_['whiff'], sw_['foul'], sw_['bip']], ['whiff', 'foul', 'bip'], 'other')
dec_ = sw_.groupby(['pitch_type', 'cls'], observed=True).agg(n=('rv', 'size'), rv=('rv', 'mean')).reset_index()
dec_['share'] = dec_['n'] / dec_.groupby('pitch_type')['n'].transform('sum')
dec_['rv_per100sw'] = dec_['share'] * dec_['rv'] * 100
dec_ = dec_[dec_['pitch_type'].isin(BT.index)]
save(dec_, 'swing_rv_decomposition_2026.csv', index=False)
log('C2 점수 환산 편향 ' + str({k: round(v, 2) for k, v in gpts.items()}))
log('C2 스윙 RV 분해 (100 스윙당)\n' + dec_.pivot_table(index='pitch_type', columns='cls', values='rv_per100sw').round(3).to_string()
    + '\n' + dec_.pivot_table(index='pitch_type', columns='cls', values='share').round(3).to_string())
# 경로의 크기 : 투구 단위 · 그룹 단위 표준편차와 분산 몫
PV = {'pitch_sd_whiff_path': float(d['whiff_path'].std()), 'pitch_sd_contact_path': float(d['contact_path'].std()),
      'pitch_corr_paths': float(np.corrcoef(d['whiff_path'], d['contact_path'])[0, 1]),
      'group300_sd_whiff_path': float(L['whiff_path'].std()), 'group300_sd_contact_path': float(L['contact_path'].std()),
      'group300_corr_paths': float(np.corrcoef(L['whiff_path'], L['contact_path'])[0, 1]),
      'group300_sd_stuff': float(L['stuff'].std())}
log('경로 크기', {k: round(v, 3) for k, v in PV.items()})
save(BT[['n', 'stuff', 'lgbm', 'hof', 'whiff_path', 'contact_path', 'pi', 'mu', 'whiff%', 'w_wb', 'foul_sw', 'csw', 'xc', 'gb', 'barrel',
         'pred_t', 'y_real', 'bias_pred_minus_real', 'bias_in_grade_pts', 'rv', 'rv_sw', 'rv_t'] + [c for c in BT.columns if c.startswith('rank_')]],
     'by_pitch_type.csv', index_label='pitch_type')
SI = L[L['pitch_type'] == 'SI'].copy()
SIs = {'groups': len(SI), **{f'{x}~{y}': rho(SI[x], SI[y]) for x in ('contact_path', 'mu', 'whiff_path', 'stuff')
                             for y in ('xc', 'gb', 'rv', 'rv_sw')}}
SIs_lo, SIs_hi = pitcher_boot(SI, lambda s: [rho(s['contact_path'], s['xc']), rho(s['mu'], s['xc']), rho(s['contact_path'], s['gb'])])
SIs.update({'ci_contact_path~xc': [SIs_lo[0], SIs_hi[0]], 'ci_mu~xc': [SIs_lo[1], SIs_hi[1]], 'ci_contact_path~gb': [SIs_lo[2], SIs_hi[2]]})
log('C2 싱커 안 (300구+)', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in SIs.items()})
SI['mu_pct'] = SI['mu'].rank(pct=True, ascending=False)        # 높을수록 약한 타구 (μ̂ 낮음)
SI['stuff_pct'] = SI['stuff'].rank(pct=True)
best = SI[SI['nxc'] >= 100].nsmallest(10, 'xc')
save(best[['name', 'pitcher', 'n', 'stuff', 'stuff_pct', 'whiff_path', 'contact_path', 'mu', 'mu_pct', 'whiff%', 'nxc', 'xc', 'gb', 'barrel',
           'rv', 'rv_sw']], 'sinkers_best_contact_2026.csv', index=False)
log('C2 타구 억제가 좋은 싱커\n' + best[['name', 'n', 'stuff', 'stuff_pct', 'whiff_path', 'contact_path', 'mu_pct', 'whiff%', 'nxc', 'xc', 'gb',
                                   'rv']].round(3).to_string())

# ---------------------------------------------------------------- C3 반례 (5.3)
C3 = L[L['nxc'] >= 50].copy()
fit, BCOEF = [], {}
for p_, t in C3.groupby('pitch_type'):
    X_ = np.column_stack([np.ones(len(t)), t['mu_b']])
    b_ = wls(X_, t['xc'].to_numpy(float), t['nxc'].to_numpy(float))
    BCOEF[p_] = b_
    fit.append(pd.Series(X_ @ b_, index=t.index))
C3['xc_exp'] = pd.concat(fit)
C3['resid'] = C3['xc'] - C3['xc_exp']
C3['se'] = C3['xc_sd'] / np.sqrt(C3['nxc'])
C3['z'] = C3['resid'] / C3['se']
for c in ('heart', 'inzone', 'zn', 'absx', 'y_real', 'gb', 'ev', 'la'):
    C3[f'{c}_dev'] = C3[c] - C3.groupby('pitch_type')[c].transform(lambda s: s.mean())
noise_share = float((C3['se'] ** 2).mean() / C3['resid'].var())
Xl = np.column_stack([np.ones(len(C3)), C3['heart_dev'], C3['inzone_dev'], C3['zn_dev'], C3['absx_dev']])
bl = wls(Xl, C3['resid'].to_numpy(float), C3['nxc'].to_numpy(float))
loc_r2 = r2w(C3['resid'].to_numpy(float), Xl @ bl, C3['nxc'].to_numpy(float))
tgt_match = wrho(C3.assign(yb=C3['y_real']), 'mu_b', 'xc'), wrho(C3, 'contact_path', 'xc'), wrho(C3, 'mu_b', 'contact_path')
C3s = {'groups': len(C3), 'noise_share_of_resid_var': noise_share, 'location_R2_of_resid': loc_r2,
       'share_|z|>1.96': float((C3['z'].abs() > 1.96).mean()), 'within_rho_mu_b~xc': tgt_match[0],
       'within_rho_contact_path~xc': tgt_match[1], 'within_rho_mu_b~contact_path': tgt_match[2]}
# 학습 타깃(타구 가치) 실현값과 xwOBAcon 의 일치 : 인플레이 평균 타구 가치 vs xwOBAcon
C3['hs_bip'] = (C3['y_real'] * (C3['wh'] + C3['nb'])) / C3['nb']     # 인플레이 평균 타구 가치 (헛스윙 0 을 뺀 값)
C3s['within_rho_hit_value_bip~xc'] = wrho(C3, 'hs_bip', 'xc')
C3s['within_rho_mu_b~hit_value_bip'] = wrho(C3, 'mu_b', 'hs_bip')
log('C3 반례 전체', {k: round(v, 3) if isinstance(v, float) else v for k, v in C3s.items()})
CASE3 = [(669461, 'CU'), (676440, 'SI'), (669432, 'ST'), (605135, 'CU'), (608379, 'CH')]
top_c = C3.nlargest(30, 'contact_path')
worst = top_c.nlargest(3, 'z')
ids = CASE3 + [(int(r.pitcher), r.pitch_type) for r in worst.itertuples() if (int(r.pitcher), r.pitch_type) not in CASE3]
# 사례 표는 타구 50개 미만 (Liberatore 35개) 도 넣는다. 기대값은 같은 구종 회귀 계수, 편차는 300구+ 구종 평균 대비
LL = L.copy()
LL['hs_bip'] = (LL['y_real'] * (LL['wh'] + LL['nb'])) / LL['nb']
for c in ('heart', 'inzone', 'zn', 'absx', 'gb', 'ev', 'la', 'hs_bip'):
    LL[f'{c}_dev'] = LL[c] - LL.groupby('pitch_type')[c].transform('mean')
cc = LL.set_index(['pitcher', 'pitch_type']).loc[ids].reset_index()
cc['xc_exp'] = [BCOEF[r.pitch_type][0] + BCOEF[r.pitch_type][1] * r.mu_b for r in cc.itertuples()]
cc['se'] = cc['xc_sd'] / np.sqrt(cc['nxc'])
cc['z'] = (cc['xc'] - cc['xc_exp']) / cc['se']
cc['mu_b_pct_in_type'] = [float((LL.loc[LL['pitch_type'] == r.pitch_type, 'mu_b'] >= r.mu_b).mean()) for r in cc.itertuples()]
cc['xc_lo'], cc['xc_hi'] = cc['xc'] - 1.96 * cc['se'], cc['xc'] + 1.96 * cc['se']
prev = fr[2025][fr[2025]['elig']].groupby(['pitcher', 'pitch_type'], observed=True).agg(n_2025=('elig', 'size'), nxc_2025=('xc', 'count'),
                                                                                       xc_2025=('xc', 'mean'))
cc = cc.join(prev, on=['pitcher', 'pitch_type'])
save(cc[['name', 'pitcher', 'pitch_type', 'n', 'stuff', 'whiff_path', 'contact_path', 'mu_b', 'mu_b_pct_in_type', 'nxc', 'xc', 'xc_lo',
         'xc_hi', 'xc_exp', 'z', 'hs_bip', 'hs_bip_dev', 'gb', 'barrel', 'ev', 'la', 'heart', 'heart_dev', 'inzone_dev', 'zn_dev',
         'absx_dev', 'gb_dev', 'ev_dev', 'la_dev', 'n_2025', 'nxc_2025', 'xc_2025']], 'counterexamples_2026.csv', index=False)
log('C3 사례\n' + cc[['name', 'pitch_type', 'contact_path', 'mu_b_pct_in_type', 'nxc', 'xc', 'xc_lo', 'xc_hi', 'xc_exp', 'z', 'hs_bip_dev',
                    'heart_dev', 'zn_dev', 'gb', 'barrel', 'ev', 'nxc_2025', 'xc_2025']].round(3).to_string())

# ---------------------------------------------------------------- T 2026 좌표 민감도 (4.5)
d6 = fr[2026].copy()


def t_at(vy0, ay, yp):
    vy_f = -np.sqrt(vy0 ** 2 - 2 * ay * (50.0 - yp))
    return (vy_f - vy0) / ay


tf, tm = t_at(d6['vy0'], d6['ay'], 17 / 12), t_at(d6['vy0'], d6['ay'], 8.5 / 12)
dz = d6['vz0'] * (tf - tm) + 0.5 * d6['az'] * (tf ** 2 - tm ** 2)
dx = d6['vx0_raw'] * (tf - tm) + 0.5 * d6['ax_raw'] * (tf ** 2 - tm ** 2)
d6['plate_z'] = d6['plate_z'] + dz
d6['plate_x'] = d6['plate_x_raw'] + dx
log('T 환산량 (앞면 − 가운데) : Δz 평균 %.3f ft, Δx 평균 |%.3f| ft' % (dz.mean(), dx.abs().mean()))
waste2 = sp.is_unscored(d6.assign(sz_top=d6['sz_top'], sz_bot=d6['sz_bot']))
pred2 = chin.predict(d6[FEATS])
s2 = pd.Series(chin_sc.transform(pred2), index=d6.index).where(~waste2)
diff = (s2 - fr[2026][CH])
Tres = {'waste_changed': int((waste2 != ~fr[2026]['elig']).sum()), 'waste_orig': int((~fr[2026]['elig']).sum()), 'waste_conv': int(waste2.sum()),
        'mean_delta_grade': float(diff.mean()), 'sd_delta_grade': float(diff.std()), 'r_grade': float(np.corrcoef(*[x[diff.notna()] for x in (s2, fr[2026][CH])])[0, 1])}
d6[CH] = s2
d6['elig'] = ~waste2
g6 = groups(d6.assign(**{k: fr[2026][k] for k in ('LGBM v4', 'HOF-Net-R')}))
Tres.update({'groups': len(g6), 'rho_whiff_conv': rho(g6[CH], g6['whiff%']), 'rho_xwobacon_conv': rho(g6[CH], g6['xc']),
             'rho_whiff_orig': float(v1.query("sample == '2026 시즌 (표본 밖)' and model == @CH")['rho_whiff'].item()),
             'rho_xwobacon_orig': float(v1.query("sample == '2026 시즌 (표본 밖)' and model == @CH")['rho_xwobacon'].item())})
bypt = diff.groupby(fr[2026]['pitch_type']).agg(['mean', 'std', 'size'])
bypt = bypt[bypt['size'] >= 5000]
j6 = groups(fr[2026], LEAD_N)[[CH]].join(groups(d6.assign(**{k: fr[2026][k] for k in ('LGBM v4', 'HOF-Net-R')}), LEAD_N)[[CH]], rsuffix='_conv', how='inner')
Tres['rho_group_grade_orig_vs_conv_300'] = rho(j6[CH], j6[f'{CH}_conv'])
Tres['max_abs_group_delta_300'] = float((j6[f'{CH}_conv'] - j6[CH]).abs().max())
Tres['by_pitch_type_mean_delta'] = {k: round(float(v), 3) for k, v in bypt['mean'].items()}
save(pd.DataFrame([Tres]).drop(columns=['by_pitch_type_mean_delta']), 'sensitivity_2026_coords.csv', index=False)
save(bypt, 'sensitivity_2026_coords_by_type.csv')
log('T 민감도', Tres)

# ---------------------------------------------------------------- 요약
summary = {'S0': S0, 'valid_start': str(valid_start.date()),
           'n_pitches_eligible': {str(y): int(fr[y]['elig'].sum()) for y in fr},
           'groups_2026_100': len(M), 'groups_2026_300': len(L),
           'path_validity_pooled': {'rho(whiff_path, whiff%)': rho(L['whiff_path'], L['whiff%']), 'rho(contact_path, xwOBAcon)': rho(L['contact_path'], L['xc'])},
           'heads': H, 'sinker_within': SIs, 'counterexample_summary': C3s, 'sensitivity': Tres,
           'pairs': PAIRS.iloc[0].to_dict(), 'year_over_year_2025_2026': yoy, 'path_size': PV,
           'sinker_bias_grade_pts': gpts, 'chin_model': json.load(open(os.path.join('models', 'chin', 'features.json'), encoding='utf-8')).get('ckpt_sha16')}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
log('끝')
