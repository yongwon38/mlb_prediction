"""
CHIN v2 학습 표본 확대 실험 — 2024 시즌을 학습에 추가하면 CHIN E02 · LGBM · HOF-Net-R P4 가 나아지는가

실행 : python experiments/chin_v2_more_data.py [--smoke] [--device auto|cpu|cuda|mps] [--threads 8]
출력 : outputs/chin_v2/more_data/ (smoke : outputs/chin_v2/more_data/smoke/)
데이터
  D25    : 지금과 같은 2025 학습 (CHIN · HOF-Net-R = tr 학습 · es 조기 종료, LGBM = tr+es)
  D24+25 : 위 + 2024 시즌 y3 표본 전체 (es · 검증 va 는 그대로 2025)
  2024 y3 : 운영 1단계 RF (models/stage1_hit_rf.joblib) · 2단계 Gamma/Beta (models/stage2_gamma_beta.joblib) 를 2024 원본에 적용,
            3단계 표본 규칙은 v4 와 같음 (인플레이 = 타구질 점수, 헛스윙 = 0, 루킹 삼진 제외). 2025 검증 구간 재현으로 코드 검증
비교 : LGBM = v4 하이퍼파라미터 (D25 = models/v4 그대로), HOF-Net-R P4 = 웹 운영 모델과 같은 학습 절차 (fit_mean → ZIB 헤드),
       CHIN = E02 (v1.1, λ 0.1 고정 — 12/10 실험 선택값. D24+25 에서 λ 0.3 holdout MSE 는 기록만)
평가 : 2025 검증 투수×구종 ρ(구위, whiff%), 검증 RMSE, 안정성 r(2025, 2026), 예측력 ρ(구위 2025, whiff% 2026),
       투수 군집 bootstrap. 2024 가 학습에 들어가므로 2024 기반 지표는 쓰지 않는다
규칙 : seed 42 단일. 2026 은 평가에만 쓴다. 운영 파일(models/, web/) 은 읽기만 한다
"""
import _root  # noqa: F401  프로젝트 루트 기준으로 실행 (experiments/_root.py)
import argparse, json, os, sys, time, warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count()))
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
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
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
ARGS = ap.parse_args()
SMOKE = ARGS.smoke
SEED = 42
EPOCHS = 2 if SMOKE else 30
B = 200 if SMOKE else 1000
OUT = os.path.join('outputs', 'chin_v2', 'more_data', *(['smoke'] if SMOKE else []))
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, 'log.txt'), 'a', encoding='utf-8')


def log(*a):
    s = f'[{time.time() - T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


log('시작', vars(ARGS))
DEV, DEV_INFO = cv.pick_device(ARGS.device, ARGS.threads, log=log)
CACHE = os.path.join('outputs', 'vaa_exp', 'cache')
v4 = sm.load_model(os.path.join('models', 'v4'))
v4_scaler = joblib.load(os.path.join('models', 'v4', 'stage4_stuff_scaler.joblib'))
FEATS = list(v4.features)
NUM = [f for f in FEATS if f not in sp.STUFF_CAT_FEATURES]
CAT = [c for c in sp.STUFF_CAT_FEATURES if c in FEATS]
valid_start = pd.Timestamp(pd.read_json(os.path.join(CACHE, 'meta.json'), typ='series')['valid_start'])

# ===========================================================================
# 1. 2024 y3 생성 (운영 1·2단계 모델 적용) + 2025 재현 검증
# ===========================================================================
RF = joblib.load(os.path.join('models', 'stage1_hit_rf.joblib'))
CAL = joblib.load(os.path.join('models', 'stage2_gamma_beta.joblib'))


def make_y3(raw):
    """v4 3단계 표본 규칙 (include_looking_k=False) 의 y3. index = raw index, 표본 밖은 NaN"""
    X1, _ = sp.build_hit_dataset(raw)
    hs = pd.Series(CAL.transform(sp.expected_value(RF.predict_proba(X1))), index=X1.index)
    m = sp.stuff_sample_mask(raw, include_looking_k=False)
    y = pd.Series(np.nan, index=raw.index)
    y[m] = 0.0
    ip = m & sp.inplay_mask(raw)
    y[ip] = hs.reindex(raw.index[ip]).to_numpy()
    return y


Y3_PATH = os.path.join(OUT, 'y3_2024.parquet')
c25 = pd.read_parquet(os.path.join(CACHE, 'frame_2025.parquet'), columns=['y3', 'split'])
y3_check = {}
if os.path.exists(Y3_PATH):
    y3_24 = pd.read_parquet(Y3_PATH)['y3']
    y3_check = json.load(open(os.path.join(OUT, 'y3_check.json'), encoding='utf-8'))
    log('2024 y3 캐시 사용', Y3_PATH)
else:
    r25 = sp.load_regular_season('games_25_final.pkl', year=2025)
    y25 = make_y3(r25).reindex(c25.index)
    del r25
    both = y25.notna() & c25['y3'].notna()
    va = both & (c25['split'] == 'va')
    y3_check = {'2025 표본 일치율 (캐시 행 기준)': float((y25.notna() == c25['y3'].notna()).mean()),
                '2025 검증 구간 상관 (재현)': float(np.corrcoef(y25[va], c25.loc[va, 'y3'])[0, 1]),
                '2025 검증 구간 최대 |차이|': float((y25[va] - c25.loc[va, 'y3']).abs().max()),
                '2025 학습 구간 상관 (캐시는 OOF)': float(np.corrcoef(y25[both & (c25['split'] == 'tr')], c25.loc[both & (c25['split'] == 'tr'), 'y3'])[0, 1])}
    log('2025 y3 재현 점검', y3_check)
    assert y3_check['2025 검증 구간 상관 (재현)'] > 0.999 and y3_check['2025 표본 일치율 (캐시 행 기준)'] > 0.999, 'y3 재현 실패'
    r24 = sp.load_regular_season('games_24.pkl', year=2024)
    y3_24 = make_y3(r24)
    del r24
    y3_24.to_frame('y3').to_parquet(Y3_PATH)
    json.dump(y3_check, open(os.path.join(OUT, 'y3_check.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

# ===========================================================================
# 2. 데이터 (chin_v2_experiment.py 와 같은 캐시 · split · 변수)
# ===========================================================================
WEB = ['pa_event', 'is_swing', 'is_whiff', 'result', 'xwoba', 'plate_z_norm']
cols = sorted(set(v4.input_features) | {'pitcher', 'game_date', 'description', 'type', 'events', 'estimated_woba_using_speedangle',
                                        'zone', 'plate_x', 'waste'} | set(WEB))
fr = {}
for y in (2024, 2025, 2026):
    fr[y] = pd.read_parquet(os.path.join(CACHE, f'frame_{y}.parquet'), columns=cols + (['y3', 'split'] if y == 2025 else []))
    fr[y]['vaa_aa'] = v4.model_frame(fr[y][v4.input_features])['vaa_aa'].to_numpy()
assert fr[2024].index.isin(y3_24.index).all(), '2024 캐시 행이 원본에 없음'
fr[2024]['y3'] = y3_24.reindex(fr[2024].index).to_numpy()
assert (fr[2024]['game_date'] < valid_start).all()
d25 = fr[2025]
samp = d25[d25['y3'].notna()]
tr_rows, es_rows, va_rows = samp[samp['split'] == 'tr'], samp[samp['split'] == 'es'], samp[samp['split'] == 'va']
rows24 = fr[2024][fr[2024]['y3'].notna()]
if SMOKE:
    tr_rows, es_rows, va_rows = tr_rows.sample(20000, random_state=SEED), es_rows.sample(4000, random_state=SEED), va_rows.sample(6000, random_state=SEED)
    rows24 = rows24.sample(20000, random_state=SEED)
    fr = {y: d.sample(60000, random_state=SEED) for y, d in fr.items()}
    d25 = fr[2025]
is_tr = (d25['game_date'] < valid_start).to_numpy()

# y3 분포 점검 (2024 vs 2025 학습)
ip24, ip25 = sp.inplay_mask(rows24), sp.inplay_mask(tr_rows)
dist = pd.DataFrame({'2024 (전체)': {'표본': len(rows24), '헛스윙(0점) 비율': float((~ip24).mean()), '인플레이 타구질 평균': float(rows24.loc[ip24, 'y3'].mean()),
                                    'y3 평균': float(rows24['y3'].mean()), 'y3 sd': float(rows24['y3'].std())},
                     '2025 tr': {'표본': len(tr_rows), '헛스윙(0점) 비율': float((~ip25).mean()), '인플레이 타구질 평균': float(tr_rows.loc[ip25, 'y3'].mean()),
                                 'y3 평균': float(tr_rows['y3'].mean()), 'y3 sd': float(tr_rows['y3'].std())}})
save(dist, 'y3_distribution.csv')
log('표본 2024', len(rows24), '2025 tr', len(tr_rows), 'es', len(es_rows), 'va', len(va_rows), '\n' + dist.round(4).to_string())

rng_frac = np.random.default_rng(SEED)
perm24 = rng_frac.permutation(len(rows24))
TRAIN = {'D25': tr_rows,
         'D24+25': pd.concat([rows24, tr_rows])}
CURVE = {'2024 50% + 2025': pd.concat([rows24.iloc[np.sort(perm24[:len(rows24) // 2])], tr_rows])}
y_va = va_rows['y3'].to_numpy()

# ===========================================================================
# 3. 모델 학습
# ===========================================================================
LAM = {'s': 1e-3, 'o2': 0.1, 'o3': 0.3}
CHIN_CFG = dict(use_pair=True, use_triple=True, use_gate=False)


def train_chin(train, tag, lam=LAM):
    prep = hn.Prep(train, NUM, CAT)
    XM = lambda df: cv.to_xm(*prep(df[FEATS]))
    ym, ysd = float(train['y3'].mean()), float(train['y3'].std())
    ystd = lambda df: torch.tensor((df['y3'].to_numpy() - ym) / ysd, dtype=torch.float32)
    (Xtr, Mtr), (Xes, Mes) = XM(train), XM(es_rows)
    kinds = [cv.CIRC if f == 'spin_axis' else cv.SPLINE for f in NUM] + [cv.CAT] * len(CAT)
    ia = NUM.index('spin_axis')
    basis = cv.BasisBank(Xtr, Mtr, kinds, circ_ms={ia: (float(prep.mean['spin_axis']), float(prep.std['spin_axis']))})
    m = cv.CHIN(basis, **CHIN_CFG, seed=SEED)
    t = time.time()
    es_mse, h = cv.fit(m, (Xtr.to(DEV), Mtr.to(DEV), ystd(train).to(DEV)), (Xes.to(DEV), Mes.to(DEV), ystd(es_rows).to(DEV)), lam, DEV,
                       epochs=EPOCHS, seed=SEED, log=log, tag=f'CHIN {tag} ')
    info = {'holdout_mse_std': es_mse, 'train_sec': time.time() - t, 'n_train': len(train), 'epochs': len(h)}
    log(f'CHIN {tag}', info)
    pred = lambda df: cv.predict(m, *XM(df)) * ysd + ym
    return pred, info


def train_hof(train, tag):
    prep = hn.Prep(train, NUM, CAT)
    T = lambda df: prep(df[FEATS])
    Y = lambda df: torch.tensor(df['y3'].to_numpy(np.float32))
    tr_t, es_t = (*T(train), Y(train)), (*T(es_rows), Y(es_rows))
    ym, ysd = float(tr_t[3].mean()), float(tr_t[3].std())
    t = time.time()
    torch.manual_seed(SEED)
    net = hr.HOFNetR(len(NUM), prep.cat_cards).to(DEV)
    hist = hr.fit_mean(net, tr_t, es_t, ym, ysd, epochs=EPOCHS, seed=SEED, log=lambda s: log(f'  HOF {tag}', s))
    _, z_tr, h_tr = hr.encode_all(net, tr_t, ym, ysd, flat=True)
    _, z_es, h_es = hr.encode_all(net, es_t, ym, ysd, flat=True)
    zh, _ = hr.fit_zib_head(h_tr, torch.from_numpy(z_tr), tr_t[3], h_es, torch.from_numpy(z_es), es_t[3],
                            epochs=EPOCHS, seed=SEED, log=lambda s: log(f'  HOF {tag} ZIB', s), device=DEV)
    zh.to(DEV).eval()
    del h_tr, h_es
    info = {'train_sec': time.time() - t, 'n_train': len(train), 'epochs_stage1': len(hist)}
    log(f'HOF-Net-R {tag}', info)
    torch.save({'net': net.state_dict(), 'zib': zh.state_dict(), 'y_mean': ym, 'y_std': ysd, 'num': NUM, 'cat': CAT,
                'mean': prep.mean.to_dict(), 'std': prep.std.to_dict(), 'cats': prep.cats, 'device': DEV_INFO},
               os.path.join(OUT, f'hofnet_r_{tag}_seed42.pt'))
    pred = lambda df, M=16: hr.zib_predict_net(net, zh, T(df), M=M, seed=SEED)['mean']
    return pred, info


def train_lgbm(train, tag):
    t = time.time()
    fit = pd.concat([train, es_rows])          # v4 와 같은 관례 : 학습 + holdout
    X = v4.model_frame(fit[v4.input_features])[FEATS]
    mdl = sm.AngleAdjustedStuffModel(lgb.LGBMRegressor(**v4.lgbm.get_params()).fit(X, fit['y3']), FEATS, v4.vaa_coef,
                                     vaa_default=getattr(v4, 'vaa_default', None))
    info = {'train_sec': time.time() - t, 'n_train': len(fit)}
    log(f'LGBM {tag}', info)
    return (lambda df: mdl.predict(df[v4.input_features])), info


PRED, INFO = {}, {}
PRED['LGBM D25'], INFO['LGBM D25'] = (lambda df: v4.predict(df[v4.input_features])), {'n_train': len(tr_rows) + len(es_rows), '비고': 'models/v4 그대로'}
PRED['LGBM D24+25'], INFO['LGBM D24+25'] = train_lgbm(TRAIN['D24+25'], 'D24+25')
for tag, train in TRAIN.items():
    PRED[f'CHIN E02 {tag}'], INFO[f'CHIN E02 {tag}'] = train_chin(train, tag)
PRED['CHIN E02 2024 50% + 2025'], INFO['CHIN E02 2024 50% + 2025'] = train_chin(CURVE['2024 50% + 2025'], '2024 50%')
_, INFO['CHIN E02 D24+25 λ0.3 (기록만)'] = train_chin(TRAIN['D24+25'], 'D24+25 λ0.3', lam={'s': 1e-3, 'o2': 0.3, 'o3': 0.9})
for tag, train in TRAIN.items():
    PRED[f'HOF-Net-R P4 {tag}'], INFO[f'HOF-Net-R P4 {tag}'] = train_hof(train, tag)
json.dump(INFO, open(os.path.join(OUT, 'train_info.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)

# 웹 운영 HOF-Net-R 체크포인트 (참고 : D25 재학습과의 차이 = 장치 · 수치 재현성)
ck = torch.load(os.path.join('outputs', 'hofnet_r', 'hofnet_r_seed42.pt'), map_location='cpu', weights_only=False)
prep_h = hn.Prep.from_state(NUM, CAT, ck['mean'], ck['std'], ck['cats'])
hnet = hr.HOFNetR(len(NUM), [len(c) for c in ck['cats']]); hnet.load_state_dict(ck['net']); hnet.to(DEV).eval()
zh0 = hr.ZIBHead(hnet.K * hnet.w.shape[1], hnet.d_r); zh0.load_state_dict(ck['zib']); zh0.to(DEV).eval()
PRED['HOF-Net-R P4 웹 운영 (참고)'] = lambda df, M=16: hr.zib_predict_net(hnet, zh0, prep_h(df[FEATS]), M=M, seed=SEED)['mean']

# ===========================================================================
# 4. 평가
# ===========================================================================
_src = open('experiments/hofnet_experiment.py', encoding='utf-8').read()
exec(_src[_src.index('def within_corr'):_src.index('scalers, stuff_cols, rows = {}, {}, {}')])

point, rows, cand = {}, [], {}
for k, f in PRED.items():
    pv = f(va_rows)
    point[k] = float(np.sqrt(np.mean((y_va - pv) ** 2)))
    pred = {y: (f(fr[y], M=4) if k.startswith('HOF') else f(fr[y])) for y in (2025, 2026)}
    cand[k] = pred[2025]
    sc = v4_scaler if k == 'LGBM D25' else sp.StuffScaler().fit(pred[2025][is_tr & ~d25['waste'].to_numpy()])
    for y in (2025, 2026):
        fr[y]['s_cur'] = pd.Series(sc.transform(pred[y]).astype('float32'), index=fr[y].index).where(~fr[y]['waste'])
    r = {'model': k, '검증 RMSE': point[k]}
    r.update({f'검증 {a}': v for a, v in validity(fr[2025][~is_tr], 's_cur').items()})
    mm = pd.concat([pt_means(fr[2025], 's_cur'), pt_means(fr[2026], 's_cur')], axis=1, join='inner')
    r['안정성 r(구위 2025, 구위 2026)'] = mm.corr().iloc[0, 1]
    ww = pd.concat([pt_means(fr[2025], 's_cur'), pt_whiff(fr[2026])], axis=1, join='inner')
    r['예측력 ρ(구위 2025, whiff% 2026)'] = stats.spearmanr(ww.iloc[:, 0], ww.iloc[:, 1]).statistic
    r['학습 표본'] = INFO.get(k, {}).get('n_train', np.nan)
    rows.append(r)
    log('평가', k, round(r['검증 투수×구종 ρ(구위, whiff%)'], 4), 'RMSE', round(point[k], 5))
stuff = pd.DataFrame(rows).set_index('model')
save(stuff, 'stuff_metrics.csv')
log('지표\n' + stuff.T.round(4).to_string())

# 학습 곡선 (CHIN E02 : 2025 tr 50/75/100% 는 12/10 진단값, 여기서는 2024 0/50/100% 추가)
curve = pd.DataFrame([{'학습 데이터': k, '학습 표본': INFO[k]['n_train'], 'ρ whiff': stuff.loc[k, '검증 투수×구종 ρ(구위, whiff%)'],
                       '검증 RMSE': stuff.loc[k, '검증 RMSE']} for k in ['CHIN E02 D25', 'CHIN E02 2024 50% + 2025', 'CHIN E02 D24+25']])
save(curve, 'learning_curve.csv', index=False)
log('학습 곡선\n' + curve.round(4).to_string(index=False))

# 투수 군집 bootstrap (검증 ρ whiff 차이)
dv = fr[2025][~is_tr].copy()
dv['swing'], dv['whiff'] = dv['description'].isin(ew.SWING_DESC), dv['description'].isin(sp.WHIFF_DESC)
for k, v in cand.items():
    dv[k] = pd.Series(-v[~is_tr], index=dv.index).where(~dv['waste'])
pp = dv.groupby(['pitcher', 'pitch_type'], observed=True).agg(n=('swing', 'size'), sw=('swing', 'sum'), wh=('whiff', 'sum'),
                                                               **{k: (k, 'mean') for k in cand}).query('n >= 100').reset_index()
pp['wr'] = pp['wh'] / pp['sw']
PAIRS = [('LGBM D24+25', 'LGBM D25'), ('CHIN E02 D24+25', 'CHIN E02 D25'), ('HOF-Net-R P4 D24+25', 'HOF-Net-R P4 D25'),
         ('CHIN E02 D24+25', 'LGBM D24+25'), ('CHIN E02 D24+25', 'HOF-Net-R P4 D24+25'), ('HOF-Net-R P4 D24+25', 'LGBM D24+25'),
         ('CHIN E02 D24+25', 'LGBM D25'), ('HOF-Net-R P4 D25', 'HOF-Net-R P4 웹 운영 (참고)')]
rng = np.random.default_rng(SEED)
pits = pp['pitcher'].unique()
grp = {p_: np.where(pp['pitcher'].to_numpy() == p_)[0] for p_ in pits}
rho = lambda s, k: stats.spearmanr(s[k], s['wr']).statistic
rb = {pc: [] for pc in PAIRS}
for _ in range(B if len(pits) >= 10 else 0):
    s = pp.iloc[np.concatenate([grp[p_] for p_ in rng.choice(pits, len(pits))])]
    base = {k: rho(s, k) for k in cand}
    for a, b in PAIRS:
        rb[(a, b)].append(base[a] - base[b])
rho_boot = pd.DataFrame({f'{a} − {b}': {'ρ 차이': rho(pp, a) - rho(pp, b),
                                        '95% CI 하한': float(np.quantile(v, 0.025)) if v else np.nan,
                                        '95% CI 상한': float(np.quantile(v, 0.975)) if v else np.nan} for (a, b), v in rb.items()}).T
save(rho_boot, 'bootstrap_rho_whiff.csv')
log(f'ρ whiff bootstrap (투수×구종 {len(pp)}개)\n' + rho_boot.round(4).to_string())

# 판정 (사전 등록)
g = lambda a, b: rho_boot.loc[f'{a} − {b}']
verdict = {'표본 확대 효과 (CHIN : 차이 ≥ 0.016 또는 CI 하한 > 0)': bool(g('CHIN E02 D24+25', 'CHIN E02 D25')['ρ 차이'] >= 0.016
                                                                    or g('CHIN E02 D24+25', 'CHIN E02 D25')['95% CI 하한'] > 0),
           'CHIN 따라잡음 (vs LGBM D24+25 CI 하한 > −0.02, vs HOF D24+25 차이 ≥ 0)': bool(g('CHIN E02 D24+25', 'LGBM D24+25')['95% CI 하한'] > -0.02
                                                                                       and g('CHIN E02 D24+25', 'HOF-Net-R P4 D24+25')['ρ 차이'] >= 0),
           '학습 곡선 상승 지속 (50% → 100% 상승)': bool(curve['ρ whiff'].iloc[2] > curve['ρ whiff'].iloc[1])}
summary = {'device': DEV_INFO, 'y3_check': y3_check, 'n': {'2024': len(rows24), 'tr': len(tr_rows), 'es': len(es_rows), 'va': len(va_rows),
                                                          'pp_groups': int(len(pp))},
           'train_info': INFO, 'verdict': verdict, 'smoke': SMOKE, 'total_sec': time.time() - T0}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
log('판정', json.dumps(verdict, ensure_ascii=False, indent=1))
log('끝')
