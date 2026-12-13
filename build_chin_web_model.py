"""
CHIN v3.1-Lite E20-F (final 창 체크포인트) -> 웹 모델 (models/chin/)

실행 : python build_chin_web_model.py --exp-dir <experiments 코드 폴더> [--ckpt ...] [--n-refs 64]
  --exp-dir : feature/chin-v31 브랜치의 experiments/ (chin_spec_* · chin31_*). 학습 창 (final) 의 전처리 상수를 다시 만들고
              G0 (실험 코드 예측과 일치) 를 확인하는 데만 쓴다. 운영 코드는 chin_model.py 만 쓴다
입력 : outputs/chin_v31/legacy/ckpt/final/E20F_18ca7dd18a.pt (재학습 없음), models/v4 (범주 · 입력 열),
       outputs/vaa_exp/cache/frame_2025.parquet (운영 규칙 특성 : 시즌 전체 기준 직구)
출력 : models/chin/stage3_stuff_lgbm.joblib (chin_model.ChinStuffModel, 파일명은 stuff_model 인터페이스 약속),
       stage4_stuff_scaler.joblib (2025 학습기간 정규시즌 비-waste 예측으로 적합, HOF 와 같은 규칙), features.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

import chin_model as cm
import export_web_data as ew
import stuff_model as sm
import stuff_pipeline as sp

ap = argparse.ArgumentParser()
ap.add_argument('--exp-dir', required=True)
ap.add_argument('--ckpt', default=os.path.join('outputs', 'chin_v31', 'legacy', 'ckpt', 'final', 'E20F_18ca7dd18a.pt'))
ap.add_argument('--n-refs', type=int, default=64)
ap.add_argument('--device', default='auto')
ARGS = ap.parse_args()
OUT = os.path.join('models', 'chin')
CACHE = os.path.join('outputs', 'vaa_exp', 'cache')
SEED = 42
t0 = time.time()

sys.path.insert(0, os.path.abspath(ARGS.exp_dir))
import chin31_legacy as LG  # noqa: E402

X = LG.load(ARGS.device, False, 8)
D, cs = X.D, X.cs
fw = X.W('final')
ck = torch.load(ARGS.ckpt, map_location='cpu', weights_only=False)
cfg = ck['cfg']
sha = hashlib.sha256(open(ARGS.ckpt, 'rb').read()).hexdigest()
print('체크포인트', ARGS.ckpt, 'sha16', sha[:16], 'head', cfg['head'], 'members', cfg['members'], 'rank', cfg['rank'])

# --- 웹 모델 구성 (학습 창 전처리 : Prep 표준화 상수 · HAVAA 계수)
v4 = sm.load_model(os.path.join('models', 'v4'))
assert D.NUM + D.CAT == fw.prep.num_cols + fw.prep.cat_cols and set(D.FEATS) == set(v4.features), '입력 정의 불일치'
angle = sm.AngleAdjustedStuffModel(None, v4.features, fw.ff.coef, vaa_default=fw.ff.default, category_list=[list(c) for c in v4.categories])
w = {k: v.detach().cpu().numpy() for k, v in ck['state'].items()}
model = cm.ChinStuffModel(w, D.KINDS, fw.prep, angle, ew.EXPLAIN_GROUPS, fw.fit.iloc[:1].pipe(fw.features),
                          n_spline=cfg['n_spline'], fourier_k=cfg['fourier_k'])

# --- G0 : 실험 코드 (장치 X.DEV) 와 운영 모듈 (CPU) 의 예측 일치, final 평가 행 (창 규칙 특성)
m_exp = X.build('final', cfg)
m_exp.load_state_dict({k: v.to(X.DEV) for k, v in ck['state'].items()})
ev = fw.all_eval
Xe, Me = fw.xm(ev)
p_exp = cs.predict(m_exp, Xe, Me, X.KIND(cfg), fw.y_mean, fw.y_std)['mean']
t1 = time.time()
p_ops = model.predict_frame(fw.features(ev))
g0 = float(np.abs(p_exp - p_ops).max())
print(f'G0 예측 일치 : 평가 {len(ev):,}구 최대 |Δ| = {g0:.2e} (실험 {X.DEV} vs 운영 CPU, 운영 {time.time() - t1:.1f}s)')
assert g0 < 1e-5, 'G0 실패'

# --- 운영 규칙 특성 (시즌 전체 기준 직구) 으로 학습기간 예측 -> 스케일러 · 배경 기준 투구
d = pd.read_parquet(os.path.join(CACHE, 'frame_2025.parquet'), columns=sorted(set(v4.input_features) | {'game_date', 'waste'}))
valid_start = pd.Timestamp(pd.read_json(os.path.join(CACHE, 'meta.json'), typ='series')['valid_start'])
fit_rows = d[(d['game_date'] < valid_start) & ~d['waste']]
Xin = fit_rows[v4.input_features]
Fm = angle.model_frame(Xin)
chk = fw.ff.transform(fit_rows.iloc[:5000].assign(year=2025, pitcher=0, pt='FF'))['vaa_aa'].to_numpy()
assert np.allclose(Fm.iloc[:5000]['vaa_aa'].to_numpy(), chk, equal_nan=True), 'HAVAA 계산 불일치'
t1 = time.time()
pred = model.predict_frame(Fm)
print(f'학습기간 예측 {len(pred):,}구 {time.time() - t1:.1f}s')
scaler = sp.StuffScaler().fit(pred)
# 배경 기준 R 개 : 예측 분포를 R 등분한 층마다 1구 (결측 없는 투구) -> base 가 학습기간 평균 예측 근처
complete = Fm[model.features].notna().all(axis=1).to_numpy()
rng = np.random.default_rng(SEED)
order = np.argsort(pred)
order = order[complete[order]]
pick = [int(rng.choice(st)) for st in np.array_split(order, ARGS.n_refs)]
model.set_refs(Fm.iloc[pick])
print('배경 기준값', model.base, '-> 점수', float(scaler.transform([model.base])[0]),
      '/ 학습기간 평균 예측', float(pred.mean()), '-> 점수', float(scaler.transform([pred.mean()])[0]))
s = scaler.transform(pred)
print(f'G3 점수 분포 (학습기간) 평균 {s.mean():.2f} 표준편차 {s.std():.2f}')

# --- 분해 자가 점검 (G2 일부) : 5천 구
e = model.explain_native(Xin.iloc[:5000])
p5 = pred[:5000]
print('완전성 |base+ΣLFC−pred| 최대', float(np.abs(e['base'] + e['lfc'].sum(1) - p5).max()),
      '| 주효과+LIC−LFC 최대', float(np.abs(e['main_g'].sum(1) + e['lic'].sum(1) - e['lfc'].sum(1)).max()))

model.info = {'ckpt': os.path.relpath(ARGS.ckpt).replace('\\', '/'), 'ckpt_sha16': sha[:16], 'cfg_sha10': hashlib.sha1(
    json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10], 'seed': SEED, 'window': 'final (2025 학습 구간)',
    'n_refs': ARGS.n_refs, 'g0_max_abs': g0}
os.makedirs(OUT, exist_ok=True)
joblib.dump(model, os.path.join(OUT, sm.MODEL_FILE))
joblib.dump(scaler, os.path.join(OUT, 'stage4_stuff_scaler.joblib'))
json.dump({'model': 'CHIN v3.1-Lite E20-F', **model.info, 'features': model.features, 'input_features': model.input_features,
           'groups': [[g, fs] for g, fs in model.groups], 'interaction_sets': model.inter_names, 'base': model.base,
           'scaler_fit_n': int(len(pred)), 'explain': 'lfc (CHIN-XAI two-part secant, train_background_v1)'},
          open(os.path.join(OUT, 'features.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('저장', OUT, f'({time.time() - t0:.0f}s)')
