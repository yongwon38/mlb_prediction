"""
PLL v4 Track A — P0 감사 (GA0) : 키 · 순서 · 라벨 트리 · 결측 · 누수 테스트

실행 : python experiments/pitch_v4_p0_audit.py [--smoke]
산출 : outputs/pitch_v4/p0/{log.txt, audit_years.csv, leaf_dist.csv, missing.csv, checks.csv}
하나라도 실패하면 GA0 미통과 -> P1 학습 금지 (종료 코드 1)
"""
import _root  # noqa: F401
import argparse
import os
import sys
import numpy as np
import pandas as pd

import stuff_pipeline as sp
import pitch_v4_common as C

ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
OUT = os.path.join(C.ROOT_OUT, 'p0' + ('/smoke' if args.smoke else ''))
os.makedirs(OUT, exist_ok=True)
log = C.Log(os.path.join(OUT, 'log.txt'))
checks = []


def check(name, ok, detail=''):
    checks.append({'check': name, 'pass': bool(ok), 'detail': detail})
    log(f'  [{"통과" if ok else "실패"}] {name} {detail}')


log('시작', 'smoke' if args.smoke else 'full')

# 1. 연도별 키 · 순서 · 라벨 ------------------------------------------------------
rows, dist = [], []
for y in C.YEARS:
    d = C.load_frame(y)
    dup = d.duplicated(['game_pk', 'at_bat_number', 'pitch_number']).sum()
    step = d.groupby('pa')['pitch_number'].diff().dropna()
    first = d.groupby('pa')['pitch_number'].first()
    unl = (d['leaf'] < 0).sum()
    wh_desc = d['description'].isin(sp.WHIFF_DESC).mean()
    wh_leaf = (d['leaf'] == 3).mean()
    rows.append({'year': y, 'pitches': len(d), 'games': d['game_pk'].nunique(), 'pa': d['pa'].nunique(),
                 'dup_key': int(dup), 'step_not1': float((step != 1).mean()), 'first_not1': float((first != 1).mean()),
                 'unlabeled': int(unl), 'whiff_desc': wh_desc, 'whiff_leaf': wh_leaf})
    log(f'{y}: 투구 {len(d):,} 경기 {d["game_pk"].nunique():,} 타석 {d["pa"].nunique():,} | 키 중복 {dup} | '
        f'투구번호 간격≠1 {(step != 1).mean():.4%} | 첫 투구≠1 {(first != 1).mean():.4%} | 미분류 {unl}')
    check(f'{y} 키 유일', dup == 0)
    check(f'{y} 미분류 leaf 0', unl == 0)
    check(f'{y} 헛스윙 = WHIFF_DESC', abs(wh_desc - wh_leaf) < 1e-12, f'{wh_leaf:.4%}')
    vc = d['leaf'].value_counts(normalize=True).sort_index()
    dist.append({'year': y, **{C.LEAVES[k]: vc.get(k, 0.0) for k in range(C.N_LEAF)}})
    log('  leaf : ' + ' · '.join(f'{C.LEAVES[k]} {vc.get(k, 0):.2%}' for k in range(C.N_LEAF)))
    exc = d.loc[d['leaf'] == 0, 'description'].fillna('(없음)').value_counts()
    bunt_play = ((d['leaf'] == 0) & (d['description'] == 'hit_into_play')).sum()
    log('  예외 구성 : ' + ', '.join(f'{k} {v:,}' for k, v in exc.items()) + f' (번트 인플레이 {bunt_play:,})')
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'audit_years.csv'), index=False)
pd.DataFrame(dist).to_csv(os.path.join(OUT, 'leaf_dist.csv'), index=False)

# 2. 결측률 -------------------------------------------------------------------
df = C.build_dataset(smoke=args.smoke)
miss = df.groupby('year')[sorted(set(sum(C.FEATURES.values(), [])))].apply(lambda g: g.isna().mean()).T
miss.to_csv(os.path.join(OUT, 'missing.csv'))
hi = miss[(miss > 0.02).any(axis=1)]
log('결측 2% 넘는 열 (연도별) :\n' + (hi.round(4).to_string() if len(hi) else '  없음'))
tr, tu, te = C.split_masks(df)
log(f'분할 : 학습 {tr.sum():,} (2024~25, 2025 마지막 {C.HOLDOUT_DAYS}일 제외) | 튜닝 {tu.sum():,} | 평가 2026 {te.sum():,}')
check('분할 겹침 없음', not (tr & tu).any() and not (tr & te).any() and not (tu & te).any())

# 3. leaf 확률 합 ------------------------------------------------------------
rng = np.random.default_rng(C.SEED)
P = C.leaf_probs({h: rng.uniform(0, 1, 10000) for h in C.HEADS})
check('leaf 확률 합 1', np.abs(P.sum(1) - 1).max() < 1e-12 and (P >= 0).all())
ht = C.head_targets(df['leaf'].to_numpy())
N, S, T, Cc, F = (ht[h][1] for h in C.HEADS)
recon = np.where(~N, 0, np.where(~S, np.where(T, 2, 1), np.where(~Cc, 3, np.where(F, 5, 4))))
check('head 목표 -> leaf 복원', (recon == df['leaf'].to_numpy()).all())

# 4. 누수 테스트 (2026, smoke 크기 표본) -------------------------------------------
base = C.load_all(smoke=True)
base = base.reset_index(drop=True)    # 2024~2026 표본 (리그 평균이 정의되도록 학습 연도 포함)
a0, league = C.asof_summary(base)
check('누수 테스트 입력 유효 (as-of 결측 아님)', a0['b_swing'].notna().all() and np.isfinite(list(league.values())).all())
d2026 = np.sort(base.loc[base['year'] == 2026, 'game_date'].unique())
h0 = C.history_features(base)
ASOF_COLS = [c for c in a0.columns if not c.startswith('dfb_')]

# 4-1 as-of : 기준일 d0 이후 행을 바꿔도 d0 이전 행 전체, d0 당일 행의 누적값은 그대로
d0 = d2026[len(d2026) // 2]    # 2026 시즌 중간
pert = base.copy()
fut = (pert['game_date'] >= d0).to_numpy()
pert.loc[fut, 'leaf'] = 3
pert.loc[fut, 'in_zone'] = 1 - pert.loc[fut, 'in_zone']
for c in ('release_speed', 'pfx_xa', 'pfx_z'):
    pert.loc[fut, c] = pert.loc[fut, c] + 5
a1, _ = C.asof_summary(pert, league)
before = (base['game_date'] < d0).to_numpy()
same_day = (base['game_date'] == d0).to_numpy()
ok1 = np.allclose(a0[before].to_numpy(), a1[before].to_numpy(), equal_nan=True)
ok2 = np.allclose(a0.loc[same_day, ASOF_COLS].to_numpy(), a1.loc[same_day, ASOF_COLS].to_numpy(), equal_nan=True)
ref0 = base.loc[same_day, ['release_speed']].to_numpy()[:, 0] - a0.loc[same_day, 'dfb_release_speed'].to_numpy()
ref1 = pert.loc[same_day, ['release_speed']].to_numpy()[:, 0] - a1.loc[same_day, 'dfb_release_speed'].to_numpy()
ok3 = np.allclose(ref0, ref1, equal_nan=True)
check('as-of : 미래 변조 -> 과거 행 불변', ok1)
check('as-of : 당일 · 미래 변조 -> 당일 행 누적값 불변', ok2 and ok3)

# 4-2 이력 : 경기별 무작위 시점 이후 변조 -> 그 시점까지 행 불변. 현재 행 반응 변조 -> 현재 행 이력 불변
pos = base.groupby('game_pk').cumcount().to_numpy()
gcut = base.groupby('game_pk')['game_pk'].transform(lambda s: rng.integers(0, len(s))).to_numpy()
futr = pos > gcut
pert = base.copy()
pert.loc[futr, 'release_speed'] += 7
pert.loc[futr, 'pt'] = ((pert.loc[futr, 'pt'] + 3) % 10).astype(np.int8)
pert.loc[futr, 'leaf'] = 3
pert.loc[futr, 'px_b'] += 1
pert.loc[futr, 'in_zone'] = 1 - pert.loc[futr, 'in_zone']
h1 = C.history_features(pert)
past = ~futr
check('이력 : 미래 변조 -> 그 시점까지 행 불변', np.allclose(h0[past].to_numpy(float), h1[past].to_numpy(float), equal_nan=True))
cur = pos == gcut
pert = base.copy()
pert.loc[cur, 'leaf'] = (pert.loc[cur, 'leaf'] + 1) % 6
h2 = C.history_features(pert)
check('이력 : 현재 행 반응 변조 -> 현재 행 이력 불변', np.allclose(h0[cur].to_numpy(float), h2[cur].to_numpy(float), equal_nan=True))

# 4-3 타석 경계 리셋
o = base.sort_values(['game_pk', 'at_bat_number', 'pitch_number'], kind='mergesort')
first = (o['pa'] != o['pa'].shift()).reindex(base.index).to_numpy()
okr = all((h0.loc[first, f'pt_m{L}'] == -1).all() and (h0.loc[first, f'leaf_m{L}'] == -1).all()
          and h0.loc[first, f'dspd_m{L}'].isna().all() for L in C.LAGS)
check('이력 : 타석 첫 투구 lag 없음 (−1 / NaN)', okr, f'첫 투구 {first.sum():,}')
same_pa2 = (o['pa'] == o['pa'].shift(2)).reindex(base.index).to_numpy()
check('이력 : lag2 는 같은 타석 3구째부터', ((h0['pt_m2'] >= 0).to_numpy() == same_pa2).all())

pd.DataFrame(checks).to_csv(os.path.join(OUT, 'checks.csv'), index=False)
ok = all(c['pass'] for c in checks)
log(f'끝 : GA0 {"통과" if ok else "미통과"} ({sum(c["pass"] for c in checks)}/{len(checks)})')
sys.exit(0 if ok else 1)
