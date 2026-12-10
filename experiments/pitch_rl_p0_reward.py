"""
Pitch Language Lab v3.0 검토 P0 — 데이터 감사 · RE288 · 기대실점 보상 · G0 단위 점검 (seed 42)

실행 : python experiments/pitch_rl_p0_reward.py [--smoke]
- RE288 : 2024 완결 반이닝의 상태별 잔여 득점 평균. 표본 적은 칸은 (base-out RE24 + 카운트 효과) 로 수축, κ 는 2025 마지막 2주에서 선택
- 보상 r_t = RE(x_t) − RE(x_{t+1}^real) − d_t, return = 타석 안 γ=1 역누적 (pitch_rl_common)
- E0 : 우리 보상 vs Statcast delta_pitcher_run_exp (상관 · 부호 일치 · 사건별 평균 차이). 진단용이지 기준 아님
- G0 : 제안서 4.3 / 10.4 가상 타석, telescoping, 홈런 · 볼넷 · 마지막 아웃 · 2S 파울 self-loop, 타석 경계
출력 : outputs/pitch_rl/p0/ , 캐시 outputs/pitch_rl/cache/{re288.csv, episodes_{year}.parquet}
"""
import _root  # noqa: F401
import argparse, os, sys, warnings
import numpy as np
import pandas as pd

import pitch_rl_common as C

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
ARGS = ap.parse_args()
SMOKE = ARGS.smoke
OUT = os.path.join(C.ROOT_OUT, 'p0', *(['smoke'] if SMOKE else []))
log = C.Logger(OUT)
SUF = '_smoke' if SMOKE else ''


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


log('시작', 'smoke' if SMOKE else 'full')

# ---------------------------------------------------------------------------
# 1. 원자료 · 반이닝 감사
# ---------------------------------------------------------------------------
raw = {y: C.load_raw(y) for y in (C.RE_YEAR, C.TRAIN_YEAR, C.TEST_YEAR)}
rows = []
for y, r in raw.items():
    h = r.groupby('half').agg(complete=('half_complete', 'first'), last_outs=('outs_when_up', 'last'), n=('s', 'size'))
    rows.append({'시즌': y, '투구': len(r), '경기': r['game_pk'].nunique(), '반이닝': len(h), '미완결 반이닝': int((~h['complete']).sum()),
                 '완결 반이닝 중 마지막 투구 2아웃 비율': (h.loc[h['complete'], 'last_outs'] == 2).mean(),
                 'count 이상치 투구': int(r['bad_count'].sum())})
aud_half = pd.DataFrame(rows)
save(aud_half, 'audit_halfinning.csv', index=False)
for r_ in rows:
    log(f"  {r_['시즌']}: 투구 {r_['투구']:,} 경기 {r_['경기']:,} 반이닝 {r_['반이닝']:,} 미완결 {r_['미완결 반이닝']} | 완결 반이닝 마지막 투구 2아웃 {r_['완결 반이닝 중 마지막 투구 2아웃 비율']:.3f}")

# ---------------------------------------------------------------------------
# 2. RE288 (2024) · κ 선택 (2025 마지막 2주)
# ---------------------------------------------------------------------------
n, sm, sq = C.re_cells(raw[C.RE_YEAR])
r25 = raw[C.TRAIN_YEAR]
ho = C.holdout_mask(r25) & r25['half_complete'].to_numpy() & ~r25['bad_count'].to_numpy()
r26 = raw[C.TEST_YEAR]
te = (r26['half_complete'] & ~r26['bad_count']).to_numpy()
krows = []
for k in (0, 1, 3, 10, 30, 100, 300, 1000, 3000):
    re, _ = C.fit_re(n, sm, k)
    mse_ho = np.mean((r25['runs_to_end'].to_numpy()[ho] - re[r25['s'].to_numpy()[ho]]) ** 2)
    mse_te = np.mean((r26['runs_to_end'].to_numpy()[te] - re[r26['s'].to_numpy()[te]]) ** 2)
    krows.append({'kappa': k, 'MSE_2025홀드아웃': mse_ho, 'MSE_2026(참고)': mse_te})
kt = pd.DataFrame(krows)
KAPPA = int(kt.loc[kt['MSE_2025홀드아웃'].idxmin(), 'kappa'])
save(kt, 're_kappa.csv', index=False)
log('κ 선택 (2025 홀드아웃 잔여득점 MSE) :', '; '.join(f"κ={r['kappa']} {r['MSE_2025홀드아웃']:.5f}" for r in krows), '-> κ =', KAPPA)
RE, M = C.fit_re(n, sm, KAPPA)
b, s_, o, B = C.decode_state(np.arange(C.N_STATE))
ybar = sm / np.maximum(n, 1)
se = np.sqrt(np.maximum(sq / np.maximum(n, 1) - ybar ** 2, 0) / np.maximum(n, 1))
re_tab = pd.DataFrame({'s': np.arange(C.N_STATE), 'balls': b, 'strikes': s_, 'outs': o, 'runners': B, 'n': n.astype(int),
                       'ybar': ybar, 'se': se, 'm_pool': M, 're': RE})
os.makedirs(C.CACHE, exist_ok=True)
re_tab.to_csv(os.path.join(C.CACHE, 're288.csv'), index=False)
save(re_tab, 're288.csv', index=False)
re24 = re_tab[(re_tab.balls == 0) & (re_tab.strikes == 0)].pivot(index='runners', columns='outs', values='re')
save(re24, 're24_at_0_0.csv')
log(f'RE288 (2024, κ={KAPPA}) : 칸 표본 최소 {int(n.min())}, 중앙 {int(np.median(n))}, 100 미만 칸 {(n < 100).sum()} | '
    f'0-0 무사 주자없음 {RE[C.state_index(0, 0, 0, 0)]:.3f}, 0-0 무사 만루 {RE[C.state_index(0, 0, 0, 7)]:.3f}, 0-2 2사 주자없음 {RE[C.state_index(0, 2, 2, 0)]:.3f}, 3-0 무사 주자없음 {RE[C.state_index(3, 0, 0, 0)]:.3f}')
# 단조성 진단 : 같은 base-out 에서 볼 +1 -> RE 증가, 스트라이크 +1 -> RE 감소 비율
mono_b = np.mean([RE[C.state_index(bb + 1, ss, oo, rr)] >= RE[C.state_index(bb, ss, oo, rr)] for bb in range(3) for ss in range(3) for oo in range(3) for rr in range(8)])
mono_s = np.mean([RE[C.state_index(bb, ss + 1, oo, rr)] <= RE[C.state_index(bb, ss, oo, rr)] for bb in range(4) for ss in range(2) for oo in range(3) for rr in range(8)])
log(f'  단조성 : 볼 +1 -> RE 증가 {mono_b:.3f}, 스트라이크 +1 -> RE 감소 {mono_s:.3f}')

# ---------------------------------------------------------------------------
# 3. G0 단위 점검
# ---------------------------------------------------------------------------
rw, rt = C.pa_rewards([.52, .44, .48, .33], [.44, .48, .33, .27], [0, 0, 0, 0])
assert np.allclose(rw, [.08, -.04, .15, .06], atol=1e-9) and abs(rt[0] - .25) < 1e-9 and abs(rt[1] - .17) < 1e-9
rw, _ = C.pa_rewards([2.10], [1.85], [1])
assert abs(rw[0] + 0.75) < 1e-9
for bad in (([.5, .4], [.3, .2], [0, 0]),):     # 상태 연결이 맞지 않으면 거부
    try:
        C.pa_rewards(*bad); raise AssertionError('미연결 전이를 거부하지 않음')
    except ValueError:
        pass
rng = np.random.default_rng(C.SEED)
eid = np.sort(rng.integers(0, 50, 400)); rr = rng.normal(size=400)
ref = pd.Series(rr).groupby(eid).transform(lambda x: x[::-1].cumsum()[::-1]).to_numpy()
assert np.allclose(C.batch_returns(rr, eid), ref, atol=1e-10)
log('G0 가상 타석 : 보상 [.08, −.04, .15, .06] · return .25 / .17 · 밀어내기 −0.75 · 미연결 거부 · 배치 return 통과')

g0, audits, e0rows, E0ev = [], [], [], []
for y in (C.TRAIN_YEAR, C.TEST_YEAR):
    ep, audit, rawy = C.build_episodes(y, RE, SMOKE, with_audit=True)
    audit.insert(0, '시즌', y); audits.append(audit)
    ep.to_parquet(os.path.join(C.CACHE, f'episodes_{y}{SUF}.parquet'), index=False)
    log(f'{y} episode : 타석 {ep["pa"].nunique():,} / 투구 {len(ep):,} | 제외 타석 {audit.loc[audit["사유"] == "excluded", "비율"].iloc[0]:.2%}')
    # telescoping : 타석 첫 투구 G = RE(첫 상태) − RE(타석 뒤 실제 상태) − Σd
    g = ep.groupby('pa', sort=False)
    tele = g['G'].first() - (g['re'].first() - g['re_next'].last() - g['d'].sum())
    # 타석 경계 : 타석 안 연결 re_next[t] == re[t+1], 마지막 행 G == r
    nl = ~ep['done'].to_numpy()
    link = np.abs(ep['re_next'].to_numpy()[nl] - ep['re'].to_numpy()[1:][nl[:-1]]).max() if nl.any() else 0.0
    lastg = np.abs(ep['G'].to_numpy()[~nl] - ep['r'].to_numpy()[~nl]).max()
    sparse = g['G'].first() - (-(g['d'].sum()) - g['re_next'].last())        # dense return − sparse return = 시작 RE
    sp_ok = np.abs(sparse - g['re'].first()).max()
    # 사건별 회계 (마지막 투구 기준)
    last = ep[ep['done']]
    pop = np.array([bin(v).count('1') for v in range(8)])
    hr = last[last['events'] == 'home_run']
    hr_ok = ((hr['d'] == 1 + pop[hr['runners']]) & ((hr['s_next'] < 0) | (C.decode_state(hr['s_next'].clip(0))[3] == 0))).mean()
    bb = last[(last['events'] == 'walk') & (last['runners'] == 0) & (last['s_next'] >= 0)]
    bb_ok = ((C.decode_state(bb['s_next'])[3] & 1 == 1) & (C.decode_state(bb['s_next'])[2] == bb['outs_when_up']) & (bb['d'] == 0)).mean()
    lo = last[(last['outs_when_up'] == 2) & last['events'].isin(['strikeout', 'field_out', 'force_out'])]
    lo_ok = ((lo['s_next'] < 0) & (lo['re_next'] == 0)).mean()
    f2 = ep[(ep['description'] == 'foul') & (ep['strikes'] == 2) & ~ep['f_runner_event']]
    f2_ok = (f2['s_next'] == f2['s']).mean()
    f2r = np.abs(f2.loc[f2['s_next'] == f2['s'], 'r']).max()
    row = {'시즌': y, 'telescoping 최대오차': float(np.abs(tele).max()), '타석내 연결 최대오차': float(link), '마지막 행 G=r 오차': float(lastg),
           'dense−sparse=시작RE 오차': float(sp_ok), '홈런 회계 일치': hr_ok, '홈런 n': len(hr), '주자없음 볼넷 -> 1루 주자 · 아웃 유지': bb_ok, '볼넷 n': len(bb),
           '2아웃 아웃 -> 반이닝 종료 RE 0': lo_ok, '마지막 아웃 n': len(lo), '2S 파울 self-loop': f2_ok, '2S 파울 self-loop 보상 최대': float(f2r), '2S 파울 n': len(f2)}
    g0.append(row)
    log(f'  G0 {y} : telescoping {row["telescoping 최대오차"]:.1e}, 연결 {row["타석내 연결 최대오차"]:.1e}, 홈런 {hr_ok:.4f}, 볼넷 {bb_ok:.4f}, 마지막 아웃 {lo_ok:.4f}, 2S 파울 {f2_ok:.4f} (보상 {f2r:.1e})')
    assert row['telescoping 최대오차'] < 1e-6 and row['타석내 연결 최대오차'] < 1e-9 and row['마지막 행 G=r 오차'] < 1e-6 and row['dense−sparse=시작RE 오차'] < 1e-6
    assert hr_ok > 0.99 and bb_ok > 0.98 and lo_ok > 0.99 and f2_ok > 0.99 and f2r < 1e-12
    # E0 : delta_pitcher_run_exp 와 비교 (부호 규약 먼저 확인)
    v = ep[['r', 'delta_pitcher_run_exp', 'dre', 'description', 'events', 'done', 'f_runner_event']].dropna(subset=['delta_pitcher_run_exp'])
    sign_conv = np.corrcoef(v['delta_pitcher_run_exp'], -v['dre'])[0, 1] if v['dre'].notna().all() else np.nan
    nz = (v['r'].abs() > 1e-9) & (v['delta_pitcher_run_exp'].abs() > 1e-9)
    e0rows.append({'시즌': y, 'n': len(v), 'corr(r, delta_pitcher_run_exp)': np.corrcoef(v['r'], v['delta_pitcher_run_exp'])[0, 1],
                   '부호 일치(둘 다 0 아님)': (np.sign(v['r'][nz]) == np.sign(v['delta_pitcher_run_exp'][nz])).mean(),
                   '평균 r': v['r'].mean(), '평균 delta_pitcher_run_exp': v['delta_pitcher_run_exp'].mean(),
                   'MAE': (v['r'] - v['delta_pitcher_run_exp']).abs().mean(),
                   '비투구 이벤트 없는 투구 corr': np.corrcoef(v.loc[~v['f_runner_event'], 'r'], v.loc[~v['f_runner_event'], 'delta_pitcher_run_exp'])[0, 1],
                   'corr(delta_pitcher_run_exp, −delta_run_exp)': sign_conv})
    v['사건'] = np.where(v['done'], v['events'].fillna('?'), v['description'].fillna('?'))
    ev = v.groupby('사건').agg(n=('r', 'size'), 평균_r=('r', 'mean'), 평균_dpre=('delta_pitcher_run_exp', 'mean'))
    ev['차이'] = ev['평균_r'] - ev['평균_dpre']; ev.insert(0, '시즌', y)
    E0ev.append(ev[ev['n'] >= 50].sort_values('n', ascending=False))
    # 타석 return 요약
    pr = g['G'].first()
    log(f'  {y} 타석 return (투수 관점) 평균 {pr.mean():+.4f} sd {pr.std():.3f} | 투구 보상 평균 {ep["r"].mean():+.4f}')

save(pd.DataFrame(g0), 'g0_checks.csv', index=False)
save(pd.concat(audits), 'audit_episodes.csv', index=False)
e0 = pd.DataFrame(e0rows)
save(e0, 'e0_summary.csv', index=False)
save(pd.concat(E0ev), 'e0_by_event.csv')
for r_ in e0rows:
    log(f"E0 {r_['시즌']} : corr {r_['corr(r, delta_pitcher_run_exp)']:.4f} (비투구 이벤트 제외 {r_['비투구 이벤트 없는 투구 corr']:.4f}), 부호 일치 {r_['부호 일치(둘 다 0 아님)']:.4f}, "
        f"평균 r {r_['평균 r']:+.5f} vs {r_['평균 delta_pitcher_run_exp']:+.5f}, MAE {r_['MAE']:.4f} | 부호 규약 corr(dpre, −dre) {r_['corr(delta_pitcher_run_exp, −delta_run_exp)']:.4f}")
for a in audits:
    log('  감사', a['시즌'].iloc[0], '; '.join(f"{r['사유']} {r['타석']:,} ({r['비율']:.2%})" for _, r in a.iterrows()))
log('끝 (G0 통과)')
