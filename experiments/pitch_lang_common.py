"""
Pitch Language Lab 공통 : 투구 단위 Statcast -> 투구 토큰 · 상황 · 위치 · 반응 토큰 테이블

기획서 : docs/plans/Pitch Language Lab 기획서 — 투구를 언어처럼 분석하기_261206.md
사용 : experiments/pitch_lang_p0_ngram.py · pitch_lang_p1_style.py · pitch_lang_p2_transformer.py

- 문서 = (투수, 경기), 문장 = 타석, 단어 = 투구. 정렬은 game_pk · at_bat_number · pitch_number
- 정규시즌만 (sp.load_regular_season). 2025 = 학습 (마지막 2주 = 튜닝 홀드아웃), 2026 = 평가
- 좌투는 plate_x · pfx_x · release_pos_x 부호 반전, spin_axis 는 360 − x -> 우투 기준 좌표로 맞춰 '팔 쪽 / 글러브 쪽'을 같게 본다
- 투구 물리량은 (투수, 병합 구종) 시즌 평균 대비 차이 -> 구위가 아닌 같은 투수 안의 선택(배합)을 본다
- 타자 성향은 직전 시즌 값 (2024 -> 2025, 2025 -> 2026), 리그 평균으로 수축. 타자 ID 는 쓰지 않는다
- 토큰 테이블은 outputs/pitch_lang/cache/tokens_{year}.parquet 로 캐시 (gitignore)
"""
import _root  # noqa: F401
import os
import numpy as np
import pandas as pd

import stuff_pipeline as sp

SEED = 42
CACHE = os.path.join('outputs', 'pitch_lang', 'cache')
PKL = {2024: 'games_24.pkl', 2025: 'games_25_final.pkl', 2026: 'games_26.pkl'}
TRAIN_YEAR, TEST_YEAR = 2025, 2026
HOLDOUT_DAYS = 14          # 2025 마지막 2주 = 튜닝 홀드아웃

# ---------------------------------------------------------------------------
# 어휘
# ---------------------------------------------------------------------------
PT_GROUPS = ['FF', 'SI', 'FC', 'SL', 'SW', 'CU', 'CH', 'FS', 'KN', 'OT']    # 병합 구종 10종
PT_MAP = {'FF': 'FF', 'SI': 'SI', 'FC': 'FC', 'SL': 'SL', 'ST': 'SW', 'SV': 'SW',
          'CU': 'CU', 'KC': 'CU', 'CS': 'CU', 'CH': 'CH', 'SC': 'CH', 'FS': 'FS', 'FO': 'FS',
          'KN': 'KN', 'EP': 'OT', 'FA': 'OT'}
DROP_PT = ['PO', 'UN']     # 피치아웃 · 미분류
N_PT = len(PT_GROUPS)
ZONES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]    # Statcast zone 13칸, 결측 = 13번 칸
N_ZONE = len(ZONES) + 1
N_VBIN = 3                 # 본인 구종 평균 대비 구속 : 0 = −1mph 이하, 1 = ±1, 2 = +1mph 이상
VOCAB = N_PT * N_ZONE * N_VBIN    # 이산 투구 토큰 420개 (시즌 무관 고정 번호)

RESP = ['called_strike', 'take_out', 'ball_in', 'whiff_in', 'whiff_out',
        'foul_in', 'foul_out', 'inplay_in', 'inplay_out', 'other']
RESP_KO = ['루킹 스트라이크', '유인구에 참음', '존 안 볼 판정', '존 안 헛스윙', '체이스 헛스윙',
           '존 안 파울', '체이스 파울', '존 안 인플레이', '체이스 인플레이', '기타']
N_RESP = len(RESP)
SWING_DESC = ['swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'hit_into_play',
              'foul_bunt', 'missed_bunt', 'bunt_foul_tip']    # export_web_data.SWING_DESC 와 같음

# 연속값 열 (투구 토큰)
CONT = ['d_speed', 'd_eff', 'd_pfx_x', 'd_pfx_z', 'd_spin', 'd_axis', 'd_rel_x', 'd_rel_z', 'd_ext', 'd_arm',
        'px', 'pz', 'edge']
# 상황 · 위치 범주 열 (이름 -> 범주 수)
CTX_CAT = {'count': 12, 'baseout': 24, 'sdiff': 7, 'inn': 10, 'home': 2, 'wexp': 5,
           'p_hand': 2, 'b_hand': 2, 'platoon': 2, 'pcount': 8, 'rest': 6}
POS_CAT = {'pnum': 12, 'abn': 8, 'tto': 4, 'prior_pa': 4}
BAT_CONT = ['b_chase', 'b_whiff', 'b_zswing', 'b_ev']    # 직전 시즌 타자 성향 (표준화)

ZONE_HALF_X = (17 / 2 + 1.45) / 12    # 홈플레이트 반폭 + 공 반지름 (ft)
Z_LO, Z_HI = 1.5, 3.5                 # norm_plate_z 기준 존


def tok_id(pt, zone, vbin):
    return (np.asarray(pt) * N_ZONE + np.asarray(zone)) * N_VBIN + np.asarray(vbin)


def tok_name(t):
    t = int(t)
    pt, r = divmod(t, N_ZONE * N_VBIN)
    z, v = divmod(r, N_VBIN)
    zs = str(ZONES[z]) if z < len(ZONES) else '?'
    return f'{PT_GROUPS[pt]}-z{zs}-{"slow" if v == 0 else "fast" if v == 2 else "avg"}'


# ---------------------------------------------------------------------------
# 타자 성향 (직전 시즌)
# ---------------------------------------------------------------------------
def _in_zone(d):
    return d['zone'].between(1, 9).fillna(False).astype(bool)


def batter_tendency(prev):
    """직전 시즌 투구로 타자별 체이스율 · 헛스윙률 · 존 스윙률 · 평균 타구 속도 (리그 평균으로 수축)"""
    d = prev[prev['description'].notna() & prev['zone'].notna()]
    sw = d['description'].isin(SWING_DESC)
    wh = d['description'].isin(sp.WHIFF_DESC)
    iz = _in_zone(d)
    g = pd.DataFrame({'batter': d['batter'], 'sw': sw, 'wh': wh, 'iz': iz, 'oz': ~iz,
                      'osw': sw & ~iz, 'zsw': sw & iz,
                      'ev': d['launch_speed'].where(d['type'] == 'X')})
    a = g.groupby('batter').agg(oz=('oz', 'sum'), osw=('osw', 'sum'), iz=('iz', 'sum'), zsw=('zsw', 'sum'),
                                sw=('sw', 'sum'), wh=('wh', 'sum'), ev_n=('ev', 'count'), ev=('ev', 'mean'))
    L = a.sum()
    lg = {'chase': L.osw / L.oz, 'zswing': L.zsw / L.iz, 'whiff': L.wh / L.sw, 'ev': g['ev'].mean()}
    k, kev = 200, 50
    out = pd.DataFrame(index=a.index)
    out['b_chase'] = (a.osw + k * lg['chase']) / (a.oz + k)
    out['b_zswing'] = (a.zsw + k * lg['zswing']) / (a.iz + k)
    out['b_whiff'] = (a.wh + k * lg['whiff']) / (a.sw + k)
    out['b_ev'] = (a.ev.fillna(0) * a.ev_n + kev * lg['ev']) / (a.ev_n + kev)
    return out, pd.Series({'b_chase': lg['chase'], 'b_zswing': lg['zswing'], 'b_whiff': lg['whiff'], 'b_ev': lg['ev']})


# ---------------------------------------------------------------------------
# 토큰 테이블
# ---------------------------------------------------------------------------
def _bin(x, edges):
    return np.digitize(np.asarray(x, float), edges)


def build_tokens(year):
    """정규시즌 1개 시즌 -> 투구 1행 토큰 테이블"""
    raw = sp.load_regular_season(PKL[year], year=year)
    d = raw[raw['pitch_type'].notna() & ~raw['pitch_type'].isin(DROP_PT)].copy()
    d = d.sort_values(['game_pk', 'at_bat_number', 'pitch_number']).reset_index(drop=True)
    out = pd.DataFrame({'game_pk': d['game_pk'].to_numpy(), 'game_date': d['game_date'].to_numpy(),
                        'pitcher': d['pitcher'].to_numpy(), 'batter': d['batter'].to_numpy(),
                        'at_bat_number': d['at_bat_number'].to_numpy(), 'pitch_number': d['pitch_number'].to_numpy()})
    out['doc'] = pd.factorize(d['pitcher'].astype(str) + '_' + d['game_pk'].astype(str))[0]
    out['pa'] = pd.factorize(d['game_pk'].astype(str) + '_' + d['at_bat_number'].astype(str))[0]
    out['t'] = out.groupby('doc').cumcount()

    # 좌우 정규화
    lefty = (d['p_throws'] == 'L').to_numpy()
    sgn = np.where(lefty, -1.0, 1.0)
    pfx_x = d['pfx_x'].to_numpy() * 12 * sgn
    pfx_z = d['pfx_z'].to_numpy() * 12
    rel_x = d['release_pos_x'].to_numpy() * sgn
    axis = np.where(lefty, 360 - d['spin_axis'].to_numpy(), d['spin_axis'].to_numpy())
    px = d['plate_x'].to_numpy() * sgn
    pz = sp.norm_plate_z(d).to_numpy()

    # 구종
    ptg = d['pitch_type'].map(PT_MAP).fillna('OT')
    out['pt'] = ptg.map({p: i for i, p in enumerate(PT_GROUPS)}).to_numpy()
    out['pt_raw'] = d['pitch_type'].to_numpy()

    # 본인 (투수, 병합 구종) 평균 대비 차이
    tmp = pd.DataFrame({'pitcher': d['pitcher'].to_numpy(), 'pt': out['pt'],
                        'speed': d['release_speed'].to_numpy(), 'eff': d['effective_speed'].to_numpy(),
                        'pfx_x': pfx_x, 'pfx_z': pfx_z, 'spin': d['release_spin_rate'].to_numpy(),
                        'axis': axis, 'rel_x': rel_x, 'rel_z': d['release_pos_z'].to_numpy(),
                        'ext': d['release_extension'].to_numpy(), 'arm': d['arm_angle'].to_numpy()})
    grp = tmp.groupby(['pitcher', 'pt'])
    for c in ['speed', 'eff', 'pfx_x', 'pfx_z', 'spin', 'axis', 'rel_x', 'rel_z', 'ext', 'arm']:
        dv = tmp[c] - grp[c].transform('mean')
        if c == 'axis':
            dv = (dv + 180) % 360 - 180
        out['d_' + c] = dv.fillna(0).to_numpy()

    # 로케이션 : 팔 쪽 기준 plate_x, 존 높이 정규화 plate_z, 존 경계까지 부호 있는 거리 (+ = 존 밖, ft)
    out['px'] = np.nan_to_num(px)
    out['pz'] = np.nan_to_num(pd.Series(pz).fillna(2.5).to_numpy(), nan=2.5)
    dx = np.abs(out['px']) - ZONE_HALF_X
    dz = np.maximum(Z_LO - out['pz'], out['pz'] - Z_HI)
    outside = np.hypot(np.maximum(dx, 0), np.maximum(dz, 0))
    inside = np.maximum(dx, dz)    # 존 안이면 음수 (가장 가까운 경계까지)
    out['edge'] = np.where((dx > 0) | (dz > 0), outside, inside)

    # 이산 토큰
    zmap = {z: i for i, z in enumerate(ZONES)}
    out['zone13'] = d['zone'].map(zmap).fillna(len(ZONES)).astype(int).to_numpy()
    out['in_zone'] = d['zone'].between(1, 9).fillna(False).to_numpy(bool)
    out['vbin'] = np.where(out['d_speed'] <= -1, 0, np.where(out['d_speed'] >= 1, 2, 1))
    out['tok'] = tok_id(out['pt'], out['zone13'], out['vbin'])

    # 상황
    balls, strikes = d['balls'].clip(0, 3).to_numpy(), d['strikes'].clip(0, 2).to_numpy()
    out['balls'], out['strikes'] = balls, strikes
    out['count'] = balls * 3 + strikes
    runners = (d['on_1b'].notna().astype(int) + 2 * d['on_2b'].notna().astype(int)
               + 4 * d['on_3b'].notna().astype(int)).to_numpy()
    out['baseout'] = d['outs_when_up'].clip(0, 2).to_numpy() * 8 + runners
    psd = -d['bat_score_diff'].to_numpy()    # 투수 쪽 점수차
    out['sdiff'] = _bin(psd, [-3.5, -1.5, -0.5, 0.5, 1.5, 3.5])
    out['inn'] = np.clip(d['inning'].to_numpy(), 1, 10) - 1
    out['home'] = (d['inning_topbot'] == 'Top').astype(int).to_numpy()    # 초 = 홈팀 투수
    out['wexp'] = _bin(1 - d['bat_win_exp'].fillna(0.5).to_numpy(), [0.1, 0.3, 0.7, 0.9])
    out['p_hand'] = lefty.astype(int)
    out['b_hand'] = (d['stand'] == 'L').astype(int).to_numpy()
    out['platoon'] = (out['p_hand'] != out['b_hand']).astype(int)
    out['pcount'] = np.minimum(out['t'].to_numpy() // 15, 7)
    rest = d['pitcher_days_since_prev_game'].to_numpy()
    out['rest'] = np.where(np.isnan(rest), 0, 1 + _bin(rest, [1.5, 3.5, 5.5, 7.5]))
    # 위치
    out['pnum'] = np.clip(d['pitch_number'].to_numpy(), 1, 12) - 1
    out['abn'] = np.minimum((d['at_bat_number'].to_numpy() - 1) // 10, 7)
    out['tto'] = np.clip(d['n_thruorder_pitcher'].fillna(1).to_numpy(), 1, 4).astype(int) - 1
    out['prior_pa'] = np.clip(d['n_priorpa_thisgame_player_at_bat'].fillna(0).to_numpy(), 0, 3).astype(int)

    # 타자 성향 (직전 시즌)
    if year - 1 in PKL:
        tend, lg = batter_tendency(sp.load_regular_season(PKL[year - 1], year=year - 1))
        bt = tend.reindex(d['batter'].to_numpy())
        for c in BAT_CONT:
            v = bt[c].fillna(lg[c]).to_numpy()
            out[c] = (v - tend[c].mean()) / tend[c].std()
        out['b_prev'] = bt['b_chase'].notna().to_numpy()
    else:
        for c in BAT_CONT:
            out[c] = 0.0
        out['b_prev'] = False

    # 반응 토큰
    desc = d['description'].to_numpy()
    iz = out['in_zone'].to_numpy()
    r = np.full(len(d), RESP.index('other'))
    r[desc == 'called_strike'] = 0
    isb = np.isin(desc, ['ball', 'blocked_ball'])
    r[isb & ~iz] = 1
    r[isb & iz] = 2
    isw = np.isin(desc, sp.WHIFF_DESC)
    r[isw & iz], r[isw & ~iz] = 3, 4
    isf = np.isin(desc, ['foul', 'foul_tip'])
    r[isf & iz], r[isf & ~iz] = 5, 6
    isp = desc == 'hit_into_play'
    r[isp & iz], r[isp & ~iz] = 7, 8
    out['resp'] = r
    out['description'] = desc
    out['swing'] = np.isin(desc, SWING_DESC)
    out['whiff'] = isw
    for c in ['bat_speed', 'swing_length', 'attack_angle', 'launch_speed', 'launch_angle',
              'launch_speed_angle', 'estimated_woba_using_speedangle', 'delta_pitcher_run_exp']:
        out[c] = d[c].to_numpy()
    out['events'] = d['events'].to_numpy()
    out['pa_end'] = d['events'].notna().to_numpy()
    return out


def load_tokens(year, smoke=False):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'tokens_{year}.parquet')
    if os.path.exists(f):
        df = pd.read_parquet(f)
    else:
        df = build_tokens(year)
        df.to_parquet(f, index=False)
    if smoke:    # 경기 20% 표본
        g = df['game_pk'].unique()
        keep = np.random.default_rng(SEED).choice(g, len(g) // 5, replace=False)
        df = df[df['game_pk'].isin(keep)].copy()
        df['doc'] = pd.factorize(df['doc'])[0]
        df['pa'] = pd.factorize(df['pa'])[0]
    return df.reset_index(drop=True)


def holdout_mask(df):
    """2025 마지막 2주 = 튜닝 홀드아웃"""
    gd = pd.to_datetime(df['game_date'])
    return (gd >= gd.max() - pd.Timedelta(days=HOLDOUT_DAYS - 1)).to_numpy()


def half_mask(df):
    """시즌 전반기 (날짜 중앙값 이전) True"""
    gd = pd.to_datetime(df['game_date'])
    return (gd < gd.quantile(0.5)).to_numpy()


def add_prev(df, cols=('pt', 'tok', 'resp'), lags=(1, 2)):
    """같은 타석 안의 직전 투구 정보 (없으면 −1). 반응은 직전 투구의 반응만 -> 누수 없음"""
    same = {}
    for L in lags:
        same[L] = (df['pa'].shift(L) == df['pa']).to_numpy()
        for c in cols:
            v = df[c].shift(L).to_numpy()
            df[f'{c}_m{L}'] = np.where(same[L], v, -1).astype(int)
    return df


# ---------------------------------------------------------------------------
# 투수 클러스터 부트스트랩
# ---------------------------------------------------------------------------
def boot_mean(values, groups, B=1000, seed=SEED):
    """투수(groups) 단위 복원추출로 values 평균의 부트스트랩 분포. values: (n,) 또는 (n, k) -> (B,) 또는 (B, k)"""
    v = np.asarray(values, float)
    one = v.ndim == 1
    if one:
        v = v[:, None]
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    G = inv.max() + 1
    sums = np.zeros((G, v.shape[1]))
    np.add.at(sums, inv, v)
    cnt = np.bincount(inv, minlength=G).astype(float)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)]).astype(float)
    res = (W @ sums) / (W @ cnt)[:, None]
    return res[:, 0] if one else res


def ci(boot, q=(0.025, 0.975)):
    return np.quantile(boot, q, axis=0)


def boot_stat(groups, stat_fn, B=1000, seed=SEED):
    """일반 통계량용 투수 부트스트랩 : stat_fn(행 인덱스 배열) -> float"""
    groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    rows = [np.where(inv == g)[0] for g in range(len(ug))]
    rng = np.random.default_rng(seed)
    return np.array([stat_fn(np.concatenate([rows[g] for g in rng.integers(0, len(ug), len(ug))])) for _ in range(B)])


def device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def fmt_ci(est, lo, hi, p=4):
    return f'{est:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]'


# ---------------------------------------------------------------------------
# 저자 식별 (P1 · P2 공통)
# ---------------------------------------------------------------------------
def doc_meta(df):
    """문서(투수 경기)별 투수 · 날짜 · 투구 수 · 전반기 여부 (doc 번호 순)"""
    m = df.groupby('doc').agg(pitcher=('pitcher', 'first'), game_date=('game_date', 'first'), n=('tok', 'size'), p_hand=('p_hand', 'first'))
    m['first_half'] = pd.to_datetime(m['game_date']) < pd.to_datetime(df['game_date']).quantile(0.5)
    return m.sort_index()


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def authorship_ranks(V, meta, min_g=5, min_pitch=10):
    """후반기 경기 1개 벡터 -> 전반기 시즌 벡터(경기 평균) 중 코사인 순위. 전반기 참조로 표준화. (순위, 쿼리 투수, 후보 수)"""
    n1 = meta[meta['first_half']]['pitcher'].value_counts()
    n2 = meta[~meta['first_half']]['pitcher'].value_counts()
    cand = np.array(sorted(set(n1[n1 >= min_g].index) & set(n2.index)))
    ref_m = (meta['first_half'] & meta['pitcher'].isin(cand)).to_numpy()
    ref = pd.DataFrame(V[meta.index[ref_m]], index=meta['pitcher'][ref_m].to_numpy()).groupby(level=0).mean().loc[cand].to_numpy()
    qm = (~meta['first_half']) & meta['pitcher'].isin(cand) & (meta['n'] >= min_pitch)
    q = V[meta.index[qm]]
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    sim = _unit((q - mu) / sd) @ _unit((ref - mu) / sd).T
    true = np.searchsorted(cand, meta['pitcher'][qm].to_numpy())
    rank = (sim > sim[np.arange(len(q)), true][:, None]).sum(1) + 1
    return rank, meta['pitcher'][qm].to_numpy(), len(cand), meta['n'][qm].to_numpy()
