"""
Pitch Language Lab v4 Track A 공통 : 투구 프레임 · 반응 라벨 트리 · as-of 요약 · 피처 세트 (R1 / R2a / R2b)

제안서 : docs/proposals/Pitch_Language_Lab_v4_Proposal.md (§4 · §6.3 · §7 · §11)
계획서 : docs/plans/Pitch Language Lab v4 실행 계획 (P0~P1)_261213.md (12/13 결정 : Track A 만, 학습 2024~25, 평가 2026)
사용 : experiments/pitch_v4_p0_audit.py · pitch_v4_p1_response.py

- 분할 : 학습 = 2024 · 2025 정규시즌 (2025 마지막 2주 제외), 튜닝 (early stop · 격자) = 2025 마지막 2주, 평가 = 2026 (회고)
- 반응 leaf 6개 : 0 예외 (HBP · 번트 · 피치아웃 · 자동 볼/스트라이크 · 기록 없음), 1 볼 (take), 2 루킹 스트라이크,
  3 헛스윙 (stuff_pipeline.WHIFF_DESC), 4 파울 (foul · foul_tip), 5 인플레이 (번트 제외)
- head : N (정상) · S|N (스윙) · T|take (루킹 스트라이크) · C|S (접촉) · F|C (페어). leaf 확률 = head 곱 (합 1)
- 물리량은 투구 자체 값. 직구 대비 차이는 투수의 as-of (전일까지) 직구 평균 -> 시즌 전체 기준 (add_stuff_features) 은 미래 누수라 쓰지 않음
- 좌투는 pfx_x · release_pos_x 부호 반전, spin_axis 는 360 − x. plate_x 는 타자 기준 (좌타 반전 : + = 몸쪽 반대 = 바깥쪽)
- as-of 요약 = 2024 부터 누적, 당일 이전까지만 (cumsum − 당일), 리그 평균으로 수축 (k = 200구)
- 이력 (같은 타석 lag 1~3) : R2a = 투수가 정한 것 (구종 · 구속 · 무브먼트 · 위치), R2b = + 타자 반응 (leaf)
- 출력 · 캐시 : outputs/pitch_v4/ (gitignore)
"""
import _root  # noqa: F401
import os
import time
import numpy as np
import pandas as pd

import stuff_pipeline as sp
import pitch_lang as PLG
import pitch_lang_common as PL

SEED = 42
ROOT_OUT = os.path.join('outputs', 'pitch_v4')
CACHE = os.path.join(ROOT_OUT, 'cache')
PKL = PL.PKL
YEARS = (2024, 2025, 2026)
TRAIN, TEST = (2024, 2025), 2026
HOLDOUT_DAYS = 14
K_SHRINK = 200.0
LAGS = (1, 2, 3)

LEAVES = ['exception', 'take_ball', 'take_strike', 'whiff', 'foul', 'fair']
N_LEAF = len(LEAVES)
EXC_DESC = {'hit_by_pitch', 'foul_bunt', 'missed_bunt', 'bunt_foul_tip', 'pitchout', 'swinging_pitchout',
            'automatic_ball', 'automatic_strike'}
BALL_DESC = {'ball', 'blocked_ball'}
FOUL_DESC = {'foul', 'foul_tip'}
BUNT_EVENTS = {'sac_bunt', 'sac_bunt_double_play'}
FB = {0, 1}                     # 직구 계열 (FF, SI). 없으면 FC
HEADS = ['N', 'S', 'T', 'C', 'F']
RAW_COLS = ['game_pk', 'game_date', 'at_bat_number', 'pitch_number', 'pitcher', 'batter', 'p_throws', 'stand',
            'inning', 'inning_topbot', 'outs_when_up', 'on_1b', 'on_2b', 'on_3b', 'balls', 'strikes',
            'bat_score', 'fld_score', 'description', 'events', 'des', 'pitch_type', 'zone', 'n_thruorder_pitcher',
            'release_speed', 'release_spin_rate', 'spin_axis', 'pfx_x', 'pfx_z', 'release_pos_x', 'release_pos_z',
            'release_extension', 'plate_x', 'plate_z', 'sz_top', 'sz_bot', 'vx0', 'vy0', 'vz0', 'ax', 'ay', 'az']


class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, 'w', encoding='utf-8')
        self.t0 = time.time()

    def __call__(self, *a):
        s = f'[{time.time() - self.t0:8.0f}s] ' + ' '.join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + '\n')
        self.f.flush()


# ---------------------------------------------------------------------------
# 프레임 · 라벨
# ---------------------------------------------------------------------------
def label_tree(desc, events, des):
    """description · events · des -> leaf (0~5). 미분류는 −1 (P0 에서 0 이어야 함)"""
    desc = pd.Series(desc).astype(object)
    ev = pd.Series(events).astype(object)
    bunt_play = (desc == 'hit_into_play') & (ev.isin(BUNT_EVENTS) |
                                             pd.Series(des).astype(str).str.contains('bunt', case=False, na=False))
    leaf = np.full(len(desc), -1, np.int8)
    leaf[desc.isin(BALL_DESC).to_numpy()] = 1
    leaf[(desc == 'called_strike').to_numpy()] = 2
    leaf[desc.isin(sp.WHIFF_DESC).to_numpy()] = 3
    leaf[desc.isin(FOUL_DESC).to_numpy()] = 4
    leaf[((desc == 'hit_into_play') & ~bunt_play).to_numpy()] = 5
    leaf[(desc.isin(EXC_DESC) | bunt_play | desc.isna()).to_numpy()] = 0
    return leaf


def head_targets(leaf):
    """head 별 (활성 mask, 목표). 비활성 행은 학습 · 평가에서 빠진다"""
    leaf = np.asarray(leaf)
    return {
        'N': (np.ones(len(leaf), bool), leaf != 0),
        'S': (leaf != 0, np.isin(leaf, (3, 4, 5))),
        'T': (np.isin(leaf, (1, 2)), leaf == 2),
        'C': (np.isin(leaf, (3, 4, 5)), np.isin(leaf, (4, 5))),
        'F': (np.isin(leaf, (4, 5)), leaf == 5),
    }


def leaf_probs(p):
    """head 확률 dict -> leaf 확률 [n, 6]"""
    pN, pS, pT, pC, pF = (np.asarray(p[h], float) for h in HEADS)
    take = pN * (1 - pS)
    sw = pN * pS
    out = np.stack([1 - pN, take * (1 - pT), take * pT, sw * (1 - pC), sw * pC * (1 - pF), sw * pC * pF], 1)
    return out


def load_frame(year):
    """정규시즌 1개 시즌 -> 정렬된 투구 프레임 (기본 파생 · leaf 포함). 캐시 parquet"""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'frame_{year}.parquet')
    if os.path.exists(f):
        return pd.read_parquet(f)
    r = sp.load_regular_season(PKL[year], year=year)
    r = r[[c for c in RAW_COLS if c in r.columns]].copy()
    r = r.sort_values(['game_pk', 'at_bat_number', 'pitch_number'], kind='mergesort').reset_index(drop=True)
    r['year'] = year
    r['game_date'] = pd.to_datetime(r['game_date'])
    r['leaf'] = label_tree(r['description'], r['events'], r['des'])
    r['pa'] = r['game_pk'].astype(np.int64) * 1000 + r['at_bat_number'].astype(np.int64)
    r['pt'] = r['pitch_type'].map(PLG.PT_MAP).map({p: i for i, p in enumerate(PLG.PT_GROUPS)}).fillna(9).astype(np.int8)
    lefty = (r['p_throws'] == 'L').to_numpy()
    r['p_hand'] = lefty.astype(np.int8)
    r['b_hand'] = (r['stand'] == 'L').astype(np.int8)
    r['platoon'] = (r['p_hand'] != r['b_hand']).astype(np.int8)
    r['pfx_xa'] = np.where(lefty, -r['pfx_x'], r['pfx_x'])
    r['rel_xa'] = np.where(lefty, -r['release_pos_x'], r['release_pos_x'])
    r['axis_a'] = np.where(lefty, 360 - r['spin_axis'], r['spin_axis'])
    r['px_b'] = np.where(r['b_hand'] == 1, -r['plate_x'], r['plate_x'])
    r['pz_n'] = sp.norm_plate_z(r)
    vaa, haa = sp.approach_angles(r['vx0'], r['vy0'], r['vz0'], r['ax'], r['ay'], r['az'])
    r['vaa'] = vaa
    r['haa_a'] = np.where(lefty, -haa, haa)
    r['in_zone'] = r['zone'].between(1, 9).fillna(False).astype(np.int8)
    r['runners'] = (r['on_1b'].notna() * 1 + r['on_2b'].notna() * 2 + r['on_3b'].notna() * 4).astype(np.int8)
    r['sdiff'] = (r['fld_score'] - r['bat_score']).clip(-6, 6).astype(np.int8)
    r['inn'] = r['inning'].clip(1, 10).astype(np.int8)
    r['tto'] = r['n_thruorder_pitcher'].fillna(1).clip(1, 4).astype(np.int8)
    r['count_id'] = (r['balls'].clip(0, 3) * 3 + r['strikes'].clip(0, 2)).astype(np.int8)
    r['pnum'] = r['pitch_number'].clip(1, 15).astype(np.int8)
    r['gpc'] = r.groupby(['game_pk', 'pitcher']).cumcount().astype(np.int16)    # 경기 내 이전 투구 수
    r = r.drop(columns=['des', 'on_1b', 'on_2b', 'on_3b', 'inning_topbot'])
    r.to_parquet(f, index=False)
    return r


def load_all(smoke=False):
    """2024~2026 연결 프레임 (시간순). smoke = 시즌마다 경기 200개"""
    fr = []
    for y in YEARS:
        d = load_frame(y)
        if smoke:
            g = np.sort(d['game_pk'].unique())
            keep = np.random.default_rng(SEED + y).choice(g, min(200, len(g)), replace=False)
            d = d[d['game_pk'].isin(keep)]
        fr.append(d)
    df = pd.concat(fr, ignore_index=True)
    return df.sort_values(['game_date', 'game_pk', 'at_bat_number', 'pitch_number'], kind='mergesort').reset_index(drop=True)


def split_masks(df):
    """학습 / 튜닝 / 평가 mask"""
    y = df['year'].to_numpy()
    gd = df['game_date']
    last25 = gd[df['year'] == 2025].max()
    tune = (y == 2025) & (gd >= last25 - pd.Timedelta(days=HOLDOUT_DAYS - 1)).to_numpy()
    train = np.isin(y, TRAIN) & ~tune
    test = y == TEST
    return train, tune, test


# ---------------------------------------------------------------------------
# as-of 요약 (전일까지 누적)
# ---------------------------------------------------------------------------
def _asof(df, keys, cols):
    """keys 단위 · 날짜별 합 -> 전일까지 누적 (당일 제외). 반환 : df 행 순서의 [n, len(cols)]"""
    k = list(keys) + ['game_date']
    daily = df.groupby(k, sort=True)[cols].sum()
    cum = daily.groupby(level=list(range(len(keys)))).cumsum() - daily
    return cum.reindex(pd.MultiIndex.from_frame(df[k])).to_numpy()


def asof_summary(df, league=None):
    """타자 · 투수 as-of 특성 (리그 평균 수축). league = 학습 구간 리그 비율 (없으면 이 프레임의 학습 구간)"""
    leaf = df['leaf'].to_numpy()
    norm = leaf != 0
    sw = np.isin(leaf, (3, 4, 5))
    wh = leaf == 3
    iz = df['in_zone'].to_numpy().astype(bool)
    t = pd.DataFrame({'batter': df['batter'], 'pitcher': df['pitcher'], 'pt': df['pt'], 'game_date': df['game_date'],
                      'n': norm * 1.0, 'sw': (sw & norm) * 1.0, 'wh': wh * 1.0, 'oz': (norm & ~iz) * 1.0,
                      'osw': (sw & ~iz) * 1.0, 'zn': (norm & iz) * 1.0, 'zsw': (sw & iz) * 1.0})
    if league is None:
        tr = np.isin(df['year'].to_numpy(), TRAIN)
        s = t[tr][['n', 'sw', 'wh', 'oz', 'osw', 'zn', 'zsw']].sum()
        league = {'swing': s.sw / s.n, 'whiff_sw': s.wh / s.sw, 'chase': s.osw / s.oz, 'zswing': s.zsw / s.zn,
                  'whiff_p': s.wh / s.n}
    out = pd.DataFrame(index=df.index)
    b = _asof(t, ['batter'], ['n', 'sw', 'wh', 'oz', 'osw', 'zn', 'zsw'])
    n, s_, w, oz, osw, zn, zsw = b.T
    k = K_SHRINK
    out['b_n'] = n
    out['b_swing'] = (s_ + k * league['swing']) / (n + k)
    out['b_whiff'] = (w + k * league['whiff_sw']) / (s_ + k)
    out['b_chase'] = (osw + k * league['chase']) / (oz + k)
    out['b_zswing'] = (zsw + k * league['zswing']) / (zn + k)
    pp = _asof(t, ['pitcher', 'pt'], ['n', 'wh'])
    out['p_pt_n'] = pp[:, 0]
    out['p_pt_whiff'] = (pp[:, 1] + k * league['whiff_p']) / (pp[:, 0] + k)
    # 투수 as-of 직구 평균 (FF · SI, 없으면 FC)
    isfb = df['pt'].isin(FB).to_numpy()
    isfc = (df['pt'] == 2).to_numpy()
    for tag, m in (('fb', isfb), ('fc', isfc)):
        z = pd.DataFrame({'pitcher': df['pitcher'], 'game_date': df['game_date'], 'c': m * 1.0})
        for c in ('release_speed', 'pfx_xa', 'pfx_z'):
            z[c] = np.where(m, df[c].fillna(0), 0.0)
            z['c_' + c] = (m & df[c].notna().to_numpy()) * 1.0
        a = _asof(z, ['pitcher'], ['release_speed', 'pfx_xa', 'pfx_z', 'c_release_speed', 'c_pfx_xa', 'c_pfx_z'])
        with np.errstate(invalid='ignore', divide='ignore'):
            for j, c in enumerate(('release_speed', 'pfx_xa', 'pfx_z')):
                out[f'{tag}_{c}'] = np.where(a[:, 3 + j] > 0, a[:, j] / a[:, 3 + j], np.nan)
    for c in ('release_speed', 'pfx_xa', 'pfx_z'):
        ref = out[f'fb_{c}'].fillna(out[f'fc_{c}'])
        out[f'dfb_{c}'] = df[c].to_numpy() - ref.to_numpy()
    out = out.drop(columns=[c for c in out.columns if c.startswith(('fb_', 'fc_'))])
    return out, league


# ---------------------------------------------------------------------------
# 이력 (같은 타석 lag, 같은 경기 같은 타자)
# ---------------------------------------------------------------------------
def history_features(df):
    """R2a (투수가 정한 이력) · R2b (타자 반응 이력). df 는 game_pk · at_bat_number · pitch_number 순이어야 함"""
    o = df.sort_values(['game_pk', 'at_bat_number', 'pitch_number'], kind='mergesort')
    pa = o['pa'].to_numpy()
    h = pd.DataFrame(index=o.index)
    spd, px, pz = o['release_speed'].to_numpy(), o['px_b'].to_numpy(), o['pz_n'].to_numpy()
    pfxx, pfxz, pt = o['pfx_xa'].to_numpy(), o['pfx_z'].to_numpy(), o['pt'].to_numpy()
    leaf, iz = o['leaf'].to_numpy(), o['in_zone'].to_numpy()
    for L in LAGS:
        same = np.zeros(len(o), bool)
        same[L:] = pa[L:] == pa[:-L]

        def lag(v, fill=np.nan):
            r = np.full(len(v), fill, float)
            r[L:] = v[:-L]
            return np.where(same, r, fill)
        h[f'pt_m{L}'] = lag(pt, -1).astype(np.int8)
        h[f'dspd_m{L}'] = spd - lag(spd)
        h[f'dpfxx_m{L}'] = pfxx - lag(pfxx)
        h[f'dpfxz_m{L}'] = pfxz - lag(pfxz)
        h[f'dloc_m{L}'] = np.hypot(px - lag(px), pz - lag(pz))
        h[f'iz_m{L}'] = lag(iz, -1).astype(np.int8)
        h[f'leaf_m{L}'] = lag(leaf, -1).astype(np.int8)    # R2b
    h['same_pt_m1'] = np.where(h['pt_m1'] >= 0, (h['pt_m1'] == pt).astype(np.int8), -1).astype(np.int8)
    # 같은 경기 · 같은 투수 · 같은 타자 : 이전 타석들 (현재 타석 제외)
    key = o['game_pk'].astype(np.int64) * 10_000_000 + o['pitcher'].astype(np.int64) % 10_000_000
    mb = pd.DataFrame({'k': key.to_numpy(), 'b': o['batter'].to_numpy(), 'pa': pa,
                       'n': 1.0, 'fb': np.isin(pt, list(FB)) * 1.0,
                       'sw': np.isin(leaf, (3, 4, 5)) * 1.0, 'wh': (leaf == 3) * 1.0}, index=o.index)
    g = mb.groupby(['k', 'b'], sort=False)
    for c in ('n', 'fb', 'sw', 'wh'):
        cum = g[c].cumsum() - mb[c]                           # 현재 투구 이전까지
        within = mb.groupby('pa', sort=False)[c].cumsum() - mb[c]   # 현재 타석 안 이전 투구
        mb['prev_' + c] = cum - within                        # 이전 타석들만
    # 이전 타석에서 현재 구종과 같은 구종 비율
    same_pt_prev = np.zeros(len(o))
    for p in range(len(PLG.PT_GROUPS)):
        m = pt == p
        if not m.any():
            continue
        ind = pd.Series((pt == p) * 1.0, index=o.index)
        cum = ind.groupby([mb['k'], mb['b']], sort=False).cumsum() - ind
        within = ind.groupby(mb['pa'], sort=False).cumsum() - ind
        same_pt_prev[m] = (cum - within).to_numpy()[m]
    n_prev = mb['prev_n'].to_numpy()
    h['g_prev_n'] = n_prev
    with np.errstate(invalid='ignore', divide='ignore'):
        h['g_prev_fb'] = np.where(n_prev > 0, mb['prev_fb'] / n_prev, np.nan)
        h['g_prev_samept'] = np.where(n_prev > 0, same_pt_prev / n_prev, np.nan)
    h['g_prev_sw'] = mb['prev_sw'].to_numpy()                 # R2b
    h['g_prev_wh'] = mb['prev_wh'].to_numpy()                 # R2b
    return h.reindex(df.index)


R1_CTX = ['count_id', 'balls', 'strikes', 'outs_when_up', 'runners', 'inn', 'sdiff', 'p_hand', 'b_hand', 'platoon',
          'tto', 'pnum', 'gpc']
R1_PITCH = ['pt', 'release_speed', 'release_spin_rate', 'axis_a', 'pfx_xa', 'pfx_z', 'rel_xa', 'release_pos_z',
            'release_extension', 'vaa', 'haa_a', 'px_b', 'pz_n', 'in_zone']
R1_ASOF = ['b_n', 'b_swing', 'b_whiff', 'b_chase', 'b_zswing', 'p_pt_n', 'p_pt_whiff',
           'dfb_release_speed', 'dfb_pfx_xa', 'dfb_pfx_z']
R2A_HIST = [f'{c}_m{L}' for L in LAGS for c in ('pt', 'dspd', 'dpfxx', 'dpfxz', 'dloc', 'iz')] + \
           ['same_pt_m1', 'g_prev_n', 'g_prev_fb', 'g_prev_samept']
R2B_HIST = [f'leaf_m{L}' for L in LAGS] + ['g_prev_sw', 'g_prev_wh']
FEATURES = {'R1': R1_CTX + R1_PITCH + R1_ASOF,
            'R2a': R1_CTX + R1_PITCH + R1_ASOF + R2A_HIST,
            'R2b': R1_CTX + R1_PITCH + R1_ASOF + R2A_HIST + R2B_HIST}
CATEGORICAL = ['count_id', 'runners', 'pt'] + [f'pt_m{L}' for L in LAGS] + [f'leaf_m{L}' for L in LAGS]


def build_dataset(smoke=False, cache=True):
    """연결 프레임 + as-of + 이력 -> 학습용 테이블 (캐시)"""
    f = os.path.join(CACHE, f'dataset{"_smoke" if smoke else ""}.parquet')
    if cache and os.path.exists(f):
        return pd.read_parquet(f)
    df = load_all(smoke)
    a, _ = asof_summary(df)
    h = history_features(df)
    out = pd.concat([df, a, h], axis=1)
    if cache:
        out.to_parquet(f, index=False)
    return out


# ---------------------------------------------------------------------------
# 평가 도구
# ---------------------------------------------------------------------------
EPS = 1e-12


def bin_ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_diff(a, b, groups, B=1000):
    """동일 행 paired 차이 (a − b) 평균의 경기 군집 bootstrap -> (추정, lo, hi)"""
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = PL.boot_mean(d, groups, B=B)
    lo, hi = PL.ci(bs)
    return d.mean(), lo, hi


def calib(y, p, bins=10):
    """calibration 기울기 (logit 회귀) · ECE (분위 구간)"""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(p / (1 - p))
    a, b = 0.0, 1.0
    for _ in range(25):     # Newton : y ~ σ(a + b x)
        q = 1 / (1 + np.exp(-(a + b * x)))
        w = q * (1 - q)
        g = np.array([np.sum(y - q), np.sum((y - q) * x)])
        H = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
        step = np.linalg.solve(H, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-9:
            break
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side='right') - 1, 0, bins - 1)
    ece = sum(abs(y[idx == i].mean() - p[idx == i].mean()) * (idx == i).mean() for i in range(bins) if (idx == i).any())
    return b, ece


# ---------------------------------------------------------------------------
# A3 : 궤적 · 터널링 · 행동 모델 입력 (surprise)
# ---------------------------------------------------------------------------
# Statcast CSV 에는 y = 50 ft 위치 (x0 · z0) 가 없다 -> 홈플레이트 앞면 위치 (plate_x · plate_z) 를 기준점으로
# 등가속 궤적을 거꾸로 맞춘다. 릴리스 위치 (release_pos_x · z, y = 60.5 − extension) 재구성으로 검증 (QA)
Y50, Y_PLATE, Y_DECISION, T_BEFORE = 50.0, 17 / 12, 23.8, 0.150


def _t_at_y(vy0, ay, y):
    """y = 50 ft 시점 기준, 공이 y 에 있는 시각 (초). y > 50 이면 음수"""
    vy = -np.sqrt(vy0 ** 2 - 2 * ay * (Y50 - y))
    return (vy - vy0) / ay


def traj_points(df):
    """투구별 궤적 요약 : 결정 평면 · 도착 150ms 전 · 홈 · 릴리스의 (x, z), 비행 시간, 릴리스 직후 방향각"""
    vx0, vy0, vz0 = (df[c].to_numpy(float) for c in ('vx0', 'vy0', 'vz0'))
    ax, ay, az = (df[c].to_numpy(float) for c in ('ax', 'ay', 'az'))
    tp = _t_at_y(vy0, ay, Y_PLATE)
    x50 = df['plate_x'].to_numpy(float) - vx0 * tp - 0.5 * ax * tp ** 2
    z50 = df['plate_z'].to_numpy(float) - vz0 * tp - 0.5 * az * tp ** 2

    def pos(t):
        return x50 + vx0 * t + 0.5 * ax * t ** 2, z50 + vz0 * t + 0.5 * az * t ** 2
    y_rel = 60.5 - df['release_extension'].to_numpy(float)
    tr = _t_at_y(vy0, ay, y_rel)
    td = _t_at_y(vy0, ay, Y_DECISION)
    out = {}
    out['xd'], out['zd'] = pos(td)
    out['x150'], out['z150'] = pos(tp - T_BEFORE)
    out['xp'], out['zp'] = df['plate_x'].to_numpy(float), df['plate_z'].to_numpy(float)
    out['xr'], out['zr'] = pos(tr)
    out['yr'] = y_rel
    out['flight'] = tp - tr                                   # 릴리스 -> 홈 (초)
    vyr = vy0 + ay * tr
    out['ang_h'] = np.degrees(np.arctan2(vx0 + ax * tr, -vyr))
    out['ang_v'] = np.degrees(np.arctan2(vz0 + az * tr, -vyr))
    return pd.DataFrame(out, index=df.index)


TUN_LAGS = (1, 2)


def tunnel_features(df):
    """같은 타석 lag 1 · 2 와의 궤적 분리 : early (23.8ft 평면 / 150ms 전) · late (홈) 거리, 증가량, 비행시간 · 릴리스 · 초기각 차"""
    o = df.sort_values(['game_pk', 'at_bat_number', 'pitch_number'], kind='mergesort')
    tp = traj_points(o)
    pa = o['pa'].to_numpy()
    f = pd.DataFrame(index=o.index)
    for L in TUN_LAGS:
        same = np.zeros(len(o), bool)
        same[L:] = pa[L:] == pa[:-L]

        def d(c):
            v = tp[c].to_numpy()
            r = np.full(len(v), np.nan)
            r[L:] = v[L:] - v[:-L]
            return np.where(same, r, np.nan)
        early = np.hypot(d('xd'), d('zd'))
        e150 = np.hypot(d('x150'), d('z150'))
        late = np.hypot(d('xp'), d('zp'))
        f[f'tun_early_m{L}'] = early
        f[f'tun_late_m{L}'] = late
        f[f'tun_growth_m{L}'] = late - early
        f[f'tun_dtime_m{L}'] = d('flight') * 1000
        f[f'tun_drel_m{L}'] = np.sqrt(d('xr') ** 2 + d('zr') ** 2 + d('yr') ** 2)
        f[f'tun_dang_m{L}'] = np.hypot(d('ang_h'), d('ang_v'))
        f[f't150_early_m{L}'] = e150
        f[f't150_growth_m{L}'] = late - e150
    return f.reindex(df.index)


TUN23 = [f'tun_{k}_m{L}' for L in TUN_LAGS for k in ('early', 'late', 'growth', 'dtime', 'drel', 'dang')]
TUN150 = [f't150_{k}_m{L}' for L in TUN_LAGS for k in ('early', 'growth')] + \
         [f'tun_{k}_m{L}' for L in TUN_LAGS for k in ('late', 'dtime', 'drel', 'dang')]


def usage_asof(df):
    """투수 as-of 구종 사용률 (전체 · 상대 타자 손별), 전일까지 누적"""
    n_pt = len(PLG.PT_GROUPS)
    ind = pd.DataFrame({f'u{p}': (df['pt'].to_numpy() == p) * 1.0 for p in range(n_pt)})
    ind['pitcher'], ind['b_hand'], ind['game_date'], ind['n'] = df['pitcher'].to_numpy(), df['b_hand'].to_numpy(), \
        df['game_date'].to_numpy(), 1.0
    cols = [f'u{p}' for p in range(n_pt)] + ['n']
    out = pd.DataFrame(index=df.index)
    for tag, keys in (('all', ['pitcher']), ('hand', ['pitcher', 'b_hand'])):
        a = _asof(ind, keys, cols)
        n = a[:, -1]
        with np.errstate(invalid='ignore', divide='ignore'):
            for p in range(n_pt):
                out[f'use_{tag}_{p}'] = np.where(n > 0, a[:, p] / n, np.nan)
        out[f'use_{tag}_n'] = n
    return out


BEH_FEATURES = R1_CTX + [f'{c}_m{L}' for L in LAGS for c in ('pt', 'leaf', 'iz')] + \
    [f'use_{t}_{p}' for t in ('all', 'hand') for p in range(len(PLG.PT_GROUPS))] + ['use_all_n', 'use_hand_n']
BEH_CATEGORICAL = ['count_id', 'runners'] + [f'pt_m{L}' for L in LAGS] + [f'leaf_m{L}' for L in LAGS]
SURPRISE = ['sur_bits', 'sur_entropy', 'sur_rel']
