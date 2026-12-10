"""
Pitch Language Lab v3.0 (Offline RL) 검토 공통 : 타석 episode · RE288 상태 · 보상 · 장치 선택

제안서 : docs/proposals/Pitch_Language_Lab_OfflineRL_제안서_261210.md (P0~P2 만 검토)
사용 : experiments/pitch_rl_p0_reward.py · pitch_rl_p1_behavior.py · pitch_rl_p2_iohmm.py

- 분할은 기존 PLL 실험과 같다 : RE 표 = 2024 완결 이닝, 학습 = 2025 (마지막 2주 제외), 튜닝 = 2025 마지막 2주, 평가 = 2026
- episode = 완결 타석 (game_pk, at_bat_number). 행동 = 투구의 병합 구종 10종 (pitch_lang.PT_GROUPS)
- 상태 x = (balls 0~3, strikes 0~2, outs 0~2, 주자 bitmask 0~7) -> 288. 인덱스 = ((b*3 + s)*3 + o)*8 + B
- 보상 r_t = RE(x_t) − RE(x_{t+1}^real) − d_t (투수 관점, + 좋음). x_{t+1} 은 같은 반이닝의 다음 실제 투구 상태,
  반이닝이 끝나면 RE = 0. d_t 는 그 사이 실제 득점 (도루·견제 등 투구 사이 비투구 이벤트도 이 구간에 포함)
- 출력 · 캐시 : outputs/pitch_rl/ (gitignore)
"""
import _root  # noqa: F401
import os
import numpy as np
import pandas as pd
import torch

import stuff_pipeline as sp
import pitch_lang_common as PL

SEED = 42
ROOT_OUT = os.path.join('outputs', 'pitch_rl')
CACHE = os.path.join(ROOT_OUT, 'cache')
RE_YEAR, TRAIN_YEAR, TEST_YEAR = 2024, PL.TRAIN_YEAR, PL.TEST_YEAR
N_STATE, N_PT = 288, PL.N_PT
RAW_COLS = ['game_pk', 'game_date', 'at_bat_number', 'pitch_number', 'pitcher', 'batter', 'inning', 'inning_topbot',
            'outs_when_up', 'on_1b', 'on_2b', 'on_3b', 'balls', 'strikes', 'bat_score', 'post_bat_score', 'fld_score',
            'post_fld_score', 'events', 'description', 'pitch_type', 'delta_run_exp', 'delta_pitcher_run_exp']
NOT_PA_END = {'truncated_pa'}      # 타석이 타자 결과 없이 끝남 (주루사로 이닝 종료 등)


# ---------------------------------------------------------------------------
# 원자료 · 상태
# ---------------------------------------------------------------------------
def state_index(balls, strikes, outs, runners):
    return ((np.asarray(balls) * 3 + np.asarray(strikes)) * 3 + np.asarray(outs)) * 8 + np.asarray(runners)


def decode_state(s):
    s = np.asarray(s)
    return s // 72, (s // 24) % 3, (s // 8) % 3, s % 8


def load_raw(year):
    """정규시즌 원자료 -> 상태 · 반이닝 잔여 득점 · 다음 투구 연결 (한 시즌). 캐시 parquet"""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f'raw_{year}.parquet')
    if os.path.exists(f):
        r = pd.read_parquet(f)
    else:
        r = sp.load_regular_season(PL.PKL[year], year=year)[RAW_COLS].copy()
        r = r.sort_values(['game_pk', 'at_bat_number', 'pitch_number'], kind='mergesort').reset_index(drop=True)
        r['runners'] = r['on_1b'].notna() * 1 + r['on_2b'].notna() * 2 + r['on_3b'].notna() * 4
        r = r.drop(columns=['on_1b', 'on_2b', 'on_3b'])
        for c in ('balls', 'strikes', 'outs_when_up', 'inning', 'bat_score', 'post_bat_score', 'fld_score', 'post_fld_score'):
            r[c] = r[c].astype(int)
        r['bad_count'] = (r['balls'] > 3) | (r['strikes'] > 2) | (r['outs_when_up'] > 2)
        r['s'] = state_index(r['balls'].clip(0, 3), r['strikes'].clip(0, 2), r['outs_when_up'].clip(0, 2), r['runners'])
        # 반이닝
        hk = r['game_pk'].astype(np.int64) * 100 + r['inning'] * 2 + (r['inning_topbot'] == 'Bot')
        r['half'] = pd.factorize(hk)[0]
        g = r.groupby('half')
        r['half_final'] = g['post_bat_score'].transform('max')
        r['runs_to_end'] = r['half_final'] - r['bat_score']
        # 반이닝 완결 여부 : 경기의 마지막 반이닝이 (a) 9회 전 (단축 경기) 또는 (b) 말 공격 끝내기 (끝날 때 공격팀 리드) 이면 미완결
        last_half = r.groupby('game_pk')['half'].transform('max') == r['half']
        end_lead = g['post_bat_score'].transform('last') > g['post_fld_score'].transform('last')
        r['half_complete'] = ~(last_half & ((r['inning'] < 9) | ((r['inning_topbot'] == 'Bot') & end_lead)))
        # 같은 반이닝의 다음 투구 (없으면 −1)
        nxt = np.arange(1, len(r) + 1)
        nxt[-1] = -1
        same = np.r_[r['half'].to_numpy()[1:] == r['half'].to_numpy()[:-1], False]
        r['next_row'] = np.where(same, nxt, -1)
        nb = r['bat_score'].to_numpy()[np.clip(r['next_row'], 0, None)]
        r['d'] = np.where(same, nb, r['post_bat_score']) - r['bat_score']      # 전이 구간 실제 득점
        r['s_next'] = np.where(same, r['s'].to_numpy()[np.clip(r['next_row'], 0, None)], -1)    # −1 = 반이닝 종료
        r.to_parquet(f, index=False)
    return r


# ---------------------------------------------------------------------------
# RE288
# ---------------------------------------------------------------------------
def re_cells(raw):
    """완결 반이닝의 상태별 잔여 득점 (n, 합, 제곱합)"""
    x = raw[raw['half_complete'] & ~raw['bad_count']]
    s, y = x['s'].to_numpy(), x['runs_to_end'].to_numpy(float)
    n = np.bincount(s, minlength=N_STATE).astype(float)
    sm = np.bincount(s, y, minlength=N_STATE)
    sq = np.bincount(s, y * y, minlength=N_STATE)
    return n, sm, sq


def fit_re(n, sm, kappa):
    """RE288 : (n ȳ + κ m) / (n + κ). m = base-out RE24 + 카운트 효과 (가법, 부분 풀링)"""
    b, st, o, B = decode_state(np.arange(N_STATE))
    bo = o * 8 + B
    cnt = b * 3 + st
    n24 = np.bincount(bo, n, 24); re24 = np.bincount(bo, sm, 24) / np.maximum(n24, 1)
    resid = sm - n * re24[bo]                                   # 칸별 (y − RE24) 합
    ceff = np.bincount(cnt, resid, 12) / np.maximum(np.bincount(cnt, n, 12), 1)
    m = np.clip(re24[bo] + ceff[cnt], 0, None)
    ybar = sm / np.maximum(n, 1)
    re = (n * ybar + kappa * m) / (n + kappa) if kappa > 0 else np.where(n > 0, ybar, m)
    return re, m


def load_re():
    f = os.path.join(CACHE, 're288.csv')
    if not os.path.exists(f):
        raise FileNotFoundError('RE288 없음 : 먼저 experiments/pitch_rl_p0_reward.py 를 실행')
    return pd.read_csv(f)['re'].to_numpy()


# ---------------------------------------------------------------------------
# 보상 (제안서 10.2 의 단일 타석 계약 + 배치 버전)
# ---------------------------------------------------------------------------
def pa_rewards(pre_re, post_re, runs):
    pre_re, post_re, runs = (np.asarray(x, dtype=np.float64) for x in (pre_re, post_re, runs))
    if not (pre_re.ndim == 1 and pre_re.shape == post_re.shape == runs.shape and pre_re.size > 0):
        raise ValueError('invalid PA array shape')
    if not np.isfinite(np.stack((pre_re, post_re, runs))).all():
        raise ValueError('non-finite value')
    if (runs < 0).any() or (runs != np.floor(runs)).any():
        raise ValueError('invalid runs scored')
    if (pre_re < 0).any() or (post_re < 0).any():
        raise ValueError('negative expectancy')
    if not np.allclose(post_re[:-1], pre_re[1:], atol=1e-8, rtol=0):
        raise ValueError('unreconciled state transition')
    rewards = pre_re - post_re - runs
    returns = np.cumsum(rewards[::-1], dtype=np.float64)[::-1].copy()
    if not np.isclose(returns[0], pre_re[0] - post_re[-1] - runs.sum(), atol=1e-6, rtol=0):
        raise AssertionError('telescoping failure')
    return rewards, returns


def batch_returns(r, ep):
    """ep(정렬된 episode id) 안에서 γ=1 역누적 return : G_t = Σ_{k≥t, 같은 episode} r_k"""
    r = np.asarray(r, float); ep = np.asarray(ep)
    c = np.r_[np.cumsum(r[::-1])[::-1], 0.0]           # c[i] = Σ_{j≥i} r_j
    last = np.r_[ep[1:] != ep[:-1], True]
    end_idx = np.flip(np.minimum.accumulate(np.flip(np.where(last, np.arange(len(r)), len(r)))))
    return c[:-1] - c[end_idx + 1]


# ---------------------------------------------------------------------------
# episode 표 : 토큰 표 + 원자료 상태 · 보상 + 품질 플래그
# ---------------------------------------------------------------------------
def build_episodes(year, re, smoke=False, with_audit=False):
    tok = PL.load_tokens(year, smoke)
    raw = load_raw(year)
    if smoke:     # 토큰 표의 smoke 경기 표본과 같은 경기
        raw = raw[raw['game_pk'].isin(tok['game_pk'].unique())].reset_index(drop=True)
    re_ = np.asarray(re, float)
    raw['re'] = re_[raw['s']]
    raw['re_next'] = np.where(raw['s_next'] >= 0, re_[np.clip(raw['s_next'], 0, None)], 0.0)
    raw['r'] = raw['re'] - raw['re_next'] - raw['d']
    key = ['game_pk', 'at_bat_number']
    g = raw.groupby(key, sort=False)
    n_p = g['pitch_number'].transform('size')
    raw['f_dup_or_gap'] = (g['pitch_number'].transform('max') != n_p) | (g['pitch_number'].transform('min') != 1) | \
        raw.duplicated(key + ['pitch_number'], keep=False)
    last_ev = g['events'].transform('last')
    raw['f_incomplete'] = last_ev.isna() | last_ev.isin(NOT_PA_END)
    raw['f_pitcher_change'] = g['pitcher'].transform('nunique') > 1
    raw['f_half_incomplete'] = ~raw['half_complete']
    raw['f_bad_count'] = g['bad_count'].transform('max').astype(bool)
    # 토큰 표에 없는 투구 (구종 없음 : 자동 볼·스트라이크, 고의4구, PO/UN) 가 있는 타석
    tk = tok[key + ['pitch_number']].assign(_tok=True)
    raw = raw.merge(tk, on=key + ['pitch_number'], how='left')
    raw['_tok'] = raw['_tok'].fillna(False).astype(bool)
    raw['f_untokenized'] = ~raw.groupby(key, sort=False)['_tok'].transform('min').astype(bool)
    # 투구 사이 주자 · 아웃 변화 (비투구 이벤트, 제외하지 않고 표시)
    same_pa = np.r_[(raw['at_bat_number'].to_numpy()[1:] == raw['at_bat_number'].to_numpy()[:-1]) &
                    (raw['game_pk'].to_numpy()[1:] == raw['game_pk'].to_numpy()[:-1]), False]
    nxt = np.clip(np.arange(1, len(raw) + 1), 0, len(raw) - 1)
    chg = (raw['runners'].to_numpy()[nxt] != raw['runners'].to_numpy()) | (raw['outs_when_up'].to_numpy()[nxt] != raw['outs_when_up'].to_numpy()) | \
        (raw['bat_score'].to_numpy()[nxt] != raw['post_bat_score'].to_numpy())
    raw['f_runner_event'] = raw.assign(_c=same_pa & chg).groupby(key, sort=False)['_c'].transform('max').astype(bool)
    FL = ['f_dup_or_gap', 'f_incomplete', 'f_pitcher_change', 'f_half_incomplete', 'f_bad_count', 'f_untokenized']
    raw['excluded'] = raw[FL].any(axis=1)
    pa = raw.groupby(key, sort=False)[FL + ['f_runner_event', 'excluded']].first()
    audit = pd.DataFrame({'사유': FL + ['f_runner_event', 'excluded'],
                          '타석': [int(pa[c].sum()) for c in FL + ['f_runner_event', 'excluded']],
                          '비율': [pa[c].mean() for c in FL + ['f_runner_event', 'excluded']]})
    audit.loc[len(audit)] = ['전체 타석', len(pa), 1.0]
    keep = raw[~raw['excluded']].drop(columns=['_tok'])
    cols = key + ['pitch_number', 's', 's_next', 're', 're_next', 'd', 'r', 'runs_to_end', 'outs_when_up', 'runners',
                  'inning', 'inning_topbot', 'bat_score', 'delta_run_exp', 'f_runner_event']
    ep = tok.merge(keep[cols].rename(columns={'delta_run_exp': 'dre'}), on=key + ['pitch_number'], how='inner')
    ep = ep.sort_values(['pa', 'pitch_number']).reset_index(drop=True)
    ep['done'] = np.r_[ep['pa'].to_numpy()[1:] != ep['pa'].to_numpy()[:-1], True]
    ep['G'] = batch_returns(ep['r'].to_numpy(), ep['pa'].to_numpy())
    ep['ep'] = pd.factorize(ep['pa'])[0]
    if with_audit:
        return ep, audit, raw
    return ep


def load_episodes(year, smoke=False):
    f = os.path.join(CACHE, f'episodes_{year}{"_smoke" if smoke else ""}.parquet')
    if not os.path.exists(f):
        raise FileNotFoundError(f'{f} 없음 : 먼저 pitch_rl_p0_reward.py 실행')
    return pd.read_parquet(f)


# ---------------------------------------------------------------------------
# 장치 (experiments/chin_v2.py 와 같은 규칙)
# ---------------------------------------------------------------------------
def pick_device(pref='auto', threads=None, log=print):
    """pref : auto | cuda | mps | cpu. auto 는 CUDA → MPS → CPU 순서. 지정한 장치를 쓸 수 없으면 오류. TF32 끔"""
    if threads:
        torch.set_num_threads(threads)
    has_mps = getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()
    if pref == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError(f'--device cuda 지정했지만 CUDA 를 쓸 수 없음 (torch {torch.__version__}, CUDA 빌드 {torch.version.cuda})')
    if pref == 'mps' and not has_mps:
        raise RuntimeError('--device mps 지정했지만 MPS 를 쓸 수 없음')
    if pref in ('auto', 'cuda') and torch.cuda.is_available():
        dev = torch.device('cuda')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info()
        info = {'device': 'cuda', 'name': torch.cuda.get_device_name(0), 'mem_total_gb': round(total / 2 ** 30, 2),
                'mem_free_gb': round(free / 2 ** 30, 2), 'torch': torch.__version__, 'cuda': torch.version.cuda}
    elif pref in ('auto', 'mps') and has_mps:
        dev = torch.device('mps')
        info = {'device': 'mps', 'name': 'Apple MPS', 'torch': torch.__version__}
    else:
        dev = torch.device('cpu')
        info = {'device': 'cpu', 'name': 'CPU', 'threads': torch.get_num_threads(), 'torch': torch.__version__}
    log('장치', info)
    return dev, info


def sync(dev):
    if dev.type == 'cuda':
        torch.cuda.synchronize()


def peak_mem_gb(dev):
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if dev.type == 'cuda' else float('nan')


# PL 의 부트스트랩 · 저자 식별 재사용
boot_mean, boot_stat, ci, fmt_ci = PL.boot_mean, PL.boot_stat, PL.ci, PL.fmt_ci
holdout_mask, doc_meta, authorship_ranks, PT_GROUPS = PL.holdout_mask, PL.doc_meta, PL.authorship_ranks, PL.PT_GROUPS


class Logger:
    def __init__(self, out):
        import time
        os.makedirs(out, exist_ok=True)
        self.t0, self.f, self.time = time.time(), open(os.path.join(out, 'log.txt'), 'w', encoding='utf-8'), time

    def __call__(self, *a):
        s = f'[{self.time.time() - self.t0:7.0f}s] ' + ' '.join(str(x) for x in a)
        print(s, flush=True); self.f.write(s + '\n'); self.f.flush()
