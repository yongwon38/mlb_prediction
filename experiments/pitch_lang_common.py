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

# 어휘 · 토큰화는 루트 모듈 pitch_lang.py (운영 export 와 공통)
from pitch_lang import *  # noqa: F401,F403
from pitch_lang import _bin, _in_zone  # noqa: F401


def build_tokens(year):
    """정규시즌 1개 시즌 -> 투구 1행 토큰 테이블 (직전 시즌이 있으면 타자 성향 포함)"""
    raw = sp.load_regular_season(PKL[year], year=year)
    prev = sp.load_regular_season(PKL[year - 1], year=year - 1) if year - 1 in PKL else None
    return tokenize(raw, prev)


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
