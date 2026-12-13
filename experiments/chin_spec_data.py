"""
CHIN 사양 충실 재실행 데이터 : 창(window) 정의 · fold-local 전처리 · fold-local 목표 y3 · LightGBM 교사 (실험용)

창 [I-01] : 2025 개발 기간 (tr+es 표본) 을 날짜순 6 블록으로 나누고 outer fold = 블록 4 · 5 · 6 (앞 블록 전부로 학습).
           학습 구간 안에서 날짜순 앞 90% = 적합, 뒤 10% = 조기 종료 (es). 적합 구간을 날짜순 5 블록으로 나눠 inner forward.
           final = 기존 분할 (tr 적합 · es 조기 종료 · va 평가). e13 = 2024 전체 + 2025 tr 적합 · es · va.
fold-local [V3-03 · V3-57] : 아래를 학습 구간 (적합 + es) 만으로 다시 만든다
  - 투수별 주 패스트볼 기준 (velo_diff · hb_diff · ivb_diff) : 학습 구간 투구로만. 학습 구간에 없던 투수는 결측
    (캐시 특성은 시즌 전체 투구 기준이라 검증 기간 투구가 기준에 섞인다)
  - HAVAA 계수 (vaa ~ plate_z, 구종별) : 학습 구간 투구로만
  - 표준화 (hof_net.Prep) : 적합 구간 표본으로만
  - y3 : 1단계 RF · Gamma→Beta 보정기를 학습 구간 인플레이 타구로만. 학습 행은 5-fold 교차 적합 (OOF), 평가 행은 전체 RF
  - 2024 · 2026 (안정성 · 다음 시즌 지표용) 은 그 시즌 투구 기준 패스트볼 (캐시와 같음) + 이 창의 HAVAA 계수
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch

import chin_v2 as cv
import hof_net as hn
import stuff_model as sm
import stuff_pipeline as sp

CACHE = os.path.join('outputs', 'vaa_exp', 'cache')
OUTD = os.path.join('outputs', 'chin_spec')
DCACHE = os.path.join(OUTD, 'cache')
os.makedirs(DCACHE, exist_ok=True)
RAW = {2024: 'games_24.pkl', 2025: 'games_25_final.pkl', 2026: 'games_26.pkl'}

_v4 = None


def v4():
    global _v4
    if _v4 is None:
        _v4 = sm.load_model(os.path.join('models', 'v4'))
    return _v4


FEATS = ['release_speed', 'pfx_x', 'pfx_z', 'release_pos_x', 'release_pos_z', 'release_extension', 'release_spin_rate', 'spin_axis',
         'arm_angle', 'velo_diff', 'hb_diff', 'ivb_diff', 'p_throws', 'vaa_aa']
NUM = [f for f in FEATS if f not in sp.STUFF_CAT_FEATURES]
CAT = [c for c in sp.STUFF_CAT_FEATURES if c in FEATS]
BASE_COLS = ['release_speed', 'pfx_x', 'pfx_z', 'release_pos_x', 'release_pos_z', 'release_extension', 'release_spin_rate', 'spin_axis',
             'arm_angle', 'p_throws', 'vaa', 'plate_z', 'pitch_type', 'pitcher', 'game_date', 'description', 'type', 'events',
             'estimated_woba_using_speedangle', 'waste', 'plate_z_norm', 'zone', 'plate_x', 'velo_diff', 'hb_diff', 'ivb_diff']
KINDS = [cv.CIRC if f == 'spin_axis' else cv.SPLINE for f in NUM] + [cv.CAT] * len(CAT)
CIRC_IDX = NUM.index('spin_axis')
CAT_IDX = set(range(len(NUM), len(NUM) + len(CAT)))
SWING_DESC = ['swinging_strike', 'swinging_strike_blocked', 'foul', 'foul_tip', 'hit_into_play', 'foul_bunt', 'missed_bunt', 'bunt_foul_tip']


def load_frames(smoke=False, seed=42):
    """캐시 프레임 (2024 · 2025 · 2026). 2025 는 캐시 y3 · split 포함 (E10 재현 · 표본 정의용). key = 연도 × 10⁷ + 원본 index"""
    fr = {}
    for y in (2024, 2025, 2026):
        cols = BASE_COLS + (['y3', 'split'] if y == 2025 else [])
        d = pd.read_parquet(os.path.join(CACHE, f'frame_{y}.parquet'), columns=cols)
        d['year'] = y
        d['key'] = y * 10_000_000 + d.index.to_numpy()
        d['swing'] = d['description'].isin(SWING_DESC)
        d['whiff'] = d['description'].isin(sp.WHIFF_DESC)
        d['pt'] = d['pitch_type'].astype(str)
        fr[y] = d
    if smoke:
        g = np.random.default_rng(seed)
        keep_p = {y: set(g.choice(d['pitcher'].dropna().unique(), max(60, int(0.12 * d['pitcher'].nunique())), replace=False).tolist())
                  for y, d in fr.items()}
        fr = {y: d[d['pitcher'].isin(keep_p[y])] for y, d in fr.items()}
    return fr


# ---------------------------------------------------------------------------
# 1단계 타구 표 (원본 pkl → 인플레이 타구 특성 · 클래스, 표본 정의). 연도별 1회 캐시
# ---------------------------------------------------------------------------
def hit_table(year, frame_index=None, log=print):
    path = os.path.join(DCACHE, f'hit_{year}.parquet')
    if os.path.exists(path):
        return pd.read_parquet(path)
    t0 = time.time()
    raw = sp.load_regular_season(RAW[year], year=year)
    X1, y1 = sp.build_hit_dataset(raw)
    samp = sp.stuff_sample_mask(raw, include_looking_k=False)
    ip = samp & sp.inplay_mask(raw)
    h = pd.DataFrame(index=raw.index)
    h['sample'] = samp.to_numpy()
    h['inplay'] = ip.to_numpy()
    h['has_hit'] = False
    h.loc[X1.index, 'has_hit'] = True
    for c in sp.HIT_FEATURES:
        h[c] = np.nan
        h.loc[X1.index, c] = X1[c].to_numpy()
    h['hit_class'] = -1
    h.loc[X1.index, 'hit_class'] = y1.to_numpy()
    h['game_date'] = raw['game_date'].to_numpy()
    h['pitcher'] = raw['pitcher'].to_numpy()
    h.to_parquet(path)
    log(f'1단계 타구 표 {year} : {len(h):,} 투구, 인플레이 {int(h["inplay"].sum()):,} ({time.time() - t0:.0f}s)')
    return h


def check_alignment(fr, hits):
    """캐시 프레임 index = 원본 index 인지 (날짜 · 투수 일치)"""
    out = {}
    for y, h in hits.items():
        d = fr[y]
        hh = h.reindex(d.index)
        ok = (hh['game_date'].to_numpy() == d['game_date'].to_numpy()) &             (hh['pitcher'].to_numpy('float64', na_value=np.nan) == d['pitcher'].to_numpy('float64', na_value=np.nan))
        out[y] = float(ok.mean())
        assert out[y] > 0.9999, f'{y} 캐시–원본 index 불일치 ({out[y]:.5f})'
    return out


def make_y3(hits, train_keys, eval_keys, seed=42, n_trees=300, n_jobs=-1, log=print):
    """창별 y3 [V3-03]. hits : key 로 index 된 1단계 타구 표 (여러 연도 결합 가능). 반환 Series (index = key, 표본 밖 NaN)"""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    rf_par = joblib.load(os.path.join('models', 'stage1_hit_rf.joblib')).get_params()
    new_rf = lambda: RandomForestClassifier(n_estimators=n_trees, n_jobs=n_jobs, random_state=seed, max_depth=rf_par['max_depth'],
                                            min_samples_leaf=rf_par['min_samples_leaf'])
    h_tr, h_ev = hits.loc[np.sort(train_keys)], hits.loc[np.sort(eval_keys)]
    fit_rows = h_tr[h_tr['inplay'] & h_tr['has_hit']]
    ev_rows = h_ev[h_ev['inplay'] & h_ev['has_hit']]
    Xf, yf = fit_rows[sp.HIT_FEATURES], fit_rows['hit_class'].astype(int)
    t0 = time.time()
    P_tr = cross_val_predict(new_rf(), Xf, yf, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method='predict_proba')
    full = new_rf().fit(Xf, yf)
    P_ev = full.predict_proba(ev_rows[sp.HIT_FEATURES]) if len(ev_rows) else np.zeros((0, 4))
    E_tr, E_ev = sp.expected_value(P_tr), sp.expected_value(P_ev)
    cal = sp.GammaBetaCalibrator().fit(E_tr)
    y = pd.Series(np.nan, index=np.concatenate([h_tr.index, h_ev.index]))
    hh = pd.concat([h_tr, h_ev])
    y[hh['sample'].to_numpy()] = 0.0
    y.loc[fit_rows.index] = cal.transform(E_tr)
    if len(ev_rows):
        y.loc[ev_rows.index] = cal.transform(E_ev)
    bad = hh['inplay'] & ~hh['has_hit']
    y[bad.to_numpy()] = np.nan
    log(f'  y3 (창) RF 학습 타구 {len(fit_rows):,} · 평가 타구 {len(ev_rows):,} ({time.time() - t0:.0f}s) {cal}')
    return y


# ---------------------------------------------------------------------------
# fold-local 특성
# ---------------------------------------------------------------------------
class FoldFeatures:
    """학습 구간 투구로 주 패스트볼 기준 · HAVAA 계수를 적합. transform 은 FEATS 프레임 (p_throws 범주 유지)"""

    def __init__(self, train_all, own_season_years=()):
        self.ref = self._fb_ref(train_all)
        self.coef, self.default = sm.fit_group_coef(train_all.reset_index(drop=True), 'vaa', ['plate_z'], ['pitch_type'])   # E13 : 시즌 간 index 중복
        self.own = set(own_season_years)

    @staticmethod
    def _fb_ref(d):
        """연도 × 투수 별 주 패스트볼 (FF/SI/FC 중 최다, 없으면 최다 구종) 평균 구속 · 수평 · 수직 무브먼트 (stuff_pipeline.add_stuff_features 와 같은 규칙)"""
        c = d.groupby(['year', 'pitcher', 'pt'], observed=True).size().rename('n').reset_index()
        c['is_fb'] = c['pt'].isin(sp.FASTBALLS)
        c = c.sort_values(['year', 'pitcher', 'is_fb', 'n'], ascending=[True, True, False, False])
        prim = c.drop_duplicates(['year', 'pitcher'])[['year', 'pitcher', 'pt']]
        m = d.merge(prim, on=['year', 'pitcher', 'pt'])
        return m.groupby(['year', 'pitcher'])[['release_speed', 'pfx_x', 'pfx_z']].mean().astype('float64')

    def transform(self, d):
        out = d[[f for f in FEATS if f in d.columns and f not in ('velo_diff', 'hb_diff', 'ivb_diff', 'vaa_aa')]].copy()
        yrs = d['year'].to_numpy()
        own = np.isin(yrs, list(self.own))
        idx = pd.MultiIndex.from_arrays([d['year'].to_numpy(), d['pitcher'].to_numpy()])
        ref = self.ref.reindex(idx).to_numpy()
        for j, (col, src) in enumerate((('velo_diff', 'release_speed'), ('hb_diff', 'pfx_x'), ('ivb_diff', 'pfx_z'))):
            v = d[src].to_numpy('float64', na_value=np.nan) - ref[:, j]
            if own.any():                                             # 학습 밖 시즌 : 그 시즌 투구 기준 (캐시 값)
                v[own] = d[col].to_numpy('float64', na_value=np.nan)[own]
            out[col] = v
        out['vaa_aa'] = sm._group_resid(d, d['vaa'].to_numpy('float64', na_value=np.nan), [d['plate_z'].to_numpy('float64', na_value=np.nan)],
                                        ['pitch_type'], self.coef, self.default)
        return out[FEATS]


def date_blocks(dates, n, weights=None):
    """날짜순 n 블록 (같은 날은 같은 블록). weights = 행 가중 (표본 행 수). 반환 블록 번호 0..n-1"""
    dd = pd.Series(np.asarray(dates)).dt.normalize()
    u, inv = np.unique(dd.to_numpy(), return_inverse=True)
    cnt = np.bincount(inv, weights=weights, minlength=len(u))
    cs = np.cumsum(cnt) / cnt.sum()
    blk_u = np.minimum((cs - cnt / cnt.sum() / 2) * n, n - 1e-9).astype(int)
    return blk_u[inv], u, blk_u


class Window:
    """하나의 학습·평가 창. fit / es / eval 표본 (y3 fold-local), es · eval 전체 투구 (그룹 ρ 용), inner forward 블록, 텐서"""

    def __init__(self, name, fr, hits, fit_mask, es_mask, eval_mask, inner_k=5, seed=42, log=print, smoke=False, own_years=()):
        """*_mask : {연도: bool 배열 (fr[연도] 행 기준)} — 그 구간의 모든 투구"""
        t0 = time.time()
        self.name = name
        cat = lambda masks: pd.concat([fr[y][m] for y, m in masks.items() if m.any()])
        self.all_fit, self.all_es, self.all_eval = cat(fit_mask), cat(es_mask), cat(eval_mask)
        train_all = pd.concat([self.all_fit, self.all_es])
        self.cutoff = train_all['game_date'].max()
        assert self.all_eval.empty or self.all_eval['game_date'].min() > self.cutoff, '평가 구간이 학습 구간보다 앞섬'
        # 목표 y3 (창별)
        hk = pd.concat([h.set_index(y * 10_000_000 + h.index.to_numpy()) for y, h in hits.items()])
        ypath = os.path.join(DCACHE, f'y3_{name}{"_smoke" if smoke else ""}.parquet')
        if os.path.exists(ypath):
            y3 = pd.read_parquet(ypath)['y3']
        else:
            # RF 학습 행 = 원본 투구 중 학습 구간 날짜 (원 레시피와 같이 제외 구종 행도 포함)
            tk = []
            for y in sorted(train_all['year'].unique()):
                dy = train_all[train_all['year'] == y]['game_date']
                h = hits[y]
                sel = (h['game_date'] >= dy.min()) & (h['game_date'] <= dy.max())
                tk.append(y * 10_000_000 + h.index[sel.to_numpy()].to_numpy())
            y3 = make_y3(hk, np.concatenate(tk), self.all_eval['key'].to_numpy(), seed=seed, log=log)
            y3.to_frame('y3').to_parquet(ypath)
        for d in (self.all_fit, self.all_es, self.all_eval):
            d['y'] = y3.reindex(d['key'].to_numpy()).to_numpy()
        self.fit = self.all_fit[self.all_fit['y'].notna()]
        self.es = self.all_es[self.all_es['y'].notna()]
        self.eval = self.all_eval[self.all_eval['y'].notna()]
        for nm, d in (('fit', self.fit), ('es', self.es), ('eval', self.eval)):
            assert d.empty or ((d['y'] >= 0) & (d['y'] < 1)).all(), f'{name} {nm} y3 범위 밖 (ZIB 전제 위반) [V3-23]'
        # 전처리
        self.ff = FoldFeatures(train_all, own_season_years=())
        self.prep = hn.Prep(self.ff.transform(self.fit), NUM, CAT)
        self.cms = {CIRC_IDX: (float(self.prep.mean['spin_axis']), float(self.prep.std['spin_axis']))}
        self.own_years = own_years
        # inner forward 블록 (적합 구간 표본, 날짜순 inner_k 블록. 블록 0 = warm-up) [V3-08 · V3-32]
        self.inner, u_, bu_ = date_blocks(self.fit['game_date'], inner_k)
        self.inner_day = pd.Series(bu_, index=pd.DatetimeIndex(u_))
        self.fr_hits = (fr, hits, seed, smoke)
        self.inner_k = inner_k
        self.y_mean, self.y_std = float(self.fit['y'].mean()), float(self.fit['y'].std())
        self.tensors = {}
        log(f'[창 {name}] 적합 {len(self.fit):,} · es {len(self.es):,} · 평가 {len(self.eval):,} (전체 투구 es {len(self.all_es):,} · 평가 {len(self.all_eval):,}) '
            f'| 적합 {self.fit["game_date"].min().date()}~{self.fit["game_date"].max().date()} · es ~{self.es["game_date"].max().date()} '
            + (f'· 평가 {self.eval["game_date"].min().date()}~{self.eval["game_date"].max().date()}' if len(self.eval) else '')
            + f' ({time.time() - t0:.0f}s)')

    def features(self, d):
        """FEATS 프레임. 학습 밖 시즌 (own_years) 은 그 시즌 기준 패스트볼 (캐시 값)"""
        ff = self.ff
        if self.own_years:
            ff.own = set(self.own_years)
        out = ff.transform(d)
        ff.own = set()
        return out

    def xm(self, d):
        return cv.to_xm(*self.prep(self.features(d)))

    def np_nan(self, d):
        X, M = self.xm(d)
        a = X.numpy().astype('float64').copy()
        a[M.numpy() > 0.5] = np.nan
        return a

    def get(self, part, dev=None):
        """part ∈ fit · es · eval · all_es · all_eval → (X, M, y 또는 None) CPU 캐시, dev 가 있으면 옮긴다"""
        if part not in self.tensors:
            d = getattr(self, part)
            X, M = self.xm(d)
            y = torch.tensor(d['y'].to_numpy(np.float32)) if 'y' in d and d['y'].notna().all() else None
            self.tensors[part] = (X, M, y)
        X, M, y = self.tensors[part]
        if dev is None:
            return X, M, y
        return X.to(dev), M.to(dev), (y.to(dev) if y is not None else None)

    def manifest(self):
        f = lambda d: {'rows': int(len(d)), 'from': str(d['game_date'].min().date()) if len(d) else None, 'to': str(d['game_date'].max().date()) if len(d) else None}
        return {'fit': f(self.fit), 'es': f(self.es), 'eval': f(self.eval), 'cutoff': str(self.cutoff.date()),
                'inner_blocks': [f(self.fit[self.inner == k]) for k in range(self.inner_k)], 'y_mean': self.y_mean, 'y_std': self.y_std,
                'prep_mean': self.prep.mean.round(6).to_dict(), 'havaa_groups': len(self.ff.coef)}


def make_windows(fr, hits, which, log=print, smoke=False, seed=42):
    """which : 'outer' (3개) · 'final' · 'e13'. 반환 dict name → Window"""
    d25 = fr[2025]
    dev25 = d25['split'].isin(['tr', 'es']).to_numpy()
    out = {}
    if 'outer' in which:
        samp = d25['y3'].notna().to_numpy() & dev25
        blk_dev, u, blk_u = date_blocks(d25.loc[dev25, 'game_date'], 6, weights=samp[dev25].astype(float))
        day_blk = pd.Series(blk_u, index=pd.DatetimeIndex(u))
        b25 = np.full(len(d25), -1)
        b25[dev25] = blk_dev
        for o in (3, 4, 5):                                        # 0 기반 블록 3·4·5 = 블록 4·5·6
            tr_m = dev25 & (b25 < o)
            tr_dates = np.sort(d25.loc[tr_m, 'game_date'].dt.normalize().unique())
            # 학습 구간 : 날짜순 앞 90% 적합 · 뒤 10% es (표본 행 기준)
            sw = d25.loc[tr_m].groupby(d25.loc[tr_m, 'game_date'].dt.normalize())['y3'].count().reindex(tr_dates).fillna(0).to_numpy()
            cs = np.cumsum(sw) / sw.sum()
            es_start = tr_dates[np.searchsorted(cs, 0.9)]
            dn = d25['game_date'].dt.normalize()
            fit_m = tr_m & (dn < es_start).to_numpy()
            es_m = tr_m & (dn >= es_start).to_numpy()
            ev_m = dev25 & (b25 == o)
            z = {2024: np.zeros(len(fr[2024]), bool), 2026: np.zeros(len(fr[2026]), bool)}
            out[f'outer{o + 1}'] = Window(f'outer{o + 1}', fr, hits, {2025: fit_m, **z}, {2025: es_m}, {2025: ev_m}, seed=seed, log=log, smoke=smoke,
                                          own_years=(2024, 2026))
    if 'final' in which:
        sp_ = d25['split'].to_numpy()
        out['final'] = Window('final', fr, hits, {2025: sp_ == 'tr'}, {2025: sp_ == 'es'}, {2025: sp_ == 'va'}, seed=seed, log=log, smoke=smoke,
                              own_years=(2024, 2026))
    if 'e13' in which:
        sp_ = d25['split'].to_numpy()
        out['e13'] = Window('e13', fr, hits, {2024: np.ones(len(fr[2024]), bool), 2025: sp_ == 'tr'}, {2025: sp_ == 'es'}, {2025: sp_ == 'va'},
                            seed=seed, log=log, smoke=smoke, own_years=(2026,))
    return out


# ---------------------------------------------------------------------------
# LightGBM (비교군 · 교사) : v4 하이퍼파라미터, CHIN 과 같은 입력 표현 (z 단위, 결측 NaN, 투구손 0/1 범주)
# ---------------------------------------------------------------------------
def lgbm_params(threads=8):
    p = {k: v for k, v in v4().lgbm.get_params().items() if k not in ('objective', 'class_weight', 'importance_type')}
    p['n_jobs'] = threads
    return p


class LGBMMSE:
    def __init__(self, threads=8):
        self.p = lgbm_params(threads)

    def fit(self, Xnp, y):
        import lightgbm as lgb
        self.m = lgb.LGBMRegressor(**self.p).fit(Xnp, y, categorical_feature=sorted(CAT_IDX))
        return self

    def predict(self, Xnp):
        return self.m.predict(Xnp)


class LGBMTwoPart:
    """E[y] = (1 − P(y=0)) · E[y | y>0] (분류 + 양수 회귀) [V3-24]"""

    def __init__(self, threads=8):
        self.p = lgbm_params(threads)

    def fit(self, Xnp, y):
        import lightgbm as lgb
        self.clf = lgb.LGBMClassifier(**self.p).fit(Xnp, (y == 0).astype(int), categorical_feature=sorted(CAT_IDX))
        pos = y > 0
        self.reg = lgb.LGBMRegressor(**self.p).fit(Xnp[pos], y[pos], categorical_feature=sorted(CAT_IDX))
        return self

    def parts(self, Xnp):
        pi = self.clf.predict_proba(Xnp)[:, 1]
        mu = np.clip(self.reg.predict(Xnp), 1e-4, 1 - 1e-4)
        return pi, mu

    def predict(self, Xnp):
        pi, mu = self.parts(Xnp)
        return (1 - pi) * mu


def forward_teachers(win, threads=8, log=print):
    """inner forward 블록별 LightGBM 교사 (MSE · two-part). 블록 k (≥1) 의 교사 = 블록 < k 로만 학습 [V3-32].
    반환 : qT (원점수 = −E[y]), piT, muT, mask (warm-up 블록 0 = 0), teachers (k → (mse, twopart)), cutoff 기록"""
    Xnp = win.np_nan(win.fit)
    y = win.fit['y'].to_numpy()
    dates = win.fit['game_date'].to_numpy()
    n = len(y)
    qT, piT, muT, mask = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    teachers, cut = {}, {}
    t0 = time.time()
    for k in range(1, win.inner_k):
        tr, ev = win.inner < k, win.inner == k
        assert dates[tr].max() < dates[ev].min(), '교사 학습에 미래 블록이 섞임 [V3-70]'
        m1 = LGBMMSE(threads).fit(Xnp[tr], y[tr])
        m2 = LGBMTwoPart(threads).fit(Xnp[tr], y[tr])
        qT[ev] = -m1.predict(Xnp[ev])
        piT[ev], muT[ev] = m2.parts(Xnp[ev])
        mask[ev] = 1.0
        teachers[k] = (m1, m2)
        cut[k] = {'train_to': str(pd.Timestamp(dates[tr].max()).date()), 'pred_from': str(pd.Timestamp(dates[ev].min()).date())}
    log(f'  [{win.name}] forward LightGBM 교사 {win.inner_k - 1}개 ({time.time() - t0:.0f}s), warm-up 제외 {int((mask == 0).sum()):,}행')
    return {'qT': qT, 'piT': piT, 'muT': muT, 'mask': mask, 'teachers': teachers, 'cutoff': cut}


def rank_groups(win, part='fit', min_n=100, min_sw=20):
    """그룹 순위 손실 재료 [V3-25~29] : 학습 구간 투수×구종 (waste 제외, 투구 ≥ min_n · 스윙 ≥ min_sw). 라벨 = 그 구간 whiff (전체 스윙 분모)"""
    d = getattr(win, f'all_{part}') if part in ('fit', 'es') else part
    d = d[~d['waste'].fillna(False).to_numpy()]
    assert d['game_date'].max() <= win.cutoff, '검증기간 성적이 순위 라벨에 들어감 [V3-70]'
    g = d.groupby(['pitcher', 'pt'], observed=True).agg(n=('swing', 'size'), sw=('swing', 'sum'), wh=('whiff', 'sum'))
    g = g[(g['n'] >= min_n) & (g['sw'] >= min_sw)]
    key = pd.MultiIndex.from_arrays([d['pitcher'].to_numpy(), d['pt'].to_numpy()])
    code = pd.Series(np.arange(len(g)), index=g.index).reindex(key).to_numpy()
    ok = ~np.isnan(code)
    code = code[ok].astype(int)
    X, M = win.xm(d[ok])
    order = np.argsort(code, kind='stable')
    rows_g = np.split(order, np.cumsum(np.bincount(code, minlength=len(g)))[:-1])
    return {'X': X, 'M': M, 'rows_g': rows_g, 't_g': g.index.get_level_values('pt').to_numpy(), 'W': g['wh'].to_numpy(), 'N': g['sw'].to_numpy(),
            'pitchers': set(g.index.get_level_values('pitcher').tolist()), 'n_groups': int(len(g)), 'n_rows': int(ok.sum())}


def inner_window(win, k, log=print):
    """win 의 적합 구간 중 inner 블록 < k 로 학습 (날짜순 90% 적합 · 10% es), 블록 k 의 모든 투구를 평가로 하는 내부 창.
    전처리 · y3 를 이 내부 학습 구간으로 다시 적합 (미래 라벨 미사용) [V3-08 · V3-57 · V3-70]"""
    fr, hits, seed, smoke = win.fr_hits
    d = win.all_fit
    dn = d['game_date'].dt.normalize()
    blk = win.inner_day.reindex(dn).to_numpy()
    tr, ev = d[blk < k], d[blk == k]
    tdn = tr['game_date'].dt.normalize()
    dates = np.sort(tdn.unique())
    cnt = tr.groupby(tdn)['y'].count().reindex(dates).fillna(0).to_numpy()
    cs_ = np.cumsum(cnt) / max(cnt.sum(), 1)
    es_start = dates[min(np.searchsorted(cs_, 0.9), len(dates) - 1)]
    fit_keys = set(tr.loc[(tdn < es_start).to_numpy(), 'key'].tolist())
    es_keys = set(tr.loc[(tdn >= es_start).to_numpy(), 'key'].tolist())
    ev_keys = set(ev['key'].tolist())
    mk = lambda ks: {y: fr[y]['key'].isin(ks).to_numpy() for y in fr}
    w = Window(f'{win.name}_in{k}', fr, hits, mk(fit_keys), mk(es_keys), mk(ev_keys), seed=seed, log=log, smoke=smoke, own_years=())
    assert w.cutoff < ev['game_date'].min(), '내부 창 학습 구간에 평가 블록이 섞임 [V3-70]'
    return w
