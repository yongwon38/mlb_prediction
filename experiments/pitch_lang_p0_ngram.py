"""
Pitch Language Lab P0 — 빈도 · n-gram 기준선, 셋업 문법, 셋업 효과, 반응 뒤 다음 수 (시드 42 고정)

실행 : python experiments/pitch_lang_p0_ngram.py [--smoke]
과제 : 다음 공의 병합 구종(10종) · 이산 토큰(구종 × 존 × 구속 구간, 420종) 예측. 입력은 반응 t−1 까지 (누수 규칙)
  M0 리그 × 카운트 빈도
  M1 투수 × 카운트 빈도 (M0 쪽으로 수축)
  NG 리그 n-gram : 카운트 + 직전 구종 + 직전 반응 + 전전 구종 (계층 백오프)
  M2 투수 n-gram : M1 × (NG / M0) 를 기준 분포로 두고, 투수 × 카운트 × 직전 구종 빈도로 갱신
  수축 강도는 2025 마지막 2주 홀드아웃 로그손실로 고른 뒤, 2025 전체로 다시 세어 2026 에서 평가
출력 : outputs/pitch_lang/p0/ (metrics.csv · metrics_diff.csv · tuning.csv · setup_*.csv · after_resp*.csv · log.txt)
지표 CI : 투수 클러스터 부트스트랩 B=1000
"""
import _root  # noqa: F401
import argparse, os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy import sparse

import pitch_lang_common as C

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
SMOKE = ap.parse_args().smoke
B = 50 if SMOKE else 1000
OUT = os.path.join('outputs', 'pitch_lang', 'p0', 'smoke') if SMOKE else os.path.join('outputs', 'pitch_lang', 'p0')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8')


def log(*a):
    s = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


log('시작', 'smoke' if SMOKE else 'full')
tr_all = C.add_prev(C.load_tokens(C.TRAIN_YEAR, SMOKE))
te = C.add_prev(C.load_tokens(C.TEST_YEAR, SMOKE))
ho = C.holdout_mask(tr_all)
log(f'2025 {len(tr_all):,}구 (홀드아웃 {ho.sum():,}) | 2026 {len(te):,}구')

# 누수 점검 : 직전 정보는 같은 타석의 앞 투구에서만 온다
_chk = tr_all.iloc[:5000]
assert ((_chk['pt_m1'] == -1) == (_chk['pa'].shift(1) != _chk['pa'])).all()
assert ((_chk['resp_m1'] == _chk['resp'].shift(1)) | (_chk['resp_m1'] == -1)).all()


# ---------------------------------------------------------------------------
# 빈도 표
# ---------------------------------------------------------------------------
class Counts:
    """정수 문맥 키 -> 목표 클래스 빈도 (희소)"""

    def __init__(self, keys, y, V):
        self.index, inv = np.unique(keys, return_inverse=True)
        self.M = sparse.csr_matrix((np.ones(len(y)), (inv, y)), shape=(len(self.index), V))
        self.V = V

    def get(self, keys):
        pos = np.searchsorted(self.index, keys)
        pos = np.clip(pos, 0, len(self.index) - 1)
        hit = self.index[pos] == keys
        out = np.asarray(self.M[pos].todense(), float)
        out[~hit] = 0
        return out


def keyof(df, cols, sizes):
    k = np.zeros(len(df), np.int64)
    for c, s in zip(cols, sizes):
        k = k * s + (df[c].to_numpy().astype(np.int64) + 1)    # −1(없음) -> 0
    return k


def shrink(cnt, prior, a):
    return (cnt + a * prior) / (cnt.sum(1, keepdims=True) + a)


pid_all = {p: i for i, p in enumerate(pd.unique(pd.concat([tr_all['pitcher'], te['pitcher']])))}
for d in (tr_all, te):
    d['pid'] = d['pitcher'].map(pid_all).to_numpy()
NP = len(pid_all) + 1

CTX = {
    'L0': (['count'], [13]),
    'L1': (['count', 'pt_m1'], [13, 12]),
    'L2': (['count', 'pt_m1', 'resp_m1'], [13, 12, 12]),
    'L3': (['count', 'pt_m1', 'resp_m1', 'pt_m2'], [13, 12, 12, 12]),
    'P1': (['pid', 'count'], [NP, 13]),
    'P2': (['pid', 'count', 'pt_m1'], [NP, 13, 12]),
}


def fit(df, ycol, V):
    y = df[ycol].to_numpy()
    return {k: Counts(keyof(df, c, s), y, V) for k, (c, s) in CTX.items()}


def predict(T, df, ycol, V, a1, a2, b=20.0, chunk=40000):
    """모델별 (정답 확률, 정답 여부) 배열"""
    y = df[ycol].to_numpy()
    res = {m: (np.zeros(len(df)), np.zeros(len(df), bool)) for m in ('M0', 'M1', 'NG', 'M2')}
    for s in range(0, len(df), chunk):
        c = df.iloc[s:s + chunk]
        g = {k: T[k].get(keyof(c, *CTX[k])) for k in T}
        L0 = (g['L0'] + 0.5) / (g['L0'].sum(1, keepdims=True) + 0.5 * V)
        L1 = shrink(g['L1'], L0, b)
        L2 = shrink(g['L2'], L1, b)
        NG = shrink(g['L3'], L2, b)
        M1 = shrink(g['P1'], L0, a1)
        Q = M1 * NG / L0
        Q /= Q.sum(1, keepdims=True)
        M2 = shrink(g['P2'], Q, a2)
        yy = y[s:s + chunk]
        for m, P in (('M0', L0), ('M1', M1), ('NG', NG), ('M2', M2)):
            res[m][0][s:s + chunk] = P[np.arange(len(c)), yy]
            res[m][1][s:s + chunk] = P.argmax(1) == yy
    return res


GRID = [1, 5, 20, 80, 320, 1280]
B_GRID = [20, 100, 500, 2500, 10000]
summary, diffs, tuning = [], [], []
for task, ycol, V in (('구종', 'pt', C.N_PT), ('토큰', 'tok', C.VOCAB)):
    # 1) 홀드아웃 튜닝
    T = fit(tr_all[~ho], ycol, V)
    hv = tr_all[ho]
    best, best_ll = None, np.inf
    for bb in B_GRID:
        for a1 in GRID:
            for a2 in GRID:
                r = predict(T, hv, ycol, V, a1, a2, bb)
                ll = -np.log(np.clip(r['M2'][0], 1e-12, 1)).mean()
                lln = -np.log(np.clip(r['NG'][0], 1e-12, 1)).mean()
                ll1 = -np.log(np.clip(r['M1'][0], 1e-12, 1)).mean()
                tuning.append({'과제': task, 'b': bb, 'a1': a1, 'a2': a2, 'M1_logloss': ll1, 'NG_logloss': lln, 'M2_logloss': ll})
                if ll < best_ll:
                    best, best_ll = (a1, a2, bb), ll
    log(f'[{task}] 홀드아웃 최적 a1={best[0]} a2={best[1]} b={best[2]} (M2 로그손실 {best_ll:.4f})')
    # 2) 2025 전체로 다시 세어 2026 평가
    T = fit(tr_all, ycol, V)
    r = predict(T, te, ycol, V, *best)
    new = ~te['pitcher'].isin(set(tr_all['pitcher'])).to_numpy()
    groups = te['pitcher'].to_numpy()
    nll = {m: -np.log(np.clip(r[m][0], 1e-12, 1)) for m in r}
    for subset, mask in (('전체', np.ones(len(te), bool)), ('2025 기존 투수', ~new), ('2026 신규 투수', new)):
        if mask.sum() == 0:
            continue
        for m in r:
            bl = C.boot_mean(nll[m][mask], groups[mask], B)
            ba = C.boot_mean(r[m][1][mask].astype(float), groups[mask], B)
            summary.append({'과제': task, '표본': subset, '모델': m, 'n': int(mask.sum()),
                            '정확도': r[m][1][mask].mean(), '정확도_lo': C.ci(ba)[0], '정확도_hi': C.ci(ba)[1],
                            '로그손실': nll[m][mask].mean(), '로그손실_lo': C.ci(bl)[0], '로그손실_hi': C.ci(bl)[1],
                            '퍼플렉시티': np.exp(nll[m][mask].mean())})
        for m in ('M1', 'NG', 'M2'):
            for ref in ('M0', 'M1'):
                if m == ref:
                    continue
                dl = nll[m][mask] - nll[ref][mask]
                da = r[m][1][mask].astype(float) - r[ref][1][mask]
                bl, ba = C.boot_mean(dl, groups[mask], B), C.boot_mean(da, groups[mask], B)
                diffs.append({'과제': task, '표본': subset, '비교': f'{m} − {ref}',
                              'Δ로그손실': dl.mean(), 'lo': C.ci(bl)[0], 'hi': C.ci(bl)[1],
                              'Δ정확도': da.mean(), 'acc_lo': C.ci(ba)[0], 'acc_hi': C.ci(ba)[1]})
    for s_ in summary[-12:]:
        if s_['과제'] == task and s_['표본'] == '전체':
            log(f"  {s_['모델']}: 정확도 {s_['정확도']:.4f} 로그손실 {C.fmt_ci(s_['로그손실'], s_['로그손실_lo'], s_['로그손실_hi'])}")
    if task == '구종':    # P2 와 같은 표본 비교용 투구별 결과 저장
        os.makedirs(C.CACHE, exist_ok=True)
        pd.DataFrame({f'{m}_p': r[m][0] for m in r} | {f'{m}_hit': r[m][1] for m in r}).to_parquet(
            os.path.join(C.CACHE, f'p0_pred_pt{"_smoke" if SMOKE else ""}.parquet'), index=False)

save(pd.DataFrame(summary), 'metrics.csv', index=False)
save(pd.DataFrame(diffs), 'metrics_diff.csv', index=False)
save(pd.DataFrame(tuning), 'tuning.csv', index=False)
log('지표 저장')

# ---------------------------------------------------------------------------
# 셋업 문법 (2026 시즌 기술 통계) : 타석 안 2~3구 구종 시퀀스
# ---------------------------------------------------------------------------
PTN = np.array(C.PT_GROUPS)
d = te.copy()
_n = lambda c: pd.Series(PTN[d[c].clip(0)], index=d.index)
d['bi'] = (_n('pt_m1') + '→' + _n('pt')).where(d['pt_m1'] >= 0)
d['tri'] = (_n('pt_m2') + '→' + d['bi']).where(d['pt_m2'] >= 0)
MIN_N = 15 if SMOKE else 30
rows = []
for col, k in (('bi', 2), ('tri', 3)):
    s = d[d[col].notna()]
    lg = s[col].value_counts(normalize=True)
    # 투수 자신의 구종 비율만으로 기대되는 빈도 (독립 가정) 대비 lift, 리그 비율 대비 lift
    mix = d.groupby('pitcher')['pt'].value_counts(normalize=True)
    g = s.groupby(['pitcher', col]).size().rename('n').reset_index()
    g['share'] = g['n'] / g.groupby('pitcher')['n'].transform('sum')
    g['n_pitcher'] = g.groupby('pitcher')['n'].transform('sum')
    parts = g[col].str.split('→')
    idx = {p: i for i, p in enumerate(C.PT_GROUPS)}
    exp = np.ones(len(g))
    for j in range(k):
        exp *= mix.reindex(list(zip(g['pitcher'], parts.str[j].map(idx)))).to_numpy()
    g['lift_own_mix'] = g['share'] / exp
    g['lift_league'] = g['share'] / g[col].map(lg).to_numpy()
    g['길이'] = k
    rows.append(g[g['n'] >= MIN_N].rename(columns={col: '시퀀스'}))
setup = pd.concat(rows, ignore_index=True)
save(setup.sort_values(['pitcher', '길이', 'lift_own_mix'], ascending=[True, True, False]), 'setup_grammar_pitcher.csv', index=False)
log(f'셋업 문법 : 투수 × 시퀀스 {len(setup):,}행 (n ≥ {MIN_N})')

# 셋업 효과 : 시퀀스 뒤 마지막 공의 체이스율 · 헛스윙률 − 같은 (구종, 카운트) 리그 기대값
d['oz'] = ~d['in_zone']
d['chase'] = d['swing'] & d['oz']
base = d.groupby(['pt', 'count']).agg(e_chase=('chase', 'sum'), e_oz=('oz', 'sum'), e_wh=('whiff', 'sum'), e_sw=('swing', 'sum'))
base['e_chase_rate'] = base['e_chase'] / base['e_oz']
base['e_whiff_rate'] = base['e_wh'] / base['e_sw']
d = d.join(base[['e_chase_rate', 'e_whiff_rate']], on=['pt', 'count'])
eff = []
for col in ('bi', 'tri'):
    s = d[d[col].notna()]
    oz, sw = s[s['oz']], s[s['swing']]
    a = oz.groupby(col).agg(n_oz=('chase', 'size'), chase=('chase', 'mean'), exp_chase=('e_chase_rate', 'mean'))
    b = sw.groupby(col).agg(n_sw=('whiff', 'size'), whiff=('whiff', 'mean'), exp_whiff=('e_whiff_rate', 'mean'))
    e = a.join(b, how='outer')
    e['Δchase'] = e['chase'] - e['exp_chase']
    e['Δwhiff'] = e['whiff'] - e['exp_whiff']
    e['se_chase'] = np.sqrt(e['chase'] * (1 - e['chase']) / e['n_oz'])
    e['se_whiff'] = np.sqrt(e['whiff'] * (1 - e['whiff']) / e['n_sw'])
    e['길이'] = 2 if col == 'bi' else 3
    eff.append(e[(e['n_oz'] >= 300) | (e['n_sw'] >= 300)].reset_index().rename(columns={col: '시퀀스'}))
eff = pd.concat(eff, ignore_index=True)
save(eff.sort_values('Δwhiff', ascending=False), 'setup_effect_league.csv', index=False)
top = eff[eff['n_sw'] >= 1000].sort_values('Δwhiff', ascending=False).head(5)
log('셋업 효과 (헛스윙률 기대 대비 상위, 스윙 1000구 이상) :',
    '; '.join(f"{r.시퀀스} {r.Δwhiff:+.3f}±{1.96 * r.se_whiff:.3f}" for r in top.itertuples()))

# ---------------------------------------------------------------------------
# 반응 뒤 다음 수 : 직전 반응별 같은 구종 반복률 · 다음 공 존 진입률 (리그 · 투수)
# ---------------------------------------------------------------------------
s = d[d['resp_m1'] >= 0].copy()
s['repeat'] = s['pt'] == s['pt_m1']
s['resp_prev'] = np.array(C.RESP_KO)[s['resp_m1']]
lg = s.groupby('resp_prev').agg(n=('repeat', 'size'), 같은구종반복=('repeat', 'mean'), 다음공존진입=('in_zone', 'mean'))
save(lg.sort_values('n', ascending=False), 'after_resp_league.csv')
log('반응 뒤 다음 수 (리그) :', '; '.join(f'{i} 반복 {r.같은구종반복:.3f} 존 {r.다음공존진입:.3f}' for i, r in lg.iterrows() if r.n > 5000))
s['after_whiff'] = s['resp_m1'].isin([3, 4])
s['after_take'] = s['resp_m1'] == 1
pp = s.groupby('pitcher').apply(lambda x: pd.Series({
    'n': len(x), 'n_whiff': x['after_whiff'].sum(), 'n_take': x['after_take'].sum(),
    '반복률_전체': x['repeat'].mean(),
    '반복률_헛스윙뒤': x.loc[x['after_whiff'], 'repeat'].mean(),
    '존진입_전체': x['in_zone'].mean(),
    '존진입_유인구참은뒤': x.loc[x['after_take'], 'in_zone'].mean()}))
pp['Δ반복_헛스윙뒤'] = pp['반복률_헛스윙뒤'] - pp['반복률_전체']
pp['Δ존진입_참은뒤'] = pp['존진입_유인구참은뒤'] - pp['존진입_전체']
save(pp[(pp['n_whiff'] >= MIN_N) & (pp['n_take'] >= MIN_N)].sort_values('Δ반복_헛스윙뒤', ascending=False), 'after_resp_pitcher.csv')
log('끝')
