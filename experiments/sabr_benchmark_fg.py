"""
SABR 원고 v2 외부 벤치마크 (피드백 6-C) : FanGraphs Stuff+ · PitchingBot Stuff (botStf) vs CHIN · LightGBM
- 입력 1 : FanGraphs 2026 투수 리더보드를 사용자가 내려받은 엑셀 (시트 'Stuff+', 'PitchingBot_Stuff', 구종별 열).
          FanGraphs 자료는 재배포하지 않으므로 저장소에 넣지 않는다 (기본 경로 = 칼럼/, 커밋 안 함).
- 입력 2 : outputs/sabr_v2/groups_2026_all.csv (experiments/sabr_validation_v2.py 산출, 2026 투수×구종, eligible 투구)
- 자체 모델 비교는 LightGBM v4 만 쓴다 (사용자 결정, HOF-Net 제외).
- FanGraphs 엑셀에는 MLBAM id 가 없어서 이름으로 붙인다 (악센트 · 마침표 · Jr. 제거). 어느 한쪽에서라도 이름이 겹치면 뺀다.
- 구종 : FF→FA, SL·ST→SL (FanGraphs 는 스위퍼를 따로 두지 않음, 한 투수가 둘 다 던지면 합친다), SI · FC · FS · CH · CU · KC 는 그대로.
  합칠 때 구위 · 경로는 투구 수 가중 평균, whiff% = 헛스윙 합 / 스윙 합, xwOBAcon = 타구 수 가중, run value = 투구 수 가중 (정확).
- 결과 : whiff%, xwOBAcon, run value / 100구 (투수 관점, + = 실점 억제. Stuff+ · PitchingBot 의 학습 목표에 가까운 결과).
- 통계 : 전체 Spearman ρ, 구종 안 ρ (구종별 백분위 순위에서 구종 평균을 뺀 상관, v2 와 같은 방법),
        Stuff+ (또는 botStf) 를 고정한 구종 안 부분 상관, 같은 구종 · 비슷한 Stuff+ 칸 안에서 경로 상위 절반 vs 하위 절반.
        95% 구간 = 투수 군집 bootstrap 1,000회, seed 42.
- 산출 (집계값만, FanGraphs 원값은 저장하지 않음) : outputs/sabr_v2/benchmark_fg_2026.csv, benchmark_fg_partial_2026.csv,
        benchmark_fg_bins_2026.csv, benchmark_fg_summary.json

실행 : python experiments/sabr_benchmark_fg.py [엑셀 경로]   (프로젝트 루트, anaconda3 python)
"""
import _root  # noqa: F401
import json, os, re, sys, unicodedata
import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')
OUT = os.path.join('outputs', 'sabr_v2')
XLSX = sys.argv[1] if len(sys.argv) > 1 else os.path.join('칼럼', 'Stuff_PitchingBot_FanGraph_261217.xlsx')
SEED, NBOOT, MIN_N = 42, 1000, 100
PT_FG = {'FF': 'FA', 'SI': 'SI', 'FC': 'FC', 'FS': 'FS', 'SL': 'SL', 'ST': 'SL', 'CU': 'CU', 'KC': 'KC', 'CH': 'CH'}


def key(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r"[.'’`-]", ' ', s)
    s = re.sub(r'\b(jr|sr|ii|iii|iv)\b', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


def rho(a, b):
    return float(stats.spearmanr(a, b, nan_policy='omit').statistic)


def _wr(t, c):
    r = t.groupby('pt')[c].rank(pct=True)
    return r - r.groupby(t['pt']).transform('mean')


def wrho(s, x, y, min_type=5):
    """구종 안 순위 상관 (v2 wrho 와 같은 방법)"""
    t = s[['pt', x, y]].dropna()
    t = t[t.groupby('pt')[x].transform('size') >= min_type]
    return float(np.corrcoef(_wr(t, x), _wr(t, y))[0, 1])


def wpartial(s, x, y, z, min_type=5):
    """구종 안 순위에서 z 를 선형으로 뺀 뒤 x · y 의 상관 (z = Stuff+ 등 외부 점수를 고정)"""
    t = s[['pt', x, y, z]].dropna()
    t = t[t.groupby('pt')[x].transform('size') >= min_type]
    rx, ry, rz = _wr(t, x), _wr(t, y), _wr(t, z)
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def binsplit(s, z, x, y, q=5, min_bin=4):
    """같은 구종 · z 의 구종 안 q분위 칸마다 x 상위 절반 − 하위 절반의 y 평균 차, 칸 크기로 가중 평균"""
    t = s[['pt', z, x, y]].dropna().copy()
    t['b'] = t.groupby('pt')[z].transform(lambda v: pd.qcut(v.rank(method='first'), q, labels=False))
    diffs, ws = [], []
    for _, g in t.groupby(['pt', 'b']):
        if len(g) < min_bin:
            continue
        hi = g[x] > g[x].median()
        if hi.sum() == 0 or (~hi).sum() == 0:
            continue
        diffs.append(g.loc[hi, y].mean() - g.loc[~hi, y].mean()); ws.append(len(g))
    return float(np.average(diffs, weights=ws)) if ws else np.nan


def pitcher_boot(g, fn, B=NBOOT, seed=SEED):
    r = np.random.default_rng(seed)
    gp = g.reset_index(drop=True)
    idx = gp.groupby('pitcher').indices
    pids = np.array(list(idx))
    out = []
    for _ in range(B):
        out.append(np.atleast_1d(fn(gp.iloc[np.concatenate([idx[p] for p in r.choice(pids, len(pids))])])))
    a = np.array(out, dtype=float)
    return np.nanpercentile(a, 2.5, axis=0), np.nanpercentile(a, 97.5, axis=0)


# ---------------------------------------------------------------- FanGraphs (구종별 열 -> 긴 표)
fg = {}
for sheet, pre, col in (('Stuff+', 'Stf+ ', 'stuff_plus'), ('PitchingBot_Stuff', 'botStf ', 'botstf')):
    w = pd.read_excel(XLSX, sheet_name=sheet)
    w['k'] = w['Name'].map(key)
    dup = w['k'].duplicated(keep=False)
    print(f'[FG {sheet}] 행 {len(w)}, 이름 겹쳐서 뺌 {int(dup.sum())} : {sorted(w.loc[dup, "Name"].unique())}')
    w = w[~dup]
    cols = [c for c in w.columns if c.startswith(pre)]
    lg = w.melt(id_vars=['k', 'IP'], value_vars=cols, var_name='pt', value_name=col).dropna(subset=[col])
    lg['pt'] = lg['pt'].str.replace(pre, '', regex=False)
    fg[col] = lg
FG = fg['stuff_plus'].merge(fg['botstf'][['k', 'pt', 'botstf']], on=['k', 'pt'], how='outer')

# ---------------------------------------------------------------- 우리 2026 그룹 (SL · ST 합치기)
G = pd.read_csv(os.path.join(OUT, 'groups_2026_all.csv'))
print('[우리] 구종 :', G['pitch_type'].value_counts().to_dict())
G = G[G['pitch_type'].isin(PT_FG)].copy()
G['pt'] = G['pitch_type'].map(PT_FG)
G['xcw'] = G['xc'] * G['nxc']
for c in ('stuff', 'lgbm', 'whiff_path', 'contact_path', 'pi', 'mu', 'rv'):
    G[c + '_w'] = G[c] * G['n']
agg = G.groupby(['pitcher', 'name', 'pt']).agg(
    n=('n', 'sum'), sw=('sw', 'sum'), wh=('wh', 'sum'), nxc=('nxc', 'sum'), xcw=('xcw', 'sum'), parts=('pitch_type', 'size'),
    **{c + '_w': (c + '_w', 'sum') for c in ('stuff', 'lgbm', 'whiff_path', 'contact_path', 'pi', 'mu', 'rv')}).reset_index()
for c in ('stuff', 'lgbm', 'whiff_path', 'contact_path', 'pi', 'mu', 'rv'):
    agg[c] = agg[c + '_w'] / agg['n']
agg['whiff%'] = agg['wh'] / agg['sw']
agg['xc'] = np.where(agg['nxc'] > 0, agg['xcw'] / agg['nxc'].where(agg['nxc'] > 0), np.nan)
print(f'[우리] SL+ST 를 합친 투수×구종 : {int((agg["parts"] > 1).sum())}')
nk = agg.drop_duplicates(['pitcher', 'name']).copy()
nk['k'] = nk['name'].map(key)
dupk = nk['k'].duplicated(keep=False)
print(f'[우리] 이름이 겹치는 투수 {int(dupk.sum())}명 뺌 : {sorted(nk.loc[dupk, "name"].unique())[:20]}')
agg = agg.merge(nk.loc[~dupk, ['pitcher', 'k']], on='pitcher', how='inner')

M = agg[agg['n'] >= MIN_N].merge(FG, on=['k', 'pt'], how='left')
match = M['stuff_plus'].notna() & M['botstf'].notna()
# 시즌 확인 : FanGraphs IP 와 우리 eligible 투구 수
per_p = M[match].groupby('pitcher').agg(IP=('IP', 'first'), k=('k', 'first'))
tot_n = agg.groupby('pitcher')['n'].sum()
r_ip = float(np.corrcoef(per_p['IP'], tot_n.reindex(per_p.index))[0, 1])
um = M[~match].sort_values('n', ascending=False)
print(f'[붙이기] 100구+ 그룹 {len(M)} 중 두 지표가 다 붙은 그룹 {int(match.sum())} ({match.mean():.1%}), 투수 {per_p.shape[0]}명')
print(f'[붙이기] 시즌 확인 r(FanGraphs IP, 우리 eligible 투구 수) = {r_ip:.3f}')
print('[붙이기] 못 붙은 큰 그룹 상위 15\n' + um[['name', 'pt', 'n']].head(15).to_string())
B = M[match].copy()

# ---------------------------------------------------------------- 상관표
SC = [('Stuff+ (FanGraphs)', 'stuff_plus'), ('PitchingBot Stuff (FanGraphs)', 'botstf'), ('LightGBM (ours)', 'lgbm'),
      ('CHIN grade', 'stuff'), ('CHIN whiff path', 'whiff_path'), ('CHIN contact path', 'contact_path'),
      ('CHIN whiff head (pi)', 'pi'), ('CHIN contact head (mu)', 'mu')]
OC = [('whiff%', 'whiff%'), ('xwOBAcon', 'xc'), ('RV/100', 'rv')]


def _corr(s):
    v = [rho(s[c], s[o]) for _, c in SC for _, o in OC] + [wrho(s, c, o) for _, c in SC for _, o in OC]
    # CHIN − 외부 / LGBM 차이 (부호를 맞춘 |ρ| 가 아니라 ρ 그대로의 차이 ; xwOBAcon 은 음수가 좋음)
    for o in [o for _, o in OC]:
        for b in ('stuff_plus', 'botstf', 'lgbm'):
            v += [rho(s['stuff'], s[o]) - rho(s[b], s[o]), wrho(s, 'stuff', o) - wrho(s, b, o)]
    v += [rho(s['stuff'], s['stuff_plus']), wrho(s, 'stuff', 'stuff_plus'), rho(s['stuff'], s['botstf']), wrho(s, 'stuff', 'botstf'),
          rho(s['stuff_plus'], s['botstf']), wrho(s, 'stuff_plus', 'botstf')]
    return v


pt_ = _corr(B)
lo_, hi_ = pitcher_boot(B, _corr)
rows, i = [], 0
for scope in ('pooled', 'within_pitch_type'):
    for lab, c in SC:
        for olab, o in OC:
            rows.append(dict(kind='rho', scope=scope, score=lab, outcome=olab, value=pt_[i], lo=lo_[i], hi=hi_[i])); i += 1
for olab, o in OC:
    for b, blab in (('stuff_plus', 'Stuff+'), ('botstf', 'PitchingBot Stuff'), ('lgbm', 'LightGBM')):
        for scope in ('pooled', 'within_pitch_type'):
            rows.append(dict(kind='delta', scope=scope, score=f'CHIN grade − {blab}', outcome=olab, value=pt_[i], lo=lo_[i], hi=hi_[i])); i += 1
for a, b in (('CHIN grade', 'Stuff+'), ('CHIN grade', 'PitchingBot Stuff'), ('Stuff+', 'PitchingBot Stuff')):
    for scope in ('pooled', 'within_pitch_type'):
        rows.append(dict(kind='agreement', scope=scope, score=f'{a} ~ {b}', outcome='', value=pt_[i], lo=lo_[i], hi=hi_[i])); i += 1
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, 'benchmark_fg_2026.csv'), index=False, encoding='utf-8-sig')
with pd.option_context('display.width', 200):
    print(T.round(3).to_string())

# ---------------------------------------------------------------- 외부 점수를 고정했을 때 CHIN 경로가 더 알려 주는가
PART = [(z, x, y) for z in ('stuff_plus', 'botstf')
        for x, y in (('whiff_path', 'whiff%'), ('contact_path', 'xc'), ('pi', 'whiff%'), ('mu', 'xc'), ('stuff', 'whiff%'), ('stuff', 'xc'), ('stuff', 'rv'))]
BINS = [(z, x, y) for z in ('stuff_plus', 'botstf') for x, y in (('whiff_path', 'whiff%'), ('contact_path', 'xc'))]


def _part(s):
    return [wpartial(s, x, y, z) for z, x, y in PART] + [binsplit(s, z, x, y) for z, x, y in BINS]


pp = _part(B)
plo, phi = pitcher_boot(B, _part)
k = len(PART)
P = pd.DataFrame([dict(fixed=z, path=x, outcome=y, partial_rho_within=pp[j], lo=plo[j], hi=phi[j]) for j, (z, x, y) in enumerate(PART)])
Q = pd.DataFrame([dict(fixed=z, split_by=x, outcome=y, diff_top_minus_bottom_half=pp[k + j], lo=plo[k + j], hi=phi[k + j])
                  for j, (z, x, y) in enumerate(BINS)])
P.to_csv(os.path.join(OUT, 'benchmark_fg_partial_2026.csv'), index=False, encoding='utf-8-sig')
Q.to_csv(os.path.join(OUT, 'benchmark_fg_bins_2026.csv'), index=False, encoding='utf-8-sig')
print(P.round(3).to_string())
print(Q.round(4).to_string())

S = {'source': 'FanGraphs 2026 pitcher leaderboards (Stuff+, PitchingBot) downloaded by the author 2026-12-17; raw values not redistributed',
     'groups_min_n': MIN_N, 'groups_2026_100': int(len(M)), 'groups_matched': int(match.sum()), 'pitchers_matched': int(per_p.shape[0]),
     'match_share': float(match.mean()), 'r_fg_ip_vs_our_pitches': r_ip, 'sl_st_merged_groups': int((agg['parts'] > 1).sum()),
     'matched_by_pitch_type': B['pt'].value_counts().to_dict(), 'compare_own_models': 'LightGBM v4 only (HOF-Net excluded by user decision)'}
json.dump(S, open(os.path.join(OUT, 'benchmark_fg_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
