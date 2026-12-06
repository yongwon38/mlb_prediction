"""
Pitch Language Lab 웹 데이터 : 시즌별 web/public/data/{season}/pattern.json (페이지 /pattern)

실행 :
  python export_pitch_lang.py --train                 최근 두 시즌으로 모델 학습 -> outputs/pitch_lang/model/bundle.pt, 이어서 전 시즌 export
  python export_pitch_lang.py --seasons 2026          저장된 모델로 추론 · export 만 (daily)
  GPU 가 있으면 GPU, 없으면 CPU (클라우드 = CPU). 실험 근거 : docs/plans/Pitch Language Lab 실험 결과 (P0~P2)_261206.md

운영 : 학습은 주 1회 pattern 워크플로, daily 는 추론 · export 만. 산출물은 HF pitch_lang/ 에 따로 두고
  (ops.py push-pattern / pull-pattern) 배포 직전에 받아 온다 -> ops.WEB_CODE 밖, 구위 웹 데이터 재생성과 무관.
  export_web_data.py 가 시즌 폴더를 비우므로 그 다음에 실행하거나 배포 직전에 pull-pattern 으로 다시 넣는다.

산출 (정규시즌, 투수 MIN_N 구 · MIN_G 경기 이상) :
  패턴 유사 투수 : doc2vec 배합 벡터(경기 평균) 표준화 코사인 상위 10    실험 : 2025→2026 자기 일치 58.8% (구종 비율 33.5%)
  스타일 지도    : 같은 벡터 PCA 2D
  경기 지문      : Transformer 문맥 벡터(레퍼토리 입력 없음)의 경기별 시즌 평균 대비 코사인    실험 : 단일 경기 저자 식별 28.0% (구종 비율 19.3%)
  예측가능성     : Transformer 다음 구종 퍼플렉시티를 투수 자신의 카운트별 구종 비율 퍼플렉시티로 회귀한 잔차 (구종 구성 보정) + 리그 대비 원지수
  셋업 문법      : 타석 안 2~3구 구종 시퀀스의 자기 구종 비율 대비 lift (n ≥ 30)
  반응 뒤 다음 수 : 헛스윙 뒤 같은 구종 반복률, 유인구를 참은 뒤 존 진입률
  배합 스타일    : 직구 계열(FF·SI·FC) 비율, 존 투구율, 초구 스트라이크율, 체이스 유도율, 헛스윙률, 결정구(삼진 최다 구종) · 그 삼진 비중 · 2S 헛스윙률, 구종 비율 상위 4
  타자 유형      : 직전 시즌 체이스율(수축) 3분위 (league.bt, 상황별 배합 페이지 탭)
"""
import argparse, datetime as dt, json, os, time

import numpy as np
import pandas as pd

import export_web_data as ew
import pitch_lang as pl
import stuff_pipeline as sp

MODEL_PATH = os.path.join('outputs', 'pitch_lang', 'model', 'bundle.pt')
MIN_N, MIN_G = 300, 3      # 투수 표본 (export_web_data.MIN_PITCHER_PITCHES 와 같은 300구)
MIN_SEQ = 30               # 셋업 문법 시퀀스 최소 표본
MIN_GAME_PITCHES = 10      # 경기 지문에 넣는 경기 최소 투구 수
K = 10
T0 = time.time()


def log(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


_raw = {}


def regular(season):
    if season not in _raw:
        _raw[season] = sp.load_regular_season(ew.SEASONS[season], year=season) if season in ew.SEASONS else None
    return _raw[season]


def tokens(season):
    raw = regular(season)
    tok = pl.tokenize(raw, regular(season - 1)).reset_index(drop=True)
    names = raw.groupby('pitcher')['player_name'].first().map(ew.display_name)
    return tok, names, raw['game_date'].max().strftime('%Y-%m-%d')


def has_data(season):
    try:
        return regular(season) is not None and len(regular(season)) > 0
    except Exception as e:    # 아직 적재되지 않은 시즌
        log(f'{season} 데이터 없음 : {e}')
        return False


def train(seasons, dev):
    import torch
    log(f'학습 시즌 {seasons} | device {dev}')
    tok = pl.concat_tokens([tokens(s)[0] for s in seasons])
    log(f'토큰 {len(tok):,}구, 문서 {tok["doc"].nunique():,}')
    d2v = pl.train_doc2vec(tok, dev, log=log)
    tf = pl.train_tf(tok, dev, log=log)
    bundle = {'d2v': d2v, 'tf': tf, 'trainSeasons': seasons, 'trainedAt': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d'),
              'D2V': pl.D2V, 'TF': pl.TF}
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(bundle, MODEL_PATH)
    log('모델 저장', MODEL_PATH)
    return bundle


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _z(v):
    return (v - v.mean(0)) / (v.std(0) + 1e-9)


def season_json(season, bundle, dev):
    from sklearn.decomposition import PCA
    tok, names, as_of = tokens(season)
    meta = tok.groupby('doc').agg(pitcher=('pitcher', 'first'), date=('game_date', 'first'), n=('tok', 'size')).sort_index()
    npit = tok.groupby('pitcher').size()
    ngame = meta.groupby('pitcher').size()
    ids = np.array(sorted(set(npit[npit >= MIN_N].index) & set(ngame[ngame >= MIN_G].index)))
    log(f'[{season}] 투구 {len(tok):,}, 대상 투수 {len(ids)}')

    # 1. doc2vec 배합 벡터 -> 시즌 벡터 · 유사 투수 · 지도
    V = pl.infer_doc2vec(bundle['d2v'], tok, dev, log=lambda *a: None)
    sv = pd.DataFrame(V[meta.index], index=meta['pitcher'].to_numpy()).groupby(level=0).mean().loc[ids].to_numpy()
    U = _unit(_z(sv))
    S = U @ U.T
    np.fill_diagonal(S, -np.inf)
    nb = np.argsort(-S, 1)[:, :K]
    xy = PCA(2, random_state=pl.SEED).fit_transform(U)
    xy = (xy - xy.mean(0)) / xy.std(0)

    # 2. Transformer : 다음 구종 확률 · 경기 문맥 벡터
    p, H = pl.infer_tf(bundle['tf'], tok, dev)
    Hz = _z(H)
    tl = {}
    for pid, g in meta[meta['pitcher'].isin(ids)].sort_values('date').groupby('pitcher'):
        m = _unit(Hz[g.index].mean(0, keepdims=True))[0]
        sims = _unit(Hz[g.index]) @ m
        tl[pid] = [[pd.Timestamp(d).strftime('%m-%d'), int(n), round(float(s), 3)]
                   for d, n, s in zip(g['date'], g['n'], sims) if n >= MIN_GAME_PITCHES]

    # 3. 예측가능성 : TF 퍼플렉시티 ÷ 자기 카운트별 구종 비율 퍼플렉시티 (구종 수 효과 보정), 리그 카운트 기대 대비 원지수
    tok['s'] = -np.log(np.clip(p, 1e-12, 1))
    c_pc = tok.groupby(['pitcher', 'count', 'pt']).size()
    n_pc = tok.groupby(['pitcher', 'count']).size()
    p_p = tok.groupby('pitcher')['pt'].value_counts(normalize=True)
    key_pc = pd.MultiIndex.from_frame(tok[['pitcher', 'count', 'pt']])
    num = c_pc.reindex(key_pc).to_numpy() + 5 * p_p.reindex(pd.MultiIndex.from_frame(tok[['pitcher', 'pt']])).to_numpy()
    den = n_pc.reindex(pd.MultiIndex.from_frame(tok[['pitcher', 'count']])).to_numpy() + 5
    tok['s_mix'] = -np.log(num / den)
    tok['s_lg'] = tok.groupby('count')['s'].transform('mean')
    g = tok.groupby('pitcher')
    pr = pd.DataFrame({'raw': np.exp(g['s'].mean() - g['s_lg'].mean()), 'lt': g['s'].mean(), 'lm': g['s_mix'].mean(),
                       'nt': g['pt'].apply(lambda x: int((x.value_counts(normalize=True) >= 0.05).sum()))}).loc[ids]
    # 보정 지수 : log TF 퍼플렉시티를 log 자기 구종 비율 퍼플렉시티(구종 구성의 복잡도)로 회귀한 잔차 -> 1 = 같은 구성의 투수와 비슷
    b1, b0 = np.polyfit(pr['lm'], pr['lt'], 1)
    pr['flow'] = np.exp(pr['lt'] - (b0 + b1 * pr['lm']))
    pr['flowPct'] = 1 - pr['flow'].rank(pct=True)      # 높을수록 흐름으로 잘 읽힘
    rho = pd.Series(pr['flow']).rank().corr(pr['nt'].rank())
    rho_raw = pd.Series(pr['raw']).rank().corr(pr['nt'].rank())
    log(f'[{season}] 구종 수와 순위상관 : 원지수 {rho_raw:.2f}, 보정 지수 {rho:.2f}')

    # 4. 셋업 문법 · 반응 뒤 다음 수
    tok = pl_prev(tok)
    PTN = np.array(pl.PT_GROUPS)
    bi = pd.Series(PTN[tok['pt_m1'].clip(0)]) + '→' + PTN[tok['pt']]
    tok['bi'] = bi.where(tok['pt_m1'] >= 0)
    tok['tri'] = (pd.Series(PTN[tok['pt_m2'].clip(0)]) + '→' + tok['bi']).where(tok['pt_m2'] >= 0)
    mix = tok.groupby('pitcher')['pt'].value_counts(normalize=True)
    idx_pt = {q: i for i, q in enumerate(pl.PT_GROUPS)}
    su_rows = []
    for col, k in (('bi', 2), ('tri', 3)):
        s = tok[tok[col].notna() & tok['pitcher'].isin(ids)]
        c = s.groupby(['pitcher', col]).size().rename('n').reset_index()
        c['share'] = c['n'] / c.groupby('pitcher')['n'].transform('sum')
        parts = c[col].str.split('→')
        exp = np.ones(len(c))
        for j in range(k):
            exp *= mix.reindex(list(zip(c['pitcher'], parts.str[j].map(idx_pt)))).to_numpy()
        c['lift'] = c['share'] / exp
        su_rows.append(c[(c['n'] >= MIN_SEQ) & (c['lift'] > 1)].rename(columns={col: 'seq'}))
    su = pd.concat(su_rows).sort_values(['pitcher', 'lift'], ascending=[True, False]).groupby('pitcher').head(5)
    su = {pid: [[r.seq, int(r.n), round(float(r.share), 3), round(float(r.lift), 2)] for r in g.itertuples()] for pid, g in su.groupby('pitcher')}

    a = tok[tok['resp_m1'] >= 0].copy()
    a['rep'] = a['pt'] == a['pt_m1']
    a['aw'] = a['resp_m1'].isin([3, 4]); a['at'] = a['resp_m1'] == 1
    ga = a.groupby('pitcher')
    af = pd.DataFrame({'repW': ga.apply(lambda x: x.loc[x['aw'], 'rep'].mean(), include_groups=False), 'rep': ga['rep'].mean(),
                       'zT': ga.apply(lambda x: x.loc[x['at'], 'in_zone'].mean(), include_groups=False), 'z': ga['in_zone'].mean(),
                       'nW': ga['aw'].sum(), 'nT': ga['at'].sum()})
    lg_af = {k: round(float(v), 3) for k, v in (('repW', a.loc[a['aw'], 'rep'].mean()), ('rep', a['rep'].mean()),
                                                ('zT', a.loc[a['at'], 'in_zone'].mean()), ('z', a['in_zone'].mean()))}

    # 리그 셋업 효과 : 시퀀스 뒤 마지막 공의 헛스윙률 − 같은 (구종, 카운트) 기대 (스윙 표본 충분한 3구 시퀀스)
    tok['oz'] = ~tok['in_zone']
    e = tok.groupby(['pt', 'count']).agg(w=('whiff', 'sum'), sw=('swing', 'sum'))
    tok = tok.join((e['w'] / e['sw']).rename('e_wh'), on=['pt', 'count'])
    swg = tok[tok['swing'] & tok['tri'].notna()]
    ef = swg.groupby('tri').agg(n=('whiff', 'size'), wh=('whiff', 'mean'), ex=('e_wh', 'mean'))
    ef = ef[ef['n'] >= max(300, len(tok) // 700)]
    ef['d'] = ef['wh'] - ef['ex']
    setup_lg = [[i, int(r.n), round(float(r.wh), 3), round(float(r.d), 3)] for i, r in ef.sort_values('d', ascending=False).head(8).iterrows()]

    # 5. 배합 스타일 수치 (리그 백분위는 웹에서 계산) : 직구 계열 비율, 존 투구율, 초구 스트라이크율, 체이스 유도율, 헛스윙률/스윙, 결정구
    tok['fb'] = tok['pt'].isin([0, 1, 2])
    tok['osw'] = tok['swing'] & ~tok['in_zone']
    first = tok[tok['pnum'] == 0]
    fps = (~first['description'].isin(['ball', 'blocked_ball', 'hit_by_pitch', 'pitchout', 'intent_ball'])).groupby(first['pitcher']).mean()
    gs = tok.groupby('pitcher')
    sty = pd.DataFrame({'fb': gs['fb'].mean(), 'z': gs['in_zone'].mean(), 'fps': fps,
                        'ch': gs['osw'].sum() / gs['oz'].sum(), 'wh': gs['whiff'].sum() / gs['swing'].sum()})
    # 결정구 = 삼진을 가장 많이 잡은 구종 (동률이면 2S 투구 수), 그 구종의 삼진 비중 · 2S 헛스윙률
    two = tok[tok['strikes'] == 2].assign(k=lambda x: x['events'].isin(['strikeout', 'strikeout_double_play']))
    pa2 = two.groupby(['pitcher', 'pt']).agg(n=('pt', 'size'), sw=('swing', 'sum'), wh=('whiff', 'sum'), k=('k', 'sum')).reset_index()
    pa2['kShare'] = pa2['k'] / pa2.groupby('pitcher')['k'].transform('sum').clip(lower=1)
    pa2 = pa2.sort_values(['pitcher', 'k', 'n'], ascending=[True, False, False]).groupby('pitcher').head(1).set_index('pitcher')
    mix4 = {pid: [[PTN[int(q)], round(float(v), 3)] for (_, q), v in g.head(4).items()] for pid, g in mix.groupby(level=0)}

    # 타자 유형 : 직전 시즌 체이스율(수축) 3분위 -> 0 신중 / 1 보통 / 2 적극 (이번 시즌 상대한 타자만)
    bt = {}
    prev_raw = regular(season - 1) if (season - 1) in ew.SEASONS else None
    if prev_raw is not None and len(prev_raw):
        tend, _ = pl.batter_tendency(prev_raw)
        ch = tend['b_chase'].reindex(pd.Index(tok['batter'].unique())).dropna()
        q1, q2 = ch.quantile([1 / 3, 2 / 3])
        bt = {str(int(b)): int(0 if v <= q1 else 2 if v >= q2 else 1) for b, v in ch.items()}
        log(f'[{season}] 타자 유형 {len(bt)}명 (체이스율 3분위 {q1:.3f} / {q2:.3f})')

    r3 = lambda x: None if pd.isna(x) else round(float(x), 3)
    hand = tok.groupby('pitcher')['p_hand'].first()
    items = []
    for i, pid in enumerate(ids):
        f = af.loc[pid] if pid in af.index else None
        items.append({
            'id': int(pid), 'name': names.get(pid, str(pid)), 'hand': 'L' if hand[pid] == 1 else 'R',
            'n': int(npit[pid]), 'g': int(ngame[pid]),
            'xy': [round(float(xy[i, 0]), 3), round(float(xy[i, 1]), 3)],
            'sim': [[int(j), round(float(S[i, j]), 3)] for j in nb[i]],
            'pr': [r3(pr.at[pid, 'raw']), r3(pr.at[pid, 'flow']), r3(pr.at[pid, 'flowPct']), int(pr.at[pid, 'nt'])],
            'tl': tl.get(pid, []),
            'su': su.get(pid, []),
            'st': [r3(sty.at[pid, 'fb']), r3(sty.at[pid, 'z']), r3(sty.at[pid, 'fps']), r3(sty.at[pid, 'ch']), r3(sty.at[pid, 'wh']),
                   PTN[int(pa2.at[pid, 'pt'])] if pid in pa2.index and pa2.at[pid, 'k'] > 0 else None,
                   r3(pa2.at[pid, 'kShare']) if pid in pa2.index and pa2.at[pid, 'k'] > 0 else None,
                   r3(pa2.at[pid, 'wh'] / pa2.at[pid, 'sw']) if pid in pa2.index and pa2.at[pid, 'sw'] >= 20 else None],
            'mix': mix4.get(pid, []),
            'af': None if f is None else [r3(f['repW']), r3(f['rep']), r3(f['zT']), r3(f['z']), int(f['nW']), int(f['nT'])],
        })
    return {'season': season, 'asOf': as_of, 'trainSeasons': bundle['trainSeasons'], 'trainedAt': bundle['trainedAt'],
            'minN': MIN_N, 'minG': MIN_G, 'items': items,
            'league': {'bt': bt, 'af': lg_af, 'setup': setup_lg, 'flowMed': r3(pr['flow'].median()), 'rawMed': r3(pr['raw'].median())}}


def pl_prev(df):
    """같은 타석의 직전 1 · 2구 구종 · 반응 (없으면 −1). 행 순서 = game_pk · at_bat · pitch_number 정렬 (토큰 테이블 기본)"""
    for L in (1, 2):
        same = (df['pa'].shift(L) == df['pa']).to_numpy()
        for c in ('pt', 'resp'):
            df[f'{c}_m{L}'] = np.where(same, df[c].shift(L).fillna(-1).to_numpy(), -1).astype(int)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', action='store_true', help='최근 두 시즌으로 모델을 다시 학습')
    ap.add_argument('--seasons', type=int, nargs='*', help='export 할 시즌 (생략하면 데이터가 있는 전 시즌)')
    ap.add_argument('--out', default=ew.OUT_DIR)
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    import torch
    dev = torch.device('cpu') if args.cpu else pl.device()
    want = sorted(args.seasons) if args.seasons else sorted(ew.SEASONS)
    if args.train:
        cand = sorted(ew.SEASONS)
        last = [s for s in cand if has_data(s)][-2:]          # 학습 = 데이터가 있는 최근 두 시즌
        bundle = train(last, dev)
    elif os.path.exists(MODEL_PATH):
        bundle = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)
        log('모델', MODEL_PATH, '학습 시즌', bundle['trainSeasons'], bundle['trainedAt'])
    else:
        log('모델 없음 -> 건너뜀 (pattern 워크플로가 학습)')
        return
    for season in want:
        if not has_data(season):
            log(f'{season} : 데이터 없음, 건너뜀')
            continue
        out = season_json(season, bundle, dev)
        path = os.path.join(args.out, str(season), 'pattern.json')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
        log(f'[{season}] {path} : 투수 {len(out["items"])}, {os.path.getsize(path) / 1e3:.0f}KB')


if __name__ == '__main__':
    main()
