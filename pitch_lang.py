"""
Pitch Language Lab 핵심 모듈 : 투구 토큰화 (실험 experiments/pitch_lang_*.py 와 운영 export_pitch_lang.py 공통)

- 문서 = (투수, 경기), 문장 = 타석, 단어 = 투구. 정렬은 game_pk · at_bat_number · pitch_number
- 좌투는 plate_x · pfx_x · release_pos_x 부호 반전, spin_axis 는 360 − x -> 우투 기준 좌표
- 투구 물리량은 (투수, 병합 구종) 시즌 평균 대비 차이 -> 구위가 아닌 같은 투수 안의 선택(배합)을 본다
- 타자 성향은 직전 시즌 값 (리그 평균으로 수축). 타자 ID 는 쓰지 않는다
- ops.WEB_CODE 에 넣지 않는다 (바뀌어도 구위 웹 데이터 전 시즌 재생성 없음)
"""
import numpy as np
import pandas as pd

import stuff_pipeline as sp

SEED = 42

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


def tokenize(raw, prev=None):
    """정규시즌 투구(raw) -> 투구 1행 토큰 테이블. prev = 직전 시즌 정규시즌 투구 (타자 성향용, 없으면 리그 평균 0)"""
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
    if prev is not None:
        tend, lg = batter_tendency(prev)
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


def holdout_mask(df, days=14):
    """마지막 days 일 = 조기 종료 홀드아웃"""
    gd = pd.to_datetime(df['game_date'])
    return (gd >= gd.max() - pd.Timedelta(days=days - 1)).to_numpy()


def concat_tokens(parts):
    """여러 시즌 토큰 테이블을 이어 붙이고 doc · pa 번호를 겹치지 않게 다시 매김"""
    out, d0, p0 = [], 0, 0
    for t in parts:
        t = t.copy()
        t['doc'] += d0; t['pa'] += p0
        d0, p0 = t['doc'].max() + 1, t['pa'].max() + 1
        out.append(t)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# 모델 (torch) : doc2vec(PV-DBOW) 배합 벡터 + 소형 Transformer (레퍼토리 입력 없음)
#   실험과 같은 구조 : experiments/pitch_lang_p1_style.py (doc2vec_mix), pitch_lang_p2_transformer.py --no-rep
# ---------------------------------------------------------------------------
W_COUNT = VOCAB                 # 420..431 카운트
W_RESP = W_COUNT + 12
W_PA = W_RESP + N_RESP          # 타석 시작
NW = W_PA + 1
D2V = dict(dim=64, win=4, neg=5, ep_w2v=4, ep_doc=15, ep_inf=20)
TF = dict(d=192, layers=4, heads=6, maxlen=140, bs=64, max_ep=12, patience=2)


def _torch():
    import torch
    torch.manual_seed(SEED)
    return torch


def device():
    torch = _torch()
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def doc_words(df):
    """배합 문서 단어열 : [타석 시작] 카운트 투구 카운트 투구 … -> (문서 번호, 단어)"""
    d = df.sort_values(['doc', 't'])
    pa, doc = d['pa'].to_numpy(), d['doc'].to_numpy()
    start = (pa != np.r_[-1, pa[:-1]]) | (doc != np.r_[-1, doc[:-1]])
    w = np.stack([np.where(start, W_PA, -1), W_COUNT + d['count'].to_numpy(), d['tok'].to_numpy()], 1).ravel()
    dd = np.repeat(doc, 3)
    k = w >= 0
    return dd[k], w[k]


def _sgns(inp, out, x, y, noise, epochs, params, dev, bs=4096, lr=0.005, log=print, desc=''):
    import torch.nn.functional as F
    torch = _torch()
    opt = torch.optim.Adam(params, lr=lr)
    x = torch.as_tensor(x, device=dev); y = torch.as_tensor(y, device=dev)
    g = torch.Generator(device=dev); g.manual_seed(SEED)
    for ep in range(epochs):
        perm = torch.randperm(len(x), device=dev, generator=g)
        tot = 0.0
        for s in range(0, len(x), bs):
            i = perm[s:s + bs]
            u, v = inp(x[i]), out(y[i])
            vn = out(torch.multinomial(noise, len(i) * D2V['neg'], replacement=True, generator=g).view(len(i), -1))
            loss = -(F.logsigmoid((u * v).sum(-1)) + F.logsigmoid(-(vn @ u.unsqueeze(-1)).squeeze(-1)).sum(-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(i)
        log(f'  {desc} epoch {ep + 1}/{epochs} loss {tot / len(x):.4f}')


def train_doc2vec(tok, dev, log=print):
    """word2vec(skip-gram) -> PV-DBOW. 반환 : 출력 단어 벡터 · 음성 표본 분포 (문서 벡터 추론용)"""
    torch = _torch()
    dim = D2V['dim']
    dd, ww = doc_words(tok)
    f = np.bincount(ww, minlength=NW).astype(float) ** 0.75
    noise = torch.tensor(f / f.sum(), dtype=torch.float, device=dev)
    win = torch.nn.Embedding(NW, dim).to(dev); wout = torch.nn.Embedding(NW, dim).to(dev)
    torch.nn.init.uniform_(win.weight, -0.5 / dim, 0.5 / dim); torch.nn.init.zeros_(wout.weight)
    a, b = [], []
    for o in range(1, D2V['win'] + 1):
        same = dd[o:] == dd[:-o]
        a += [ww[:-o][same], ww[o:][same]]; b += [ww[o:][same], ww[:-o][same]]
    _sgns(win, wout, np.concatenate(a), np.concatenate(b), noise, D2V['ep_w2v'], list(win.parameters()) + list(wout.parameters()), dev, log=log, desc='word2vec')
    demb = torch.nn.Embedding(int(dd.max()) + 1, dim).to(dev)
    torch.nn.init.uniform_(demb.weight, -0.5 / dim, 0.5 / dim)
    _sgns(demb, wout, dd, ww, noise, D2V['ep_doc'], list(demb.parameters()) + list(wout.parameters()), dev, lr=0.02, log=log, desc='PV-DBOW')
    return {'wout': wout.weight.detach().cpu(), 'noise': noise.cpu()}


def infer_doc2vec(m, tok, dev, log=print):
    """출력 단어 벡터를 고정하고 문서 벡터 추론 -> (문서 수, 64), 행 = doc 번호"""
    torch = _torch()
    dim = D2V['dim']
    dd, ww = doc_words(tok)
    wout = torch.nn.Embedding.from_pretrained(m['wout'].to(dev), freeze=True)
    e = torch.nn.Embedding(int(dd.max()) + 1, dim).to(dev)
    torch.nn.init.uniform_(e.weight, -0.5 / dim, 0.5 / dim)
    _sgns(e, wout, dd, ww, m['noise'].to(dev), D2V['ep_inf'], list(e.parameters()), dev, lr=0.05, log=log, desc='doc2vec 추론')
    return e.weight.detach().cpu().numpy()


CAT_COLS = list(CTX_CAT) + list(POS_CAT)
CAT_SIZES = list(CTX_CAT.values()) + list(POS_CAT.values())


def _make_lm():
    torch = _torch()
    nn = torch.nn
    D, L, H, MAXLEN = TF['d'], TF['layers'], TF['heads'], TF['maxlen']

    class PitchLM(nn.Module):
        """위치 t 입력 = 상황_t + 위치_t + 타자 성향_t + 직전 투구 t−1 (토큰 · 구종 · 연속값) + 직전 반응 t−1 + 타석 경계 (합). 인과 마스크"""

        def __init__(self):
            super().__init__()
            self.cat = nn.ModuleList([nn.Embedding(s, D) for s in CAT_SIZES])
            self.pos = nn.Embedding(MAXLEN, D)
            self.bat = nn.Linear(len(BAT_CONT), D)
            self.ptok = nn.Embedding(VOCAB + 1, D)
            self.ppt = nn.Embedding(N_PT + 1, D)
            self.presp = nn.Embedding(N_RESP + 1, D)
            self.pnew = nn.Embedding(3, D)
            self.pcont = nn.Sequential(nn.Linear(len(CONT), D), nn.GELU(), nn.Linear(D, D))
            layer = nn.TransformerEncoderLayer(D, H, 2 * D, dropout=0.1, batch_first=True, norm_first=True, activation='gelu')
            self.enc = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(D)
            self.h_pt = nn.Linear(D, N_PT)
            self.h_tok = nn.Linear(D, VOCAB)
            self.ctok = nn.Embedding(VOCAB, D)
            self.ccont = nn.Sequential(nn.Linear(len(CONT), D), nn.GELU(), nn.Linear(D, D))
            self.h_resp = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, N_RESP))

        def forward(self, T, idx):
            mask = idx >= 0
            r = idx.clamp(min=0)
            n = idx.shape[1]
            prev = torch.cat([torch.full_like(idx[:, :1], -1), idx[:, :-1]], 1)
            bos = prev < 0
            pr = prev.clamp(min=0)
            x = sum(e(T['cat'][r][..., i]) for i, e in enumerate(self.cat))
            x = x + self.pos(torch.arange(n, device=idx.device))[None] + self.bat(T['bat'][r])
            x = x + self.ptok(torch.where(bos, VOCAB, T['tok'][pr])) + self.ppt(torch.where(bos, N_PT, T['pt'][pr]))
            x = x + self.presp(torch.where(bos, N_RESP, T['resp'][pr]))
            x = x + self.pnew(torch.where(bos, 2, (T['pa'][pr] != T['pa'][r]).long()))
            x = x + self.pcont(T['cont'][pr] * (~bos)[..., None])
            causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=idx.device), 1)
            h = self.norm(self.enc(x, mask=causal, src_key_padding_mask=~mask))
            aux = h + self.ctok(T['tok'][r]) + self.ccont(T['cont'][r])
            return h, self.h_pt(h), self.h_tok(h), self.h_resp(aux), mask

    return PitchLM()


def _tensors(df, mu, sd, dev):
    """doc · t 정렬한 표 -> 장치 텐서와 (문서, 위치) -> 행 번호 행렬. 반환 d 는 정렬된 표"""
    torch = _torch()
    d = df.sort_values(['doc', 't']).reset_index()
    T = {'cat': torch.tensor(np.stack([d[c].to_numpy() for c in CAT_COLS], 1), dtype=torch.long),
         'bat': torch.tensor(d[BAT_CONT].to_numpy(np.float32)),
         'cont': torch.tensor(np.clip((d[CONT].to_numpy() - mu) / sd, -5, 5).astype(np.float32)),
         'tok': torch.tensor(d['tok'].to_numpy(), dtype=torch.long), 'pt': torch.tensor(d['pt'].to_numpy(), dtype=torch.long),
         'resp': torch.tensor(d['resp'].to_numpy(), dtype=torch.long), 'pa': torch.tensor(d['pa'].to_numpy(), dtype=torch.long)}
    T = {k: v.to(dev) for k, v in T.items()}
    doc, t = d['doc'].to_numpy(), d['t'].to_numpy()
    idx = np.full((doc.max() + 1, TF['maxlen']), -1, np.int64)
    keep = t < TF['maxlen']
    idx[doc[keep], t[keep]] = np.where(keep)[0]
    return d, T, torch.tensor(idx, device=dev)


def _run(model, T, idx, dev, opt=None, gen=None, bs=None):
    import torch.nn.functional as F
    torch = _torch()
    amp = dev.type == 'cuda'
    train = opt is not None
    model.train(train)
    bs = bs or TF['bs']
    order = torch.randperm(len(idx), generator=gen) if train else torch.arange(len(idx))
    tot, cnt = 0.0, 0
    for s in range(0, len(idx), bs):
        ib = idx[order[s:s + bs].to(dev)]
        ib = ib[:, :int((ib >= 0).sum(1).max())]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp), torch.set_grad_enabled(train):
            _, lp, lt, lr_, m = model(T, ib)
            r = ib.clamp(min=0)
            loss = F.cross_entropy(lp[m].float(), T['pt'][r][m]) + F.cross_entropy(lt[m].float(), T['tok'][r][m]) \
                + 0.5 * F.cross_entropy(lr_[m].float(), T['resp'][r][m])
        if train:
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        k = int(m.sum()); tot += loss.item() * k; cnt += k
    return tot / cnt


def train_tf(tok, dev, log=print):
    """다음 공 Transformer 학습 (마지막 2주 = 조기 종료). 반환 : state_dict · 연속값 표준화 값"""
    torch = _torch()
    mu, sd = tok[CONT].mean().to_numpy(), tok[CONT].std().to_numpy() + 1e-9
    d, T, idx = _tensors(tok, mu, sd, dev)
    es_doc = pd.Series(holdout_mask(d), index=d['doc']).groupby(level=0).max().sort_index().to_numpy()
    fit, es = idx[torch.tensor(~es_doc, device=dev)], idx[torch.tensor(es_doc, device=dev)]
    model = _make_lm().to(dev)
    log(f'Transformer : 파라미터 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M, 학습 문서 {len(fit):,} / 조기종료 {len(es):,}, {dev}')
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TF['max_ep'])
    gen = torch.Generator(); gen.manual_seed(SEED)
    best, state, bad = np.inf, None, 0
    for ep in range(TF['max_ep']):
        ltr = _run(model, T, fit, dev, opt, gen)
        les = _run(model, T, es, dev)
        sched.step()
        log(f'  epoch {ep + 1} 학습 {ltr:.4f} 홀드아웃 {les:.4f}')
        if les < best - 1e-4:
            best, bad, state = les, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= TF['patience']:
                break
    return {'state': state, 'mu': mu, 'sd': sd}


def infer_tf(m, tok, dev):
    """투구별 정답 구종 확률(tok 행 순서) · 문서별 은닉 평균 (행 = doc 번호)"""
    torch = _torch()
    model = _make_lm().to(dev)
    model.load_state_dict(m['state'])
    model.eval()
    d, T, idx = _tensors(tok, m['mu'], m['sd'], dev)
    p = np.full(len(d), np.nan)
    H = np.zeros((len(idx), TF['d']), np.float32)
    amp = dev.type == 'cuda'
    with torch.no_grad():
        for s in range(0, len(idx), 256):
            ib = idx[s:s + 256]
            ib = ib[:, :int((ib >= 0).sum(1).max())]
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                h, lp, _, _, mk = model(T, ib)
            r = ib.clamp(min=0)
            pp = lp.float().softmax(-1).gather(-1, T['pt'][r][..., None])[..., 0]
            p[r[mk].cpu().numpy()] = pp[mk].cpu().numpy()
            H[s:s + len(ib)] = ((h.float() * mk[..., None]).sum(1) / mk.sum(1, keepdim=True)).cpu().numpy()
    out = np.full(len(tok), np.nan)
    out[d['index'].to_numpy()] = p     # 원래 행 위치로
    return out, H
