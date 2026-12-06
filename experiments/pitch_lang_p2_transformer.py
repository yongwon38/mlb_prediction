"""
Pitch Language Lab P2 — 소형 Transformer (다음 공 예측), 예측가능성 지수, 문맥 벡터 (시드 42 고정)

실행 : python experiments/pitch_lang_p2_transformer.py [--smoke]     (GPU 가 있으면 GPU + bf16, 없으면 CPU)
시퀀스 = 투수의 경기 1개 (인과 마스크). 위치 t 입력 = 아래 임베딩의 합 (BERT식 토큰 · 위치 · 세그먼트 합 구조)
  상황_t (카운트 · 아웃주자 · 점수차 · 이닝 · 홈 · 승리확률 구간 · 손 · 플래툰 · 누적 투구 수 · 휴식일)
  위치_t (타석 내 순서 · 경기 내 타석 순서 · 타순 바퀴 · 이 타자와 이전 대결 수 · 경기 내 투구 순번)
  타자_t 성향 (직전 시즌 체이스 · 헛스윙 · 존 스윙 · 타구 속도)
  직전 투구 t−1 (이산 토큰 · 구종 · 연속값 MLP) + 직전 반응 t−1 + 타석 경계 표시
  투수 레퍼토리 : 직전 시즌 구종 × 카운트 비율 (P0 M1 과 같은 정보량. 2025 학습엔 2024, 2026 평가엔 2025)
주 과제 : 투구 t 의 병합 구종(10) · 이산 토큰(420). 보조 과제 : 반응 t = 은닉_t + 실제 투구 t 임베딩 (반응 t 는 입력에 없음)
학습 2025 (마지막 2주 = 조기 종료), 평가 2026. P0 기준선과 같은 투구에서 차이 · 투수 부트스트랩 CI
출력 : outputs/pitch_lang/p2/ (--no-rep : p2_norep/) (metrics*.csv · predictability_*.csv · resp_by_predictability.csv · meaning.csv · authorship.csv · log.txt · png)
"""
import _root  # noqa: F401
import argparse, os, sys, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pitch_lang_common as C

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--no-rep', action='store_true', help='투수 레퍼토리 입력 제외 (문맥 벡터에 투수 식별 정보가 직접 들어가지 않게)')
ap.add_argument('--max-ep', type=int, default=None, help='최대 epoch (cosine 스케줄 길이도 같이). 기본 40, 운영(pitch_lang.py) 은 12')
ap.add_argument('--patience', type=int, default=None, help='조기 종료 인내 epoch. 기본 4, 운영은 2')
ARGS = ap.parse_args()
SMOKE, NOREP = ARGS.smoke, ARGS.no_rep
EPTAG = f'_ep{ARGS.max_ep}p{ARGS.patience or 4}' if ARGS.max_ep or ARGS.patience else ''    # epoch 비교 실험 출력 분리
SUF = ('_norep' if NOREP else '') + EPTAG + ('_smoke' if SMOKE else '')
B = 50 if SMOKE else 1000
D, LAYERS, HEADS = (64, 2, 4) if SMOKE else (192, 4, 6)
MAXLEN, BS, MAX_EP, PATIENCE = 140, 64, (3 if SMOKE else ARGS.max_ep or 40), ARGS.patience or 4
OUT = os.path.join('outputs', 'pitch_lang', 'p2' + ('_norep' if NOREP else '') + EPTAG, *(['smoke'] if SMOKE else []))
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8')
DEV = C.device()
AMP = DEV.type == 'cuda'
torch.manual_seed(C.SEED); np.random.seed(C.SEED)


def log(*a):
    s = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


log('시작', 'smoke' if SMOKE else 'full', '| 레퍼토리 입력 없음' if NOREP else '', '| device', DEV, torch.cuda.get_device_name(0) if AMP else '', '| bf16' if AMP else '')

# ---------------------------------------------------------------------------
# 1. 데이터
# ---------------------------------------------------------------------------
prev_season = C.load_tokens(2024, SMOKE)
tr = C.load_tokens(C.TRAIN_YEAR, SMOKE)
te = C.load_tokens(C.TEST_YEAR, SMOKE)
CAT_COLS = list(C.CTX_CAT) + list(C.POS_CAT)
CAT_SIZES = list(C.CTX_CAT.values()) + list(C.POS_CAT.values())


def repertoire(prev):
    """직전 시즌 투수별 구종 × 카운트 비율(120) + log 투구 수 + 기록 있음 표시"""
    c = prev.groupby(['pitcher', 'count', 'pt']).size().unstack(['count', 'pt'], fill_value=0)
    c = c.reindex(columns=pd.MultiIndex.from_product([range(12), range(C.N_PT)]), fill_value=0)
    m = c.to_numpy(float).reshape(len(c), 12, C.N_PT)
    m = m / np.maximum(m.sum(2, keepdims=True), 1)
    n = c.sum(1).to_numpy(float)
    return pd.DataFrame(np.hstack([m.reshape(len(c), -1), np.log1p(n)[:, None] / 10, np.ones((len(c), 1))]), index=c.index)


REP_DIM = 12 * C.N_PT + 2
cont_mu = tr[C.CONT].mean().to_numpy(); cont_sd = tr[C.CONT].std().to_numpy() + 1e-9


def tensors(df, prev):
    d = df.sort_values(['doc', 't']).reset_index(drop=True)
    rep = repertoire(prev).reindex(d['pitcher'].to_numpy()).fillna(0).to_numpy(np.float32)
    if NOREP:
        rep[:] = 0
    T = {
        'cat': torch.tensor(np.stack([d[c].to_numpy() for c in CAT_COLS], 1), dtype=torch.long),
        'bat': torch.tensor(d[C.BAT_CONT].to_numpy(np.float32)),
        'cont': torch.tensor(np.clip((d[C.CONT].to_numpy() - cont_mu) / cont_sd, -5, 5).astype(np.float32)),
        'tok': torch.tensor(d['tok'].to_numpy(), dtype=torch.long),
        'pt': torch.tensor(d['pt'].to_numpy(), dtype=torch.long),
        'resp': torch.tensor(d['resp'].to_numpy(), dtype=torch.long),
        'pa': torch.tensor(d['pa'].to_numpy(), dtype=torch.long),
        'rep': torch.tensor(rep),
    }
    T = {k: v.to(DEV) for k, v in T.items()}
    # 문서 -> 행 번호 행렬 (패딩 −1). MAXLEN 을 넘는 뒷부분은 잘림
    doc, t = d['doc'].to_numpy(), d['t'].to_numpy()
    n_doc = doc.max() + 1
    idx = np.full((n_doc, MAXLEN), -1, np.int64)
    keep = t < MAXLEN
    idx[doc[keep], t[keep]] = np.where(keep)[0]
    return d, T, torch.tensor(idx, device=DEV), keep


class PitchLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cat = nn.ModuleList([nn.Embedding(s, D) for s in CAT_SIZES])
        self.pos = nn.Embedding(MAXLEN, D)
        self.bat = nn.Linear(len(C.BAT_CONT), D)
        self.rep = nn.Sequential(nn.Linear(REP_DIM, D), nn.GELU(), nn.Linear(D, D))
        self.ptok = nn.Embedding(C.VOCAB + 1, D)     # 마지막 = 경기 시작(BOS)
        self.ppt = nn.Embedding(C.N_PT + 1, D)
        self.presp = nn.Embedding(C.N_RESP + 1, D)
        self.pnew = nn.Embedding(3, D)               # 0 같은 타석, 1 새 타석, 2 경기 시작
        self.pcont = nn.Sequential(nn.Linear(len(C.CONT), D), nn.GELU(), nn.Linear(D, D))
        layer = nn.TransformerEncoderLayer(D, HEADS, 2 * D, dropout=0.1, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)
        self.h_pt = nn.Linear(D, C.N_PT)
        self.h_tok = nn.Linear(D, C.VOCAB)
        self.ctok = nn.Embedding(C.VOCAB, D)         # 보조 과제 : 실제 투구 t
        self.ccont = nn.Sequential(nn.Linear(len(C.CONT), D), nn.GELU(), nn.Linear(D, D))
        self.h_resp = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, C.N_RESP))

    def forward(self, T, idx):
        mask = idx >= 0
        r = idx.clamp(min=0)
        L = idx.shape[1]
        prev = torch.cat([torch.full_like(idx[:, :1], -1), idx[:, :-1]], 1)    # 같은 경기의 직전 투구 행
        bos = prev < 0
        pr = prev.clamp(min=0)
        x = sum(e(T['cat'][r][..., i]) for i, e in enumerate(self.cat))
        x = x + self.pos(torch.arange(L, device=idx.device))[None] + self.bat(T['bat'][r]) + self.rep(T['rep'][r])
        # 직전 투구 · 반응 (투구 t 자신과 반응 t 는 들어가지 않는다)
        x = x + self.ptok(torch.where(bos, C.VOCAB, T['tok'][pr])) + self.ppt(torch.where(bos, C.N_PT, T['pt'][pr]))
        x = x + self.presp(torch.where(bos, C.N_RESP, T['resp'][pr]))
        x = x + self.pnew(torch.where(bos, 2, (T['pa'][pr] != T['pa'][r]).long()))
        x = x + self.pcont(T['cont'][pr] * (~bos)[..., None])
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=idx.device), 1)
        h = self.norm(self.enc(x, mask=causal, src_key_padding_mask=~mask))
        aux = h + self.ctok(T['tok'][r]) + self.ccont(T['cont'][r])
        return h, self.h_pt(h), self.h_tok(h), self.h_resp(aux), mask


def batches(n, bs, shuffle, gen=None):
    order = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for s in range(0, n, bs):
        yield order[s:s + bs]


def run_epoch(model, T, idx, opt=None, gen=None):
    train = opt is not None
    model.train(train)
    tot, cnt = np.zeros(3), 0
    for bi in batches(len(idx), BS, train, gen):
        ib = idx[bi.to(DEV)]
        ib = ib[:, :int((ib >= 0).sum(1).max())]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=AMP), torch.set_grad_enabled(train):
            _, lp, lt, lr_, m = model(T, ib)
            r = ib.clamp(min=0)
            l1 = F.cross_entropy(lp[m].float(), T['pt'][r][m])
            l2 = F.cross_entropy(lt[m].float(), T['tok'][r][m])
            l3 = F.cross_entropy(lr_[m].float(), T['resp'][r][m])
            loss = l1 + l2 + 0.5 * l3
        if train:
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        k = int(m.sum()); tot += np.array([l1.item(), l2.item(), l3.item()]) * k; cnt += k
    return tot / cnt


@torch.no_grad()
def predict(model, T, idx):
    model.eval()
    n_rows = len(T['tok'])
    out = {k: np.full(n_rows, np.nan) for k in ('p_pt', 'hit_pt', 'p_tok', 'hit_tok', 'p_resp')}
    H = np.zeros((len(idx), D), np.float32)
    for bi in batches(len(idx), 256, False):
        ib = idx[bi.to(DEV)]
        ib = ib[:, :int((ib >= 0).sum(1).max())]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=AMP):
            h, lp, lt, lr_, m = model(T, ib)
        r = ib.clamp(min=0)
        rows = r[m].cpu().numpy()
        pp, pt_, pr = lp.float().softmax(-1), lt.float().softmax(-1), lr_.float().softmax(-1)
        y1, y2, y3 = T['pt'][r], T['tok'][r], T['resp'][r]
        out['p_pt'][rows] = pp.gather(-1, y1[..., None])[..., 0][m].cpu().numpy()
        out['hit_pt'][rows] = (pp.argmax(-1) == y1)[m].float().cpu().numpy()
        out['p_tok'][rows] = pt_.gather(-1, y2[..., None])[..., 0][m].cpu().numpy()
        out['hit_tok'][rows] = (pt_.argmax(-1) == y2)[m].float().cpu().numpy()
        out['p_resp'][rows] = pr.gather(-1, y3[..., None])[..., 0][m].cpu().numpy()
        hm = (h.float() * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        H[bi.numpy()] = hm.cpu().numpy()
    return out, H


ho = C.holdout_mask(tr)
d_tr, T_tr, idx_tr, _ = tensors(tr, prev_season)
d_te, T_te, idx_te, keep_te = tensors(te, tr)
# 문서 단위 학습 / 홀드아웃 (2025 마지막 2주에 열린 경기)
doc_ho = d_tr.groupby('doc')['game_date'].first().sort_index()
doc_ho = (pd.to_datetime(doc_ho) >= pd.to_datetime(tr['game_date'][ho]).min()).to_numpy()
idx_fit, idx_es = idx_tr[torch.tensor(~doc_ho, device=DEV)], idx_tr[torch.tensor(doc_ho, device=DEV)]
log(f'문서 : 학습 {len(idx_fit):,} / 조기종료 {len(idx_es):,} / 2026 {len(idx_te):,} | 2026 MAXLEN 초과로 잘린 투구 {(~keep_te).sum():,}')

model = PitchLM().to(DEV)
n_par = sum(p.numel() for p in model.parameters())
log(f'모델 파라미터 {n_par / 1e6:.2f}M (d={D}, 층 {LAYERS}, 헤드 {HEADS})')

# 누수 점검 : 투구 t 와 반응 t 를 바꿔도 위치 t 의 주 과제 출력은 그대로여야 한다
with torch.no_grad():
    model.eval()
    ib = idx_fit[:4]; ib = ib[:, :int((ib >= 0).sum(1).max())]
    _, a, _, _, m = model(T_tr, ib)
    T2 = dict(T_tr); t_pos = 5; rr = ib[:, t_pos]
    T2['tok'] = T_tr['tok'].clone(); T2['resp'] = T_tr['resp'].clone(); T2['pt'] = T_tr['pt'].clone(); T2['cont'] = T_tr['cont'].clone()
    T2['tok'][rr] = (T2['tok'][rr] + 7) % C.VOCAB; T2['resp'][rr] = (T2['resp'][rr] + 3) % C.N_RESP
    T2['pt'][rr] = (T2['pt'][rr] + 1) % C.N_PT; T2['cont'][rr] += 1.0
    _, b, _, _, _ = model(T2, ib)
    assert torch.allclose(a[:, :t_pos + 1], b[:, :t_pos + 1], atol=1e-4), '누수 : 투구 t 정보가 위치 ≤ t 출력에 들어감'
    assert not torch.allclose(a[:, t_pos + 1:], b[:, t_pos + 1:], atol=1e-4)
log('누수 점검 통과 (투구 t · 반응 t 변경 -> 위치 ≤ t 예측 불변, t+1 부터 변함)')

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, MAX_EP)
gen = torch.Generator(); gen.manual_seed(C.SEED)
best, best_state, bad, hist = np.inf, None, 0, []
t_train = time.time()
for ep in range(MAX_EP):
    l_tr = run_epoch(model, T_tr, idx_fit, opt, gen)
    l_es = run_epoch(model, T_tr, idx_es)
    sched.step()
    hist.append({'epoch': ep + 1, 'train_pt': l_tr[0], 'train_tok': l_tr[1], 'train_resp': l_tr[2],
                 'es_pt': l_es[0], 'es_tok': l_es[1], 'es_resp': l_es[2]})
    log(f'  epoch {ep + 1:2d} 학습 {l_tr.round(4)} | 홀드아웃 구종 {l_es[0]:.4f} 토큰 {l_es[1]:.4f} 반응 {l_es[2]:.4f}')
    score = l_es[0] + l_es[1]
    if score < best - 1e-4:
        best, bad = score, 0
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            break
model.load_state_dict(best_state)
log(f'학습 {time.time() - t_train:.0f}초 ({DEV}), 최적 epoch {int(np.argmin([h["es_pt"] + h["es_tok"] for h in hist])) + 1}')
save(pd.DataFrame(hist), 'train_history.csv', index=False)
os.makedirs(C.CACHE, exist_ok=True)
torch.save(best_state, os.path.join(C.CACHE, f'p2_model{SUF}.pt'))

# ---------------------------------------------------------------------------
# 2. 2026 평가 : P0 기준선과 같은 투구에서 비교
# ---------------------------------------------------------------------------
pred, H26 = predict(model, T_te, idx_te)
_, H25 = predict(model, T_tr, idx_tr)
# te 원래 순서 (load_tokens 순서) 로 되돌리기 : d_te 는 doc · t 정렬
order = te.sort_values(['doc', 't']).index.to_numpy()
P = pd.DataFrame(pred); P.index = order; P = P.sort_index()
p0 = pd.read_parquet(os.path.join(C.CACHE, f'p0_pred_pt{"_smoke" if SMOKE else ""}.parquet'))
assert len(p0) == len(te)
ev = P['p_pt'].notna().to_numpy()
grp = te['pitcher'].to_numpy()[ev]
nll = {'TF': -np.log(np.clip(P['p_pt'].to_numpy()[ev], 1e-12, 1))}
hit = {'TF': P['hit_pt'].to_numpy()[ev]}
for m in ('M0', 'M1', 'NG', 'M2'):
    nll[m] = -np.log(np.clip(p0[f'{m}_p'].to_numpy()[ev], 1e-12, 1)); hit[m] = p0[f'{m}_hit'].to_numpy()[ev].astype(float)
rows = []
for m in nll:
    bl, ba = C.boot_mean(nll[m], grp, B), C.boot_mean(hit[m], grp, B)
    rows.append({'모델': m, 'n': int(ev.sum()), '정확도': hit[m].mean(), '정확도_lo': C.ci(ba)[0], '정확도_hi': C.ci(ba)[1],
                 '로그손실': nll[m].mean(), '로그손실_lo': C.ci(bl)[0], '로그손실_hi': C.ci(bl)[1], '퍼플렉시티': np.exp(nll[m].mean())})
for ref in ('M1', 'M2'):
    dl, da = nll['TF'] - nll[ref], hit['TF'] - hit[ref]
    bl, ba = C.boot_mean(dl, grp, B), C.boot_mean(da, grp, B)
    rows.append({'모델': f'TF − {ref}', 'n': int(ev.sum()), '정확도': da.mean(), '정확도_lo': C.ci(ba)[0], '정확도_hi': C.ci(ba)[1],
                 '로그손실': dl.mean(), '로그손실_lo': C.ci(bl)[0], '로그손실_hi': C.ci(bl)[1]})
met = pd.DataFrame(rows)
save(met, 'metrics_pt.csv', index=False)
for r in met.itertuples():
    log(f'  [구종] {r.모델:>8}: 정확도 {C.fmt_ci(r.정확도, r.정확도_lo, r.정확도_hi)} | 로그손실 {C.fmt_ci(r.로그손실, r.로그손실_lo, r.로그손실_hi)}')
tok_nll = -np.log(np.clip(P['p_tok'].to_numpy()[ev], 1e-12, 1))
resp_nll = -np.log(np.clip(P['p_resp'].to_numpy()[ev], 1e-12, 1))
lg_resp = np.bincount(tr['resp'], minlength=C.N_RESP) / len(tr)
resp_base = -np.log(lg_resp[te['resp'].to_numpy()[ev]])
extra = pd.DataFrame([{'과제': '토큰', '로그손실': tok_nll.mean(), '정확도': P['hit_tok'].to_numpy()[ev].mean()},
                      {'과제': '반응(보조)', '로그손실': resp_nll.mean(), '리그 빈도 로그손실': resp_base.mean()}])
save(extra, 'metrics_other.csv', index=False)
log(f'  [토큰] 로그손실 {tok_nll.mean():.4f} 정확도 {P["hit_tok"].to_numpy()[ev].mean():.4f} | [반응] 로그손실 {resp_nll.mean():.4f} (리그 빈도 {resp_base.mean():.4f})')

# ---------------------------------------------------------------------------
# 3. 예측가능성 지수 (2026) : 투수 퍼플렉시티 / 같은 카운트의 리그 기대 퍼플렉시티
# ---------------------------------------------------------------------------
E = te[ev].copy()
E['s'] = nll['TF']
E['s_lg_count'] = E.groupby('count')['s'].transform('mean')
MIN_P = 100 if SMOKE else 500
g = E.groupby('pitcher')
pi = pd.DataFrame({'n': g.size(), 'ppl': np.exp(g['s'].mean()), 'ppl_lg': np.exp(g['s_lg_count'].mean())})
pi['예측가능성지수'] = pi['ppl'] / pi['ppl_lg']        # < 1 : 리그보다 읽기 쉬움
pi['구종수(5%+)'] = E.groupby('pitcher')['pt'].apply(lambda x: (x.value_counts(normalize=True) >= 0.05).sum())
pi['rv_per100'] = g['delta_pitcher_run_exp'].sum() / pi['n'] * 100
pi = pi[pi['n'] >= MIN_P]
save(pi.sort_values('예측가능성지수'), 'predictability_pitcher.csv')
pc = E[E['pitcher'].isin(pi.index)].groupby(['pitcher', 'count'])['s'].agg(['size', 'mean']).reset_index()
pc['ppl'] = np.exp(pc['mean'])
save(pc.rename(columns={'size': 'n', 'mean': 'nll'}), 'predictability_pitcher_count.csv', index=False)
log(f'예측가능성 지수 : 투수 {len(pi)} (2026 {MIN_P}구 이상), 중앙값 {pi["예측가능성지수"].median():.3f}, 범위 {pi["예측가능성지수"].min():.3f}~{pi["예측가능성지수"].max():.3f}')

# 반응 반영 : 예측 확률(정답 구종) 5분위별 타자 반응 — 같은 (구종, 카운트) 리그 기대 대비
E['oz'] = ~E['in_zone']; E['chase'] = E['swing'] & E['oz']; E['contact'] = E['swing'] & ~E['whiff']
for c, base in (('whiff', 'swing'), ('chase', 'oz')):
    num = E.groupby(['pt', 'count'])[c].transform('sum'); den = E.groupby(['pt', 'count'])[base].transform('sum')
    E[f'e_{c}'] = num / den.replace(0, np.nan)
E['e_rv'] = E.groupby(['pt', 'count'])['delta_pitcher_run_exp'].transform('mean')
E['p_true'] = P['p_pt'].to_numpy()[ev]
E['q'] = E.groupby('pt')['p_true'].transform(lambda x: pd.qcut(x.rank(method='first'), 5, labels=False))
rows = []
for q, x in E.groupby('q'):
    sw, oz = x[x['swing']], x[x['oz']]
    rows.append({'예측확률 5분위(구종 내)': int(q) + 1, 'n': len(x), '평균 예측확률': x['p_true'].mean(),
                 'Δ헛스윙률(스윙 중)': (sw['whiff'] - sw['e_whiff']).mean(), 'Δ체이스율(존 밖)': (oz['chase'] - oz['e_chase']).mean(),
                 'Δrun value(투수, 구당)': (x['delta_pitcher_run_exp'] - x['e_rv']).mean()})
rq = pd.DataFrame(rows)
save(rq, 'resp_by_predictability.csv', index=False)
log('반응 반영 (예측확률 5분위) :', '; '.join(f"Q{r['예측확률 5분위(구종 내)']} Δwhiff {r['Δ헛스윙률(스윙 중)']:+.3f} Δchase {r['Δ체이스율(존 밖)']:+.3f}" for r in rows))

# 의미성 : 예측가능성 지수 vs run value (상관만, 인과 아님)
def spearman_ci(x, y, groups):
    bt = C.boot_stat(groups, lambda i: stats.spearmanr(x[i], y[i])[0], B)
    return stats.spearmanr(x, y)[0], *C.ci(bt)


x, y_rv, n_pt = pi['예측가능성지수'].to_numpy(), pi['rv_per100'].to_numpy(), pi['구종수(5%+)'].to_numpy()
mean_rows = []
for name, a, b in (('예측가능성지수 ~ 100구당 run value(투수)', x, y_rv), ('예측가능성지수 ~ 구종 수', x, n_pt)):
    r, lo, hi = spearman_ci(a, b, pi.index.to_numpy())
    mean_rows.append({'관계': name, '투수': len(pi), 'Spearman': r, 'lo': lo, 'hi': hi})
# 구종 수를 통제한 부분 순위상관
rx = stats.rankdata(x); ry = stats.rankdata(y_rv); rz = stats.rankdata(n_pt)
res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
bt = C.boot_stat(pi.index.to_numpy(), lambda i: np.corrcoef(res(rx)[i], res(ry)[i])[0, 1], B)
mean_rows.append({'관계': '예측가능성지수 ~ run value | 구종 수 (부분 순위상관)', '투수': len(pi), 'Spearman': np.corrcoef(res(rx), res(ry))[0, 1], 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
save(pd.DataFrame(mean_rows), 'meaning.csv', index=False)
for r in mean_rows:
    log(f"  의미성 {r['관계']}: {C.fmt_ci(r['Spearman'], r['lo'], r['hi'], 3)}")

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(x, y_rv, s=12, alpha=0.6)
ax.axvline(1, color='gray', lw=0.8, ls='--')
ax.set_xlabel('예측가능성 지수 (< 1 : 리그보다 읽기 쉬움)'); ax.set_ylabel('100구당 run value (투수, + 좋음)')
ax.set_title(f'2026 예측가능성 vs run value (투수 {len(pi)}, 상관만)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'predictability_vs_rv.png'), dpi=120); plt.close(fig)

# ---------------------------------------------------------------------------
# 4. 문맥 벡터 (경기별 은닉 평균) : 저자 식별 · P1 벡터와 같은 쿼리로 비교
# ---------------------------------------------------------------------------
meta26 = C.doc_meta(te)
MIN_G = 2 if SMOKE else 5
vecs = {'TF 문맥벡터': H26}
npz = os.path.join(C.CACHE, f'p1_vectors{"_smoke" if SMOKE else ""}.npz')
if os.path.exists(npz):
    z = np.load(npz)
    for k in ('구종비율', 'doc2vec_mix', 'doc2vec_inter'):
        if f'{k}_2026' in z:
            vecs[k] = z[f'{k}_2026']
rows, ranks = [], {}
for name, V in vecs.items():
    rank, qp, ncand, qn = C.authorship_ranks(V, meta26, MIN_G)
    ranks[name] = rank
    row = {'방법': name, '쿼리': len(rank), '후보': ncand}
    for k in (1, 5, 10):
        bt = C.boot_mean((rank <= k).astype(float), qp, B)
        row[f'top{k}'], row[f'top{k}_lo'], row[f'top{k}_hi'] = (rank <= k).mean(), *C.ci(bt)
    rows.append(row)
    log(f"  저자 식별 {name:>14}: top1 {row['top1']:.3f} top5 {row['top5']:.3f} top10 {row['top10']:.3f}")
for base in ('구종비율', 'doc2vec_mix'):
    if base in ranks:
        for k in (1, 10):
            d = (ranks['TF 문맥벡터'] <= k).astype(float) - (ranks[base] <= k)
            bt = C.boot_mean(d, qp, B)
            rows.append({'방법': f'TF 문맥벡터 − {base} (top{k} 차이)', '쿼리': len(d), f'top{k}': d.mean(), f'top{k}_lo': C.ci(bt)[0], f'top{k}_hi': C.ci(bt)[1]})
            log(f'  저자 식별 차이 TF − {base} top{k}: {C.fmt_ci(d.mean(), *C.ci(bt), 3)}')
save(pd.DataFrame(rows), 'authorship.csv', index=False)
np.savez_compressed(os.path.join(C.CACHE, f'p2_context_vectors{SUF}.npz'), h2025=H25, h2026=H26)
log('끝')
