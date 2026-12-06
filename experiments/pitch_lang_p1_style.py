"""
Pitch Language Lab P1 — word2vec · doc2vec(PV-DBOW) 스타일 벡터, LDA, 저자 식별 · 안정성 (시드 42 고정)

실행 : python experiments/pitch_lang_p1_style.py [--smoke]     (GPU 가 있으면 GPU, 없으면 CPU)
문서 = (투수, 경기). 단어열 :
  배합(mix)       : [타석 시작] 카운트₁ 투구₁ 카운트₂ 투구₂ …        (투구 토큰만 -> 상대 타자 수준이 섞이지 않음)
  상호작용(inter) : [타석 시작] 카운트₁ 투구₁ 반응₁ 카운트₂ 투구₂ 반응₂ …
학습 : 2025 전체로 skip-gram negative sampling(word2vec) -> PV-DBOW(출력 단어 벡터 공유) 학습
추론 : 출력 단어 벡터를 고정하고 모든 평가 문서(2025 · 2026)의 문서 벡터를 같은 방식으로 추론
검증 (2026) :
  저자 식별 : 후반기 경기 1개 벡터 -> 전반기 시즌 벡터 중 코사인 최근접 투수. Top-1/5/10, 투수 부트스트랩 CI
  안정성   : 전반기 · 후반기 시즌 벡터의 k=10 이웃 겹침, 2025 -> 2026 시즌 간 자기 일치 순위
  비교 기준 : 무작위, 구종 비율(10), 구종 × 카운트 비율(120), 토큰 빈도(420), word2vec 평균, LDA 토픽 비율
출력 : outputs/pitch_lang/p1/ (authorship.csv · stability.csv · lda_topics.csv · pattern_similar_2026.csv · *.png · log.txt)
캐시 : outputs/pitch_lang/cache/p1_vectors.npz (P2 비교 · P3 export 용 문서 벡터)
"""
import _root  # noqa: F401
import argparse, os, sys, time, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import LatentDirichletAllocation, PCA

import pitch_lang_common as C

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
SMOKE = ap.parse_args().smoke
B = 50 if SMOKE else 1000
DIM, WIN, NEG = 64, 4, 5
EP_W2V, EP_DOC, EP_INF = (2, 10, 15) if SMOKE else (4, 15, 20)
MIN_G = 2 if SMOKE else 5          # 저자 식별 후보 : 전반기 경기 수
MIN_PITCH = 10                     # 쿼리 경기 최소 투구 수
OUT = os.path.join('outputs', 'pitch_lang', 'p1', 'smoke') if SMOKE else os.path.join('outputs', 'pitch_lang', 'p1')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, 'log.txt'), 'w', encoding='utf-8')
DEV = C.device()
torch.manual_seed(C.SEED); np.random.seed(C.SEED)


def log(*a):
    s = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


log('시작', 'smoke' if SMOKE else 'full', '| device', DEV, torch.cuda.get_device_name(0) if DEV.type == 'cuda' else '')

# ---------------------------------------------------------------------------
# 1. 문서 단어열
# ---------------------------------------------------------------------------
W_COUNT = C.VOCAB                 # 420..431 카운트
W_RESP = W_COUNT + 12             # 432..441 반응
W_PA = W_RESP + C.N_RESP          # 442 타석 시작
NW = W_PA + 1


def doc_words(df, kind):
    """(문서 번호, 단어) 배열 — 문서 안 순서 유지. 문서 = 투수 경기, 정렬 doc -> t"""
    d = df.sort_values(['doc', 't'])
    pa_start = (d['pa'].to_numpy() != np.r_[-1, d['pa'].to_numpy()[:-1]]) | (d['doc'].to_numpy() != np.r_[-1, d['doc'].to_numpy()[:-1]])
    parts = [np.where(pa_start, W_PA, -1), W_COUNT + d['count'].to_numpy(), d['tok'].to_numpy()]
    if kind == 'inter':
        parts.append(W_RESP + d['resp'].to_numpy())
    w = np.stack(parts, 1).ravel()
    doc = np.repeat(d['doc'].to_numpy(), len(parts))
    keep = w >= 0
    return doc[keep], w[keep]


def skipgram_pairs(doc, w, win):
    a, b = [], []
    for o in range(1, win + 1):
        same = doc[o:] == doc[:-o]
        a += [w[:-o][same], w[o:][same]]
        b += [w[o:][same], w[:-o][same]]
    return np.concatenate(a), np.concatenate(b)


def neg_dist(w, n):
    f = np.bincount(w, minlength=n).astype(float) ** 0.75
    return torch.tensor(f / f.sum(), dtype=torch.float, device=DEV)


def sgns(inp_emb, out_emb, x, y, noise, epochs, params, bs=4096, lr=0.005, desc=''):
    """skip-gram negative sampling : inp_emb[x] · out_emb[y] (+ NEG 개 음성 표본)"""
    opt = torch.optim.Adam(params, lr=lr)
    x = torch.as_tensor(x, device=DEV); y = torch.as_tensor(y, device=DEV)
    g = torch.Generator(device=DEV); g.manual_seed(C.SEED)
    n = len(x)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV, generator=g)
        tot = 0.0
        for s in range(0, n, bs):
            i = perm[s:s + bs]
            u = inp_emb(x[i]); v = out_emb(y[i])
            neg = torch.multinomial(noise, len(i) * NEG, replacement=True, generator=g).view(len(i), NEG)
            vn = out_emb(neg)
            loss = -(F.logsigmoid((u * v).sum(-1)) + F.logsigmoid(-(vn @ u.unsqueeze(-1)).squeeze(-1)).sum(-1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(i)
        log(f'  {desc} epoch {ep + 1}/{epochs} loss {tot / n:.4f}')


tr = C.load_tokens(C.TRAIN_YEAR, SMOKE)
te = C.load_tokens(C.TEST_YEAR, SMOKE)
log(f'2025 문서 {tr["doc"].nunique():,} | 2026 문서 {te["doc"].nunique():,}')

VEC = {}     # 방법 -> {'2025': (n_doc, d), '2026': ...}
for kind in ('mix', 'inter'):
    dtr, wtr = doc_words(tr, kind)
    noise = neg_dist(wtr, NW)
    # word2vec
    win_emb = torch.nn.Embedding(NW, DIM).to(DEV)
    wout_emb = torch.nn.Embedding(NW, DIM).to(DEV)
    torch.nn.init.uniform_(win_emb.weight, -0.5 / DIM, 0.5 / DIM); torch.nn.init.zeros_(wout_emb.weight)
    x, y = skipgram_pairs(dtr, wtr, WIN)
    log(f'[{kind}] word2vec 쌍 {len(x):,}')
    sgns(win_emb, wout_emb, x, y, noise, EP_W2V, list(win_emb.parameters()) + list(wout_emb.parameters()), desc=f'{kind} w2v')
    # PV-DBOW 학습 (2025) : 문서 벡터 + 출력 단어 벡터 (word2vec 출력으로 초기화)
    n_tr = int(dtr.max()) + 1
    demb = torch.nn.Embedding(n_tr, DIM).to(DEV)
    torch.nn.init.uniform_(demb.weight, -0.5 / DIM, 0.5 / DIM)
    sgns(demb, wout_emb, dtr, wtr, noise, EP_DOC, list(demb.parameters()) + list(wout_emb.parameters()), lr=0.02, desc=f'{kind} PV-DBOW')
    wout_emb.weight.requires_grad_(False)

    def infer(df):
        dd, ww = doc_words(df, kind)
        e = torch.nn.Embedding(int(dd.max()) + 1, DIM).to(DEV)
        torch.nn.init.uniform_(e.weight, -0.5 / DIM, 0.5 / DIM)
        sgns(e, wout_emb, dd, ww, noise, EP_INF, list(e.parameters()), lr=0.05, desc=f'{kind} 추론')
        return e.weight.detach().cpu().numpy()

    VEC[f'doc2vec_{kind}'] = {2025: infer(tr), 2026: infer(te)}
    if kind == 'mix':
        W_IN = win_emb.weight.detach().cpu().numpy()
        W_OUT = wout_emb.weight.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# 2. 비교 기준 벡터
# ---------------------------------------------------------------------------
def bag(df, col, n):
    m = np.zeros((df['doc'].max() + 1, n))
    np.add.at(m, (df['doc'].to_numpy(), df[col].to_numpy()), 1)
    return m


for y, df in ((2025, tr), (2026, te)):
    df['ptc'] = df['pt'] * 12 + df['count']
    tf = bag(df, 'tok', C.VOCAB)
    VEC.setdefault('구종비율', {})[y] = bag(df, 'pt', C.N_PT) / tf.sum(1, keepdims=True)
    VEC.setdefault('구종×카운트비율', {})[y] = bag(df, 'ptc', C.N_PT * 12) / tf.sum(1, keepdims=True)
    VEC.setdefault('토큰빈도', {})[y] = tf / tf.sum(1, keepdims=True)
    VEC.setdefault('word2vec평균', {})[y] = (tf @ W_IN[:C.VOCAB]) / tf.sum(1, keepdims=True)



def blockz(v):
    """시즌 전체 경기로 표준화 후 1/sqrt(차원) 가중 -> 결합 시 블록 비중을 같게 (라벨 미사용)"""
    return (v - v.mean(0)) / (v.std(0) + 1e-9) / np.sqrt(v.shape[1])


for y in (2025, 2026):
    VEC.setdefault('구종비율+doc2vec_mix', {})[y] = np.hstack([blockz(VEC['구종비율'][y]), blockz(VEC['doc2vec_mix'][y])])
    VEC.setdefault('구종비율+doc2vec_inter', {})[y] = np.hstack([blockz(VEC['구종비율'][y]), blockz(VEC['doc2vec_inter'][y])])

# LDA : 경기 = 스타일 토픽 혼합 (2025 로 적합, 2026 변환)
K_TOPIC = 8
lda = LatentDirichletAllocation(n_components=K_TOPIC, random_state=C.SEED, learning_method='batch', max_iter=10 if SMOKE else 30, n_jobs=-1)
lda.fit(bag(tr, 'tok', C.VOCAB))
VEC['LDA토픽'] = {y: lda.transform(bag(df, 'tok', C.VOCAB)) for y, df in ((2025, tr), (2026, te))}
comp = lda.components_ / lda.components_.sum(1, keepdims=True)
lg_tok = bag(tr, 'tok', C.VOCAB).sum(0); lg_tok /= lg_tok.sum()
rows = []
for k in range(K_TOPIC):
    lift = comp[k] / np.maximum(lg_tok, 1e-9)
    top = np.argsort(-(comp[k] * np.log(np.maximum(lift, 1e-9))))[:10]
    rows.append({'토픽': k, '비중(2026 평균)': VEC['LDA토픽'][2026][:, k].mean(),
                 '대표 토큰(리그 대비 특이)': ', '.join(f'{C.tok_name(t)}({lift[t]:.1f}x)' for t in top)})
save(pd.DataFrame(rows), 'lda_topics.csv', index=False)
log('LDA 토픽 저장')

# 문서 메타
META = {}
for y, df in ((2025, tr), (2026, te)):
    m = df.groupby('doc').agg(pitcher=('pitcher', 'first'), game_date=('game_date', 'first'), n=('tok', 'size'), p_hand=('p_hand', 'first'))
    m['first_half'] = pd.to_datetime(m['game_date']) < pd.to_datetime(df['game_date']).quantile(0.5)
    META[y] = m.sort_index()
np.savez_compressed(os.path.join(C.CACHE, f'p1_vectors{"_smoke" if SMOKE else ""}.npz'),
                    **{f'{k}_{y}': v for k, d in VEC.items() for y, v in d.items()},
                    **{f'meta_{y}_{c}': META[y][c].to_numpy() for y in META for c in ('pitcher', 'n')})


# ---------------------------------------------------------------------------
# 3. 저자 식별 · 안정성
# ---------------------------------------------------------------------------
def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def season_vec(V, meta, mask):
    """투수별 시즌 벡터 = 해당 경기 벡터 평균"""
    s = pd.DataFrame(V[meta.index[mask]], index=meta['pitcher'][mask].to_numpy())
    return s.groupby(level=0).mean(), meta['pitcher'][mask].value_counts()


def standardize(ref, *others):
    mu, sd = ref.mean(0), ref.std(0) + 1e-9
    return [(x - mu) / sd for x in (ref,) + others]


auth_rows, stab_rows, rank_cache, half_hit, year_hit = [], [], {}, {}, {}
m26 = META[2026]
n1 = m26[m26['first_half']]['pitcher'].value_counts()
n2 = m26[~m26['first_half']]['pitcher'].value_counts()
cand = np.array(sorted(set(n1[n1 >= MIN_G].index) & set(n2.index)))
qmask = (~m26['first_half']) & m26['pitcher'].isin(cand) & (m26['n'] >= MIN_PITCH)
qmeta = m26[qmask]
log(f'저자 식별 : 후보 투수 {len(cand)} | 쿼리 경기 {len(qmeta):,}')
starter = (qmeta['n'] >= 50).to_numpy()
for name, V in VEC.items():
    V26 = V[2026]
    ref, _ = season_vec(V26, m26, (m26['first_half'] & m26['pitcher'].isin(cand)).to_numpy())
    ref = ref.loc[cand].to_numpy()
    q = V26[qmeta.index]
    ref_s, q_s = standardize(ref, q)
    sim = unit(q_s) @ unit(ref_s).T
    true = np.searchsorted(cand, qmeta['pitcher'].to_numpy())
    rank = (sim > sim[np.arange(len(q)), true][:, None]).sum(1) + 1
    rank_cache[name] = rank
    for sub, mk in (('전체', np.ones(len(q), bool)), ('선발형(50구+)', starter), ('불펜형(<50구)', ~starter)):
        row = {'방법': name, '표본': sub, '쿼리': int(mk.sum()), '후보': len(cand)}
        for k in (1, 5, 10):
            hit = (rank[mk] <= k).astype(float)
            bt = C.boot_mean(hit, qmeta['pitcher'].to_numpy()[mk], B)
            row[f'top{k}'], row[f'top{k}_lo'], row[f'top{k}_hi'] = hit.mean(), *C.ci(bt)
        row['중앙순위'] = np.median(rank[mk])
        auth_rows.append(row)
auth = pd.DataFrame(auth_rows)
auth = pd.concat([auth, pd.DataFrame([{'방법': '무작위', '표본': '전체', '쿼리': len(qmeta), '후보': len(cand),
                                         'top1': 1 / len(cand), 'top5': 5 / len(cand), 'top10': 10 / len(cand)}])], ignore_index=True)
save(auth, 'authorship.csv', index=False)
for r in auth[auth['표본'] == '전체'].itertuples():
    log(f'  저자 식별 {r.방법:>14}: top1 {r.top1:.3f} top5 {r.top5:.3f} top10 {r.top10:.3f}')
# 차이 CI : doc2vec_mix − 각 기준 (top1)
for top, base in (('doc2vec_mix', '구종비율'), ('doc2vec_mix', '토큰빈도'), ('doc2vec_mix', 'word2vec평균'), ('doc2vec_mix', 'LDA토픽'),
                  ('doc2vec_mix', 'doc2vec_inter'), ('구종비율+doc2vec_mix', '구종비율'), ('구종비율+doc2vec_inter', '구종비율+doc2vec_mix')):
    for k in (1, 10):
        d = (rank_cache[top] <= k).astype(float) - (rank_cache[base] <= k)
        bt = C.boot_mean(d, qmeta['pitcher'].to_numpy(), B)
        stab_rows.append({'검증': f'저자 식별 top{k} 차이', '방법': f'{top} − {base}', '값': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})

# 안정성 1 : 2026 전반기 vs 후반기 시즌 벡터의 k=10 이웃 겹침
KNN = 10
both = np.array(sorted(set(n1[n1 >= MIN_G].index) & set(n2[n2 >= MIN_G].index)))
log(f'안정성 : 전·후반기 각 {MIN_G}경기 이상 투수 {len(both)}')


def knn(X, k):
    S = unit(X) @ unit(X).T
    np.fill_diagonal(S, -np.inf)
    return np.argsort(-S, 1)[:, :k]


for name, V in VEC.items():
    V26 = V[2026]
    a, _ = season_vec(V26, m26, m26['first_half'].to_numpy())
    b, _ = season_vec(V26, m26, (~m26['first_half']).to_numpy())
    a, b = standardize(a.loc[both].to_numpy(), b.loc[both].to_numpy())
    na, nb = knn(a, KNN), knn(b, KNN)
    ov = np.array([len(set(na[i]) & set(nb[i])) / KNN for i in range(len(both))])
    bt = C.boot_mean(ov, both, B)
    stab_rows.append({'검증': f'전·후반기 k={KNN} 이웃 겹침', '방법': name, '값': ov.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
    # 교차 반기 자기 일치 : 후반기 벡터의 최근접이 전반기 자기 자신인 비율
    S = unit(b) @ unit(a).T
    self_top1 = (S.argmax(1) == np.arange(len(both))).astype(float)
    half_hit[name] = self_top1
    bt = C.boot_mean(self_top1, both, B)
    stab_rows.append({'검증': '전→후반기 자기 일치 top1', '방법': name, '값': self_top1.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
# 안정성 2 : 2025 시즌 벡터 -> 2026 시즌 벡터 자기 일치 (투수당 각 시즌 MIN_G*2 경기 이상)
c25 = META[2025]['pitcher'].value_counts(); c26 = m26['pitcher'].value_counts()
yy = np.array(sorted(set(c25[c25 >= 2 * MIN_G].index) & set(c26[c26 >= 2 * MIN_G].index)))
for name, V in VEC.items():
    a, _ = season_vec(V[2025], META[2025], np.ones(len(META[2025]), bool))
    b, _ = season_vec(V[2026], m26, np.ones(len(m26), bool))
    a, b = standardize(a.loc[yy].to_numpy(), b.loc[yy].to_numpy())
    S = unit(b) @ unit(a).T
    hit = (S.argmax(1) == np.arange(len(yy))).astype(float)
    year_hit[name] = hit
    bt = C.boot_mean(hit, yy, B)
    stab_rows.append({'검증': f'2025→2026 자기 일치 top1 (투수 {len(yy)})', '방법': name, '값': hit.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
for lab, H, ids in (('전→후반기 자기 일치 top1 차이', half_hit, both), ('2025→2026 자기 일치 top1 차이', year_hit, yy)):
    for top, base in (('doc2vec_mix', '구종비율'), ('doc2vec_mix', '토큰빈도'), ('구종비율+doc2vec_mix', '구종비율'), ('doc2vec_inter', 'doc2vec_mix')):
        d = H[top] - H[base]
        bt = C.boot_mean(d, ids, B)
        stab_rows.append({'검증': lab, '방법': f'{top} − {base}', '값': d.mean(), 'lo': C.ci(bt)[0], 'hi': C.ci(bt)[1]})
stab = pd.DataFrame(stab_rows)
save(stab, 'stability.csv', index=False)
for r in stab.itertuples():
    log(f'  {r.검증} | {r.방법}: {C.fmt_ci(r.값, r.lo, r.hi, 3)}')

# ---------------------------------------------------------------------------
# 4. 패턴 유사 투수 (2026 시즌 배합 벡터 코사인 Top-10) · 스타일 지도 · 토큰 군집
# ---------------------------------------------------------------------------
c26_ok = c26[c26 >= MIN_G].index.to_numpy()
sv, _ = season_vec(VEC['doc2vec_mix'][2026], m26, m26['pitcher'].isin(c26_ok).to_numpy())
X = unit(standardize(sv.to_numpy())[0])
S = X @ X.T
np.fill_diagonal(S, -np.inf)
nb = np.argsort(-S, 1)[:, :10]
sim_rows = [{'pitcher': sv.index[i], 'rank': r + 1, 'similar': sv.index[j], 'cos': S[i, j]} for i in range(len(sv)) for r, j in enumerate(nb[i])]
save(pd.DataFrame(sim_rows), 'pattern_similar_2026.csv', index=False)

hand = m26.groupby('pitcher')['p_hand'].first().reindex(sv.index).to_numpy()
mix = pd.DataFrame(VEC['구종비율'][2026][m26.index], index=m26['pitcher']).groupby(level=0).mean().reindex(sv.index)
xy = PCA(2, random_state=C.SEED).fit_transform(X)
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
for h, lab, col in ((0, '우투', '#3B6FB6'), (1, '좌투', '#D1495B')):
    ax[0].scatter(xy[hand == h, 0], xy[hand == h, 1], s=10, alpha=0.6, c=col, label=lab)
ax[0].legend(); ax[0].set_title('스타일 지도 (2026 배합 벡터 PCA) — 투구손')
sc = ax[1].scatter(xy[:, 0], xy[:, 1], s=10, c=mix[0].to_numpy(), cmap='viridis')
plt.colorbar(sc, ax=ax[1], label='포심(FF) 비율'); ax[1].set_title('같은 지도 — 포심 비율')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'style_map_2026.png'), dpi=120); plt.close(fig)

used = np.where(bag(tr, 'tok', C.VOCAB).sum(0) >= 200)[0]
e2 = PCA(2, random_state=C.SEED).fit_transform(W_IN[used])
fig, ax = plt.subplots(figsize=(8, 7))
cmap = plt.get_cmap('tab10')
for p in range(C.N_PT):
    m = (used // (C.N_ZONE * C.N_VBIN)) == p
    ax.scatter(e2[m, 0], e2[m, 1], s=14, color=cmap(p), label=C.PT_GROUPS[p])
ax.legend(ncol=2, fontsize=8); ax.set_title('word2vec 투구 토큰 임베딩 (PCA, 구종 색)')
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'token_embedding.png'), dpi=120); plt.close(fig)
log('끝')
