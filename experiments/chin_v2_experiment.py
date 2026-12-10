"""
CHIN v2 단계 실험 (v1.0 → v1.1 → v2.0) vs LGBM v4 · HOF-Net-R P4 — 제안서 docs/proposals/CHIN_v2_구위모델_개발제안서_261210.md

실행 : python experiments/chin_v2_experiment.py --part synth|real [--smoke] [--device auto|cpu|cuda|mps] [--threads 8]
                                                [--stages main,E01,E02,E04a,E04b]
       synth : 합성 SCM (회전수 기울기 부호 역전 + 4차 맥락항, null 대조, 강·약 신호) 복원 점검 -> outputs/chin_v2/synth_*.csv
       real  : 2025 실데이터 (hofnet_r_experiment.py 와 같은 캐시 · split · 변수 14개 · 구위 지표) -> outputs/chin_v2/*.csv, summary.json
       --smoke  : 표본 축소 · 2 epoch 코드 점검 (출력 outputs/chin_v2/smoke/)
       --device : auto = CUDA → MPS → CPU 순으로 쓸 수 있는 장치 (chin_v2.pick_device). 학습 텐서는 장치에 한 번만 올린다
단계 : main (주효과만) · E01 v1.0 (+2차) · E02 v1.1 (+저랭크 3차) · E04a v2.0 (E02 + 맥락 게이트) · E04b v2.0 3차 대체형 (E01 + 게이트)
규칙 : seed 42 단일 (시드 앙상블·공유 앙상블 없음). 정칙화 격자는 holdout(es) 에서만 고른다. 2026 은 평가에만 쓴다
비교 : LGBM v4 = 데이터 기준 모델 models/v4 그대로 (tr+es 로 학습됨), HOF-Net-R P4 seed 42 = 웹 기본(실제 운영) 모델 = outputs/hofnet_r/hofnet_r_seed42.pt (재학습 없음). CHIN 은 tr 학습 · es early stopping
"""
import _root  # noqa: F401  프로젝트 루트 기준으로 실행 (experiments/_root.py)
import argparse, json, os, sys, time, warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count()))
import joblib
import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chin_v2 as cv  # noqa: E402

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument('--part', choices=['synth', 'real'], required=True)
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
ap.add_argument('--stages', default='main,E01,E02,E04a,E04b')
ARGS = ap.parse_args()
SMOKE = ARGS.smoke
SEED = 42
EPOCHS = 2 if SMOKE else 30
STAGES = ARGS.stages.split(',')
OUT = os.path.join('outputs', 'chin_v2', 'smoke') if SMOKE else os.path.join('outputs', 'chin_v2')
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, f'{ARGS.part}_log.txt'), 'a', encoding='utf-8')


def log(*a):
    s = f'[{time.time() - T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


log('시작', vars(ARGS))
DEV, DEV_INFO = cv.pick_device(ARGS.device, ARGS.threads, log=log)

# 단계별 구조 · 정칙화 격자 (격자는 holdout 에서만 선택)
CFG = {'main': dict(use_pair=False, use_triple=False, use_gate=False),
       'E01': dict(use_pair=True, use_triple=False, use_gate=False),
       'E02': dict(use_pair=True, use_triple=True, use_gate=False),
       'E04a': dict(use_pair=True, use_triple=True, use_gate=True),
       'E04b': dict(use_pair=True, use_triple=False, use_gate=True)}
INIT = {'E04a': 'E02', 'E04b': 'E01'}
LAM_S = 1e-3
GRID_INT = [1e-2] if SMOKE else [1e-3, 1e-2, 1e-1]     # 2차 λ, 3차 = 3λ
GRID_GATE = [1e-2] if SMOKE else [1e-3, 1e-2]          # 게이트 크기 λ_c (직교화 λ_o = 0.1 고정)


def lam_for(stage, l_int, l_gate=None):
    lam = {'s': LAM_S, 'o2': l_int, 'o3': 3 * l_int}
    if l_gate is not None:
        lam.update(c=l_gate, o=0.1)
    return lam


def train_stages(basis, tr, es, stages, log_fn, epochs=EPOCHS, grid_int=None, grid_gate=None, tag=''):
    """단계별 학습. 반환 : models{stage}, info{stage}, hist list"""
    grid_int = grid_int or GRID_INT
    grid_gate = grid_gate or GRID_GATE
    models, info, hist = {}, {}, []
    need = list(dict.fromkeys(sum([[INIT[s], s] if s in INIT else [s] for s in stages], [])))
    for st in need:
        t0 = time.time()
        best = (float('inf'), None, None)
        if st in INIT:
            grid = [(None, g) for g in grid_gate]
        elif st == 'main':
            grid = [(0.0, None)]
        else:
            grid = [(l, None) for l in grid_int]
        for l_int, l_gate in grid:
            if st in INIT:
                base = models[INIT[st]]
                m = cv.CHIN(basis, **CFG[st], seed=SEED)
                m.load_state_dict(base.state_dict(), strict=False)    # 정적 항은 이전 단계에서 시작
                lam = lam_for(st, info[INIT[st]]['lam_int'], l_gate)
                _, h1 = cv.fit(m, tr, es, lam, DEV, params=m.gate_params(), lr=1e-3, epochs=epochs, seed=SEED, log=log_fn, tag=f'{tag}{st} λc={l_gate} gate')
                es_mse, h2 = cv.fit(m, tr, es, lam, DEV, lr=3e-4, epochs=epochs, seed=SEED, log=log_fn, tag=f'{tag}{st} λc={l_gate} joint')
                h = h1 + h2
            else:
                m = cv.CHIN(basis, **CFG[st], seed=SEED)
                lam = lam_for(st, l_int)
                es_mse, h = cv.fit(m, tr, es, lam, DEV, epochs=epochs, seed=SEED, log=log_fn, tag=f'{tag}{st} λ={l_int}')
            for r in h:
                r.update(stage=st, lam_int=l_int, lam_gate=l_gate)
            hist += h
            log_fn(f'{tag}{st} λ={l_int} λc={l_gate} holdout MSE(표준화) {es_mse:.5f}')
            if es_mse < best[0]:
                best = (es_mse, m, (l_int, l_gate))
        es_mse, m, (l_int, l_gate) = best
        models[st] = m
        info[st] = {'holdout_mse_std': es_mse, 'lam_int': l_int if l_int is not None else info[INIT[st]]['lam_int'], 'lam_gate': l_gate,
                    'params': cv.n_params(m), 'train_sec_total': time.time() - t0, 'peak_gb': max([r['peak_gb'] for r in hist if r['stage'] == st], default=np.nan)}
        log_fn(f'{tag}{st} 선택', info[st])
    return {s: models[s] for s in stages}, {s: info[s] for s in stages}, hist


# ===========================================================================
# 단위 점검 (제안서 A.4 일부)
# ===========================================================================
def unit_checks():
    g = torch.Generator().manual_seed(SEED)
    n, p = 4000, 6
    X = torch.randn(n, p, generator=g)
    X[:, 3] = (torch.rand(n, generator=g) * 360 - 180) / 104      # 회전축 (도 → 표준화, mean 180 · std 104)
    X[:, 5] = (torch.rand(n, generator=g) < 0.6).float()
    M = torch.zeros(n, p); M[:50, 1] = 1
    kinds = [cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.CIRC, cv.SPLINE, cv.CAT]
    basis = cv.BasisBank(X, M, kinds, circ_ms={3: (180.0, 104.0)})
    m = cv.CHIN(basis, rank=4, use_pair=True, use_triple=True, use_gate=True, seed=SEED)
    with torch.no_grad():
        m.gate_mlp[-1].weight.normal_(0, 0.5)      # 게이트가 실제로 움직이게
        m.a2.normal_(0, 0.2); m.a3.normal_(0, 0.2); m.main.normal_(0, 0.2)
    m.eval()
    res = {}
    with torch.no_grad():
        f_all = m(X[:300], M[:300])
        f_small = torch.cat([m(X[i:min(i + 7, 300)], M[i:min(i + 7, 300)]) for i in range(0, 300, 7)])
        perm = torch.randperm(300, generator=g)
        f_perm = m(X[:300][perm], M[:300][perm])
        res['배치 크기 불변 (최대 차이)'] = float((f_all - f_small).abs().max())
        res['배치 순서 불변 (최대 차이)'] = float((f_all[perm] - f_perm).abs().max())
        # 쌍별 게이트 : (0,1) 쌍 게이트는 x0 · x1 을 바꿔도 불변, x2 를 바꾸면 변함
        b = m.basis(X[:300], M[:300]); g0 = m.gate(b)[:, 0]
        X2 = X[:300].clone(); X2[:, 0] += 1.3; X2[:, 1] -= 0.7
        g1 = m.gate(m.basis(X2, M[:300]))[:, 0]
        X3 = X[:300].clone(); X3[:, 2] += 1.3
        g2 = m.gate(m.basis(X3, M[:300]))[:, 0]
        res['게이트 (j,k) 변경 불변 (최대 차이)'] = float((g0 - g1).abs().max())
        res['게이트 다른 변수 변경 시 변화 (최대 차이, > 0)'] = float((g0 - g2).abs().max())
        # 회전축 0° / 360° 연속
        Xa, Xb = X[:50].clone(), X[:50].clone()
        Xa[:, 3] = (0.0 - 180) / 104; Xb[:, 3] = (360.0 - 180) / 104
        res['회전축 0°/360° 연속 (최대 차이)'] = float((m(Xa, M[:50]) - m(Xb, M[:50])).abs().max())
        # 합산 재현
        o = m(X[:300], M[:300], parts=True)
        s = m.bias + o['main'].sum(1) + o['pair'].sum(1) + o['triple'].sum(1) + o['ctx']
        res['항 합산 재현 (최대 차이)'] = float((s - o['f']).abs().max())
    # autograd vs 중앙 유한차분 (float64)
    md = cv.CHIN(cv.BasisBank(X.double(), M.double(), kinds, circ_ms={3: (180.0, 104.0)}).double(), rank=4, use_pair=True, use_triple=True,
                 use_gate=True, seed=SEED).double()
    md.load_state_dict({k: v.double() if v.is_floating_point() else v for k, v in m.state_dict().items()})
    md.eval()
    x = X[:200].double().clone()
    mm = M[:200].double()
    xs = x.clone().requires_grad_(True)
    gr, = torch.autograd.grad(md(xs, mm).sum(), xs)
    h = 1e-5
    fd = torch.stack([(md(x + h * torch.eye(p, dtype=x.dtype)[j], mm) - md(x - h * torch.eye(p, dtype=x.dtype)[j], mm)) / (2 * h) for j in range(p - 1)], 1)
    res['autograd vs 유한차분 (최대 상대 차이)'] = float(((gr[:, :p - 1] - fd).abs().max() / fd.abs().max()).detach())
    # CPU vs 장치 순전파
    if DEV.type != 'cpu':
        md2 = cv.CHIN(cv.BasisBank(X, M, kinds, circ_ms={3: (180.0, 104.0)}), rank=4, use_pair=True, use_triple=True, use_gate=True, seed=SEED)
        md2.load_state_dict(m.state_dict()); md2.to(DEV).eval()
        with torch.no_grad():
            fd_ = md2(X[:1000].to(DEV), M[:1000].to(DEV)).cpu()
            fc_ = m(X[:1000], M[:1000])
        res[f'CPU vs {DEV.type} 순전파 (최대 차이)'] = float((fd_ - fc_).abs().max())
    ok = {
        '배치 크기 불변 (최대 차이)': res['배치 크기 불변 (최대 차이)'] < 1e-5,
        '배치 순서 불변 (최대 차이)': res['배치 순서 불변 (최대 차이)'] < 1e-5,
        '게이트 (j,k) 변경 불변 (최대 차이)': res['게이트 (j,k) 변경 불변 (최대 차이)'] < 1e-6,
        '게이트 다른 변수 변경 시 변화 (최대 차이, > 0)': res['게이트 다른 변수 변경 시 변화 (최대 차이, > 0)'] > 1e-4,
        '회전축 0°/360° 연속 (최대 차이)': res['회전축 0°/360° 연속 (최대 차이)'] < 1e-4,
        '항 합산 재현 (최대 차이)': res['항 합산 재현 (최대 차이)'] < 1e-4,
        'autograd vs 유한차분 (최대 상대 차이)': res['autograd vs 유한차분 (최대 상대 차이)'] < 1e-4,
    }
    if DEV.type != 'cpu':
        ok[f'CPU vs {DEV.type} 순전파 (최대 차이)'] = res[f'CPU vs {DEV.type} 순전파 (최대 차이)'] < 1e-4
    log('단위 점검', json.dumps(res, ensure_ascii=False))
    assert all(ok.values()), f'단위 점검 실패 : {[k for k, v in ok.items() if not v]}'
    return res


UNIT = unit_checks()

# ===========================================================================
# 합성 SCM
# ===========================================================================
if ARGS.part == 'synth':
    COLS = ['U', 'S', 'A', 'V', 'H', 'E1', 'E2', 'E3', 'hand']
    KINDS = [cv.SPLINE, cv.SPLINE, cv.CIRC, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.CAT]
    iU, iS, iA, iV, iH = 0, 1, 2, 3, 4

    def q_true(U, S, A, V, H, E1, hand, null):
        a = A * (np.pi / 180) if isinstance(A, np.ndarray) else A * (torch.pi / 180)
        tanh, sin, cos = (np.tanh, np.sin, np.cos) if isinstance(A, np.ndarray) else (torch.tanh, torch.sin, torch.cos)
        base = 0.5 * U + 0.3 * V + 0.2 * H + 0.1 * hand + 0.2 * tanh(E1)
        if null:
            return base + 0.3 * S + 0.2 * sin(a)
        return base + S * (0.6 * cos(a) + 0.4 * V * sin(a) - 0.3 * H * cos(a)) + 0.4 * S * V * sin(a) * tanh(U)

    def make(n, rng):
        U, S, E2, E3 = (rng.standard_normal(n) for _ in range(4))
        A = rng.uniform(0, 360, n)
        a = A * np.pi / 180
        V = 0.8 * S * np.cos(a) + 0.3 * U + 0.5 * rng.standard_normal(n)
        H = 0.8 * S * np.sin(a) + 0.2 * U + 0.5 * rng.standard_normal(n)
        E1 = 0.5 * U + np.sqrt(0.75) * rng.standard_normal(n)        # 종속 입력
        hand = (rng.uniform(size=n) < 0.7).astype(float)
        return np.column_stack([U, S, A, V, H, E1, E2, E3, hand])

    rng = np.random.default_rng(SEED)
    n_tr, n_es, n_te = (20000, 4000, 6000) if SMOKE else (150000, 15000, 30000)
    raw = {k: make(n, rng) for k, n in (('tr', n_tr), ('es', n_es), ('te', n_te))}
    mu, sd = raw['tr'][:, :8].mean(0), raw['tr'][:, :8].std(0)

    def z(R):
        Z = R.copy(); Z[:, :8] = (R[:, :8] - mu) / sd
        return torch.tensor(Z, dtype=torch.float32), torch.zeros(len(R), R.shape[1])

    def qt(R, null):
        return q_true(R[:, iU], R[:, iS], R[:, iA], R[:, iV], R[:, iH], R[:, 5], R[:, 8], null)

    def q_true_z(Zt, null):
        """표준화 입력 z 의 함수로 쓴 참함수 (torch, 기울기용)"""
        x = Zt[:, :8] * torch.tensor(sd, dtype=Zt.dtype) + torch.tensor(mu, dtype=Zt.dtype)
        return q_true(x[:, iU], x[:, iS], x[:, iA], x[:, iV], x[:, iH], x[:, 5], Zt[:, 8], null)

    Xtr, Mtr = z(raw['tr']); Xes, Mes = z(raw['es']); Xte, Mte = z(raw['te'])
    basis = cv.BasisBank(Xtr, Mtr, KINDS, circ_ms={iA: (float(mu[iA]), float(sd[iA]))})
    rows, hist_all = [], []
    for null in (False, True):
        for r2 in (0.5, 0.03):
            cond = f"{'null' if null else '상호작용'} R²={r2}"
            q = {k: qt(R, null) for k, R in raw.items()}
            noise_sd = np.sqrt(q['tr'].var() * (1 - r2) / r2)
            y = {k: -q[k] + noise_sd * rng.standard_normal(len(q[k])) for k in q}
            ym, ys = y['tr'].mean(), y['tr'].std()
            yt = {k: torch.tensor((y[k] - ym) / ys, dtype=torch.float32) for k in y}
            tr = (Xtr.to(DEV), Mtr.to(DEV), yt['tr'].to(DEV))
            es = (Xes.to(DEV), Mes.to(DEV), yt['es'].to(DEV))
            models, info, hist = train_stages(basis, tr, es, STAGES, log, grid_int=[1e-2], grid_gate=[1e-2], tag=f'[{cond}] ')
            for h_ in hist:
                h_['condition'] = cond
            hist_all += hist
            # 참 기울기 · 참 상호작용 (z 단위)
            zt = Xte.double().clone().requires_grad_(True)
            w_true = torch.autograd.grad(q_true_z(zt, null).sum(), zt)[0].numpy()
            d = 0.5
            Xd = {}
            for key, shift in (('0', []), ('S', [iS]), ('V', [iV]), ('SV', [iS, iV])):
                Z_ = Xte.double().clone()
                for j in shift:
                    Z_[:, j] += d
                Xd[key] = Z_
            with torch.no_grad():
                qd = {k: q_true_z(v, null).numpy() for k, v in Xd.items()}
            I_true = qd['SV'] - qd['S'] - qd['V'] + qd['0']
            qte = q['te']
            for st, m in models.items():
                f, parts = cv.predict(m, Xte, Mte, parts=True)
                qhat = -(f * ys + ym)
                w = cv.grad_q(m, Xte, Mte) * ys                     # q = −(f·ys + ym)
                big = np.abs(w_true[:, iS]) > 0.25 * np.abs(w_true[:, iS]).std() if not null else np.ones(len(w), bool)
                fd = {k: -(cv.predict(m, v.float(), Mte) * ys + ym) for k, v in Xd.items()}
                I_hat = fd['SV'] - fd['S'] - fd['V'] + fd['0']
                inter = sum(parts.get(k, 0) for k in ('pair', 'triple', 'ctx'))
                rows.append({'조건': cond, 'stage': st, '함수 RMSE / sd(q*)': float(np.sqrt(np.mean((qhat - qte) ** 2)) / qte.std()),
                             '예측 R² (관측 y)': float(1 - np.mean((-qhat - y['te']) ** 2) / y['te'].var()),
                             '회전수 기울기 상관': float(np.corrcoef(w[:, iS], w_true[:, iS])[0, 1]),
                             '회전수 기울기 부호 정확도': float((np.sign(w[big, iS]) == np.sign(w_true[big, iS])).mean()),
                             '회전수 기울기 부호 역전 비율 (참)': float((w_true[:, iS] < 0).mean()),
                             '혼합 차분 I(S,V) 상관': float(np.corrcoef(I_hat, I_true)[0, 1]) if I_true.std() > 1e-9 else np.nan,
                             '혼합 차분 I(S,V) RMSE / sd(q*)': float(np.sqrt(np.mean((I_hat - I_true) ** 2)) / qte.std()),
                             '상호작용 항 분산 비중': float(np.var(inter) / np.var(f)) if st != 'main' else 0.0,
                             'params': info[st]['params'], 'train_sec': info[st]['train_sec_total'], 'peak_gb': info[st]['peak_gb']})
                log('합성', cond, st, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k not in ('조건', 'stage')})
    synth = pd.DataFrame(rows)
    save(synth, 'synth_results.csv', index=False)
    save(pd.DataFrame(hist_all), 'synth_train_history.csv', index=False)
    json.dump({'unit': UNIT, 'device': DEV_INFO, 'smoke': SMOKE, 'total_sec': time.time() - T0},
              open(os.path.join(OUT, 'synth_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    log('합성 결과\n' + synth.round(4).to_string())
    log('끝')
    raise SystemExit

# ===========================================================================
# 실데이터 1. 데이터 (hofnet_r_experiment.py 1절과 같은 캐시 · split · 변수)
# ===========================================================================
import stuff_pipeline as sp  # noqa: E402
import stuff_model as sm  # noqa: E402
import export_web_data as ew  # noqa: E402
import hof_net as hn  # noqa: E402
import hof_net_r as hr  # noqa: E402

CACHE = os.path.join('outputs', 'vaa_exp', 'cache')
num = lambda s: s.to_numpy('float64', na_value=np.nan)
v4 = sm.load_model(os.path.join('models', 'v4'))
v4_scaler = joblib.load(os.path.join('models', 'v4', 'stage4_stuff_scaler.joblib'))
FEATS = list(v4.features)
NUM = [f for f in FEATS if f not in sp.STUFF_CAT_FEATURES]
CAT = [c for c in sp.STUFF_CAT_FEATURES if c in FEATS]
WEB = ['pa_event', 'is_swing', 'is_whiff', 'result', 'xwoba', 'plate_z_norm']
cols = sorted(set(v4.input_features) | {'pitcher', 'game_date', 'description', 'type', 'estimated_woba_using_speedangle', 'zone',
                                        'plate_x', 'waste'} | set(WEB))
fr = {}
for y in (2024, 2025, 2026):
    fr[y] = pd.read_parquet(os.path.join(CACHE, f'frame_{y}.parquet'), columns=cols + (['y3', 'split'] if y == 2025 else []))
    fr[y]['vaa_aa'] = v4.model_frame(fr[y][v4.input_features])['vaa_aa'].to_numpy()
valid_start = pd.Timestamp(pd.read_json(os.path.join(CACHE, 'meta.json'), typ='series')['valid_start'])
d25 = fr[2025]
is_tr = (d25['game_date'] < valid_start).to_numpy()
samp = d25[d25['y3'].notna()]
tr_rows, es_rows, va_rows = samp[samp['split'] == 'tr'], samp[samp['split'] == 'es'], samp[samp['split'] == 'va']
if SMOKE:
    tr_rows, es_rows, va_rows = tr_rows.sample(20000, random_state=SEED), es_rows.sample(4000, random_state=SEED), va_rows.sample(6000, random_state=SEED)
    fr = {y: d.sample(60000, random_state=SEED) for y, d in fr.items()}
    d25 = fr[2025]; is_tr = (d25['game_date'] < valid_start).to_numpy()
log('표본 train', len(tr_rows), 'holdout', len(es_rows), 'valid', len(va_rows), '변수', FEATS)

prep = hn.Prep(tr_rows, NUM, CAT)
T = lambda df: prep(df[FEATS])
XM = lambda df: cv.to_xm(*T(df))
y_tr, y_es, y_va = (r['y3'].to_numpy() for r in (tr_rows, es_rows, va_rows))
Y_MEAN, Y_STD = float(y_tr.mean()), float(y_tr.std())
ystd = lambda y: torch.tensor((y - Y_MEAN) / Y_STD, dtype=torch.float32)
(Xtr, Mtr), (Xes, Mes), (Xva, Mva) = XM(tr_rows), XM(es_rows), XM(va_rows)
KINDS = [cv.CIRC if f == 'spin_axis' else cv.SPLINE for f in NUM] + [cv.CAT] * len(CAT)
ia = NUM.index('spin_axis')
basis = cv.BasisBank(Xtr, Mtr, KINDS, circ_ms={ia: (float(prep.mean['spin_axis']), float(prep.std['spin_axis']))})
tr = (Xtr.to(DEV), Mtr.to(DEV), ystd(y_tr).to(DEV))
es = (Xes.to(DEV), Mes.to(DEV), ystd(y_es).to(DEV))
log('입력 텐서 장치', tr[0].device, '기저', KINDS)

# ===========================================================================
# 2. CHIN 단계 학습
# ===========================================================================
models, info, hist = train_stages(basis, tr, es, STAGES, log)
save(pd.DataFrame(hist), 'train_log.csv', index=False)
for st, m in models.items():
    torch.save({'state': m.state_dict(), 'cfg': CFG[st], 'info': info[st], 'num': NUM, 'cat': CAT, 'y_mean': Y_MEAN, 'y_std': Y_STD,
                'device': DEV_INFO}, os.path.join(OUT, f'chin_{st}_seed42.pt'))
# 게이트 하위 차수 중복 진단 (독립 기준 표본 = holdout 4096구)
overlap = {}
for st, m in models.items():
    if m.use_gate:
        with torch.no_grad():
            o = m(Xes[:4096].to(DEV), Mes[:4096].to(DEV), parts=True)
            overlap[st] = {'게이트 항 sd / 전체 f sd': float(o['ctx'].std() / o['f'].std()), '하위 차수(≤2) 중복 비율': float(cv.overlap_ratio(o))}
log('게이트 진단', overlap)

# ===========================================================================
# 3. 점 예측 · 비교군 (LGBM v4 데이터 기준 모델, HOF-Net-R P4 seed 42 = 웹 기본 운영 모델 체크포인트)
# ===========================================================================
preds_va = {'LGBM v4': v4.predict(va_rows[v4.input_features])}
ck = torch.load(os.path.join('outputs', 'hofnet_r', 'hofnet_r_seed42.pt'), map_location='cpu', weights_only=False)
assert ck['num'] == NUM and ck['cat'] == CAT and ck['cats'] == prep.cats, 'HOF-Net-R 변수·범주 불일치'
prep_h = hn.Prep.from_state(NUM, CAT, ck['mean'], ck['std'], ck['cats'])     # 체크포인트의 표준화 상수 (smoke 표본과 무관)
if not SMOKE:
    assert np.allclose(prep_h.mean, prep.mean[NUM]) and np.allclose(prep_h.std, prep.std[NUM]), 'HOF-Net-R 표준화 상수 불일치 (split 이 다름)'
T_h = lambda df: prep_h(df[FEATS])
va_t = T_h(va_rows)
hnet = hr.HOFNetR(len(NUM), prep.cat_cards); hnet.load_state_dict(ck['net']); hnet.to(DEV).eval()
zh = hr.ZIBHead(hnet.K * hnet.w.shape[1], hnet.d_r); zh.load_state_dict(ck['zib']); zh.to(DEV).eval()
preds_va['HOF-Net-R P4 (ZIB)'] = hr.zib_predict_net(hnet, zh, va_t, seed=SEED)['mean']
for st, m in models.items():
    preds_va[f'CHIN {st}'] = cv.predict(m, Xva, Mva) * Y_STD + Y_MEAN
point = pd.DataFrame({k: {'RMSE': float(np.sqrt(np.mean((y_va - v) ** 2))), 'R2': float(1 - np.mean((y_va - v) ** 2) / np.var(y_va))}
                      for k, v in preds_va.items()}).T
for st in models:
    point.loc[f'CHIN {st}', 'params'] = info[st]['params']
    point.loc[f'CHIN {st}', 'train_sec'] = info[st]['train_sec_total']
    point.loc[f'CHIN {st}', 'peak_gpu_gb'] = info[st]['peak_gb']
    point.loc[f'CHIN {st}', 'holdout_mse_std'] = info[st]['holdout_mse_std']
    point.loc[f'CHIN {st}', 'λ_int'] = info[st]['lam_int']
    point.loc[f'CHIN {st}', 'λ_gate'] = info[st]['lam_gate']
save(point, 'point_metrics.csv')
log('점 예측\n' + point.round(5).to_string())

# 투수 단위 cluster bootstrap : RMSE 차이 vs LGBM v4
rng = np.random.default_rng(SEED)
B = 200 if SMOKE else 1000
pit = va_rows['pitcher'].to_numpy()
upit, inv = np.unique(pit, return_inverse=True)
cnt = np.stack([np.bincount(rng.integers(0, len(upit), len(upit)), minlength=len(upit)) for _ in range(B)])
w = cnt[:, inv]
se = {k: (y_va - v) ** 2 for k, v in preds_va.items()}
ref = se['LGBM v4']
boot = {}
for k, s in se.items():
    if k == 'LGBM v4':
        continue
    d = np.sqrt((w * s).sum(1) / w.sum(1)) - np.sqrt((w * ref).sum(1) / w.sum(1))
    boot[k] = {'RMSE 차이 (모델 − LGBM)': float(np.sqrt(s.mean()) - np.sqrt(ref.mean())),
               '95% CI 하한': float(np.quantile(d, 0.025)), '95% CI 상한': float(np.quantile(d, 0.975))}
boot = pd.DataFrame(boot).T
save(boot, 'bootstrap_rmse.csv')
log('RMSE bootstrap\n' + boot.round(5).to_string())
del w

# ===========================================================================
# 4. 구위 점수 지표 (hofnet_experiment.py 4절 정의를 그대로 실행)
# ===========================================================================
_src = open('experiments/hofnet_experiment.py', encoding='utf-8').read()
exec(_src[_src.index('def within_corr'):_src.index('scalers, stuff_cols, rows = {}, {}, {}')])
T_season = {}


def season_pred(kind):
    out = {}
    for y in fr:
        X = fr[y]
        if kind == 'LGBM v4':
            out[y] = v4.predict(X[v4.input_features])
            continue
        if kind == 'HOF-Net-R P4 (ZIB)':
            out[y] = hr.zib_predict_net(hnet, zh, T_h(X), M=4, seed=SEED)['mean']
            continue
        if y not in T_season:
            T_season[y] = T(X)
        out[y] = cv.predict(models[kind.split()[-1]], *cv.to_xm(*T_season[y])) * Y_STD + Y_MEAN
    return out


stuff_rows, cand = [], {}
d26 = fr[2026]
raw_lgbm = None
for kind in ['LGBM v4', 'HOF-Net-R P4 (ZIB)'] + [f'CHIN {s}' for s in models]:
    pred = season_pred(kind)
    cand[kind] = pred[2025]
    sc = v4_scaler if kind == 'LGBM v4' else sp.StuffScaler().fit(pred[2025][is_tr & ~d25['waste'].to_numpy()])
    col = 's_cur'
    for y in fr:
        raw = sc.transform(pred[y]).astype('float32')
        fr[y]['raw_cur'] = raw
        fr[y][col] = pd.Series(raw, index=fr[y].index).where(~fr[y]['waste'])
    r = {'model': kind}
    r.update({f'검증 {a}': v for a, v in validity(fr[2025][~is_tr], col).items()})
    for y in (2024, 2026):
        b = buckets(fr[y], col)
        r[f'{y} BA 격차'] = b.loc['<40', 'ba'] - b.loc['60+', 'ba']
        r[f'{y} Whiff 격차'] = b.loc['60+', 'whiff'] - b.loc['<40', 'whiff']
    for a, b in [(2024, 2025), (2025, 2026)]:
        mm = pd.concat([pt_means(fr[a], col), pt_means(fr[b], col)], axis=1, join='inner')
        r[f'안정성 r(구위 {a}, 구위 {b})'] = mm.corr().iloc[0, 1]
        ww = pd.concat([pt_means(fr[a], col), pt_whiff(fr[b])], axis=1, join='inner')
        r[f'예측력 ρ(구위 {a}, whiff% {b})'] = stats.spearmanr(ww.iloc[:, 0], ww.iloc[:, 1]).statistic
    r['투수×구종 내 corr(점수, 높이 정규화)'] = within_corr(d26, col, 'plate_z_norm')
    r['투수×구종 내 corr(점수, |plate_x|)'] = within_corr(d26.assign(abs_x=d26['plate_x'].abs()), col, 'abs_x')
    rawc = d26['raw_cur']
    top = rawc >= rawc.quantile(0.99)
    ball, out_zone, hbp = d26['description'].isin(sp.BALL_DESC), d26['zone'] >= 11, d26['description'] == 'hit_by_pitch'
    r['사구 평균 점수 (raw)'] = float(rawc[hbp].mean())
    r['상위 1% 중 존 밖 볼 비율 (raw)'] = float((ball & out_zone)[top].mean())
    if kind == 'LGBM v4':
        raw_lgbm, pt_lgbm = rawc.to_numpy().copy(), pt_means(d26, col)
    else:
        r['LGBM v4 와의 투구별 점수 상관 (2026)'] = float(np.corrcoef(rawc, raw_lgbm)[0, 1])
        both = pd.concat([pt_means(d26, col), pt_lgbm], axis=1, join='inner')
        r['LGBM v4 와의 투수×구종 평균 상관 (2026)'] = float(both.corr().iloc[0, 1])
    stuff_rows.append(r)
    log('구위 지표', kind, round(r['검증 투수×구종 ρ(구위, whiff%)'], 4))
stuff = pd.DataFrame(stuff_rows).set_index('model')
save(stuff, 'stuff_metrics.csv')
log('구위 지표\n' + stuff.T.round(4).to_string())

# 검증 ρ(whiff) 투수 단위 cluster bootstrap (vs LGBM v4, CHIN 은 vs HOF-Net-R P4 도)
dv = fr[2025][~is_tr].copy()
dv['swing'], dv['whiff'] = dv['description'].isin(ew.SWING_DESC), dv['description'].isin(sp.WHIFF_DESC)
for k, v in cand.items():
    dv[k] = pd.Series(-v[~is_tr], index=dv.index).where(~dv['waste'])
pp = dv.groupby(['pitcher', 'pitch_type'], observed=True).agg(n=('swing', 'size'), sw=('swing', 'sum'), wh=('whiff', 'sum'),
                                                               **{k: (k, 'mean') for k in cand}).query('n >= 100').reset_index()
pp['wr'] = pp['wh'] / pp['sw']
pits = pp['pitcher'].unique()
grp = {p_: np.where(pp['pitcher'].to_numpy() == p_)[0] for p_ in pits}
pairs_cmp = [(k, 'LGBM v4') for k in cand if k != 'LGBM v4'] + [(k, 'HOF-Net-R P4 (ZIB)') for k in cand if k.startswith('CHIN')]
rb = {pc: [] for pc in pairs_cmp}
rho = lambda s, k: stats.spearmanr(s[k], s['wr']).statistic
for _ in range(B if len(pits) >= 10 else 0):
    s = pp.iloc[np.concatenate([grp[p_] for p_ in rng.choice(pits, len(pits))])]
    base = {k: rho(s, k) for k in cand}
    for a, b in pairs_cmp:
        rb[(a, b)].append(base[a] - base[b])
rho_boot = pd.DataFrame({f'{a} − {b}': {'ρ 차이': rho(pp, a) - rho(pp, b),
                                        '95% CI 하한': float(np.quantile(v, 0.025)) if v else np.nan,
                                        '95% CI 상한': float(np.quantile(v, 0.975)) if v else np.nan} for (a, b), v in rb.items()}).T
save(rho_boot, 'bootstrap_rho_whiff.csv')
log(f'ρ whiff bootstrap (투수×구종 {len(pp)}개)\n' + rho_boot.round(4).to_string())

# ===========================================================================
# 5. 해석 : 구종별 조건부 기울기 (외적 평가, 구종은 입력 아님) · 상위 상호작용 쌍
# ===========================================================================
va_nw = va_rows[~va_rows['waste'].to_numpy()]
va_s = va_nw.sample(min(len(va_nw), 30000), random_state=SEED)
Xs, Ms = XM(va_s)
PT = ['FF', 'SI', 'FC', 'SL', 'ST', 'CU', 'KC', 'CH', 'FS']
KEY = ['release_spin_rate', 'pfx_z', 'pfx_x', 'release_speed', 'ivb_diff', 'spin_axis']
ptype = va_s['pitch_type'].astype(str).to_numpy()
slope_rows = []
for st, m in models.items():
    wq = cv.grad_q(m, Xs, Ms) * Y_STD        # ∂q/∂z_j (q = −ŷ, y 원 단위 · 입력 1 SD 당)
    for t in PT:
        sel = ptype == t
        if sel.sum() < 200:
            continue
        slope_rows.append({'model': f'CHIN {st}', 'pitch_type': t, 'n': int(sel.sum()), **{f: float(wq[sel, NUM.index(f)].mean()) for f in KEY}})
# LGBM v4 : 원 단위 중앙 유한차분 (±0.25 SD, 1 SD 당)
for f in KEY:
    if f == 'spin_axis':
        continue
    hstep = 0.25 * float(prep.std[f])
    up, dn = va_s[v4.input_features].copy(), va_s[v4.input_features].copy()
    up[f] = up[f] + hstep; dn[f] = dn[f] - hstep
    va_s[f'_lg_{f}'] = -(v4.predict(up) - v4.predict(dn)) / 0.5
for t in PT:
    sel = ptype == t
    if sel.sum() < 200:
        continue
    slope_rows.append({'model': 'LGBM v4 (유한차분)', 'pitch_type': t, 'n': int(sel.sum()),
                       **{f: float(va_s.loc[sel, f'_lg_{f}'].mean()) for f in KEY if f != 'spin_axis'}})
slopes = pd.DataFrame(slope_rows)
save(slopes, 'pitch_type_slopes.csv', index=False)


def checklist(sl):
    g = sl.set_index('pitch_type')
    get = lambda t, f: g.loc[t, f] if t in g.index else np.nan
    return {'포심 회전수 +': bool(get('FF', 'release_spin_rate') > 0),
            '포심 |수직| > |수평|': bool(abs(get('FF', 'pfx_z')) > abs(get('FF', 'pfx_x'))),
            '스플리터 회전수 −': bool(get('FS', 'release_spin_rate') < 0),
            '스위퍼 회전수 +': bool(get('ST', 'release_spin_rate') > 0),
            '스위퍼 |수평| > |수직|': bool(abs(get('ST', 'pfx_x')) > abs(get('ST', 'pfx_z'))),
            '커브 회전수 +': bool(get('CU', 'release_spin_rate') > 0)}


check = {mdl: checklist(sl) for mdl, sl in slopes.groupby('model')}
save(pd.DataFrame(check).T, 'checklist.csv')
log('야구 상식 체크리스트\n' + pd.DataFrame(check).T.to_string())
log('구종별 기울기 (회전수)\n' + slopes.pivot(index='pitch_type', columns='model', values='release_spin_rate').round(4).to_string())

sup = cv.Support(Xtr[:, :len(NUM)], DEV)
xi = va_s.sample(min(len(va_s), 3000), random_state=SEED)
Xi, Mi = XM(xi)
num_pairs = [(j, k) for j in range(len(NUM)) for k in range(j + 1, len(NUM))]
inter_rows = []
for st, m in models.items():
    if st == 'main':
        continue
    q_sd = float(np.std(cv.predict(m, Xi, Mi) * Y_STD))
    for r in cv.interactions(m, Xi, Mi, num_pairs, delta=0.5, support=sup, num_idx=list(range(len(NUM)))):
        inter_rows.append({'model': f'CHIN {st}', 'pair': f'{NUM[r["j"]]} × {NUM[r["k"]]}', **r,
                           'mean_abs_I / sd(q)': r['mean_abs_I'] * Y_STD / q_sd if q_sd > 0 else np.nan})
inter = pd.DataFrame(inter_rows)
save(inter, 'interactions.csv', index=False)
for st in inter['model'].unique():
    top = inter[inter['model'] == st].nlargest(8, 'mean_abs_I / sd(q)')[['pair', 'mean_abs_I / sd(q)', 'support_share']]
    log(f'{st} 상위 상호작용\n' + top.round(4).to_string(index=False))

# ===========================================================================
# 6. 판정 (사전 등록 : ρ 차이 CI 하한 > −0.02, RMSE 차이 CI 상한 ≤ 0.0002, |ρ 차이| < 0.016 = 시드 잡음 범위)
# ===========================================================================
verdict = {}
for k in cand:
    if not k.startswith('CHIN') and k != 'HOF-Net-R P4 (ZIB)':
        continue
    rr = rho_boot.loc[f'{k} − LGBM v4']
    bb = boot.loc[k]
    verdict[k] = {'ρ whiff': float(stuff.loc[k, '검증 투수×구종 ρ(구위, whiff%)']), 'ρ 차이 vs LGBM': float(rr['ρ 차이']),
                  'ρ 비열등 (CI 하한 > −0.02)': bool(rr['95% CI 하한'] > -0.02), 'ρ 시드 잡음 범위 (|차이| < 0.016)': bool(abs(rr['ρ 차이']) < 0.016),
                  'RMSE 차이 vs LGBM': float(bb['RMSE 차이 (모델 − LGBM)']), 'RMSE 비열등 (CI 상한 ≤ 0.0002)': bool(bb['95% CI 상한'] <= 0.0002)}
summary = {'unit': UNIT, 'device': DEV_INFO, 'n': {'train': len(tr_rows), 'holdout': len(es_rows), 'valid': len(va_rows), 'pp_groups': int(len(pp))},
           'stages': info, 'gate_overlap': overlap, 'verdict': verdict, 'checklist': check, 'support_threshold': sup.thr,
           'smoke': SMOKE, 'total_sec': time.time() - T0}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
log('판정', json.dumps(verdict, ensure_ascii=False, indent=1))
log('끝')
