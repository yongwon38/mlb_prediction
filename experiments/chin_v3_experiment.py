"""
CHIN v3 실험 (E10 · E11 · E12 · E16) vs LGBM v4 · HOF-Net-R P4 — 제안서 docs/proposals/CHIN_v3_구위모델_개발제안서_261212.md

실행 : python experiments/chin_v3_experiment.py --part unit|synth|real [--smoke] [--device auto|cpu|cuda|mps] [--batch auto|N]
                                                [--threads 8] [--stages E10,E11,E12,E16] [--fresh]
  unit  : 단위 점검만 (장치 parity, E02 초기값 동일, ZIB 극단 배치, 규칙 정제 합산, 회전축 경계, 순위 손실)
  synth : 합성 SCM (v2 SCM + 국소 규칙 항) : 강·약 신호 · null 에서 E02 vs E16 복원 -> outputs/chin_v3/synth_*.csv
  real  : 2025 실데이터 (chin_v2_experiment.py 와 같은 캐시 · split · 변수 14개 · 구위 지표) -> outputs/chin_v3/*.csv, summary.json
  --device : auto = CUDA → MPS → CPU 중 쓸 수 있는 장치 (chin_v2.pick_device). 고른 장치는 run_manifest.json 에 남는다
  --batch  : auto = E10 은 1024 (재현), 이후 cuda 4096 / cpu·mps 1024. 학습률은 √(배치/1024) 배
  --fresh  : 저장된 단계 체크포인트를 무시하고 다시 학습
단계
  E10  : E02 재학습 (chin_v2.fit 그대로, 배치 1024, λ 격자) — 기존 ρ 0.7039 ±0.002 재현 확인. 실패하면 중단
  E10b : E02 를 v3 학습 루프 · 자동 배치로 (배치·루프 변경 효과 분리용 기준)
  E11  : E02 + 두 부분 ZIB 헤드 (whiff · contact). 비교군 LGBM two-part (분류 + 양수 회귀, v4 하이퍼파라미터, tr+es)
  E12  : E11 + 그룹 순위 손실 λ_r = 0.05 (HOF 검토값 고정). 0.01 · 0.1 은 민감도로만 보고 (검증 구간에서 고르지 않음)
  E16a : E10b + 평활 국소 규칙 (OOF 잔차 트리에서 탐색, M ∈ {64, 128} 은 holdout 으로 선택)
  E16r : E16a 와 같은 차수 분포의 무작위 규칙 (대조군)
  E16t : E10b + 잔차 트리 그대로 (진단 상한, 운영 후보 아님)
  E16b : E12 + E16a 의 규칙 (같은 규칙 집합 → 헤드·손실 효과만 분리)
규칙 : seed 42 단일. 하이퍼파라미터는 holdout(es) 에서만 고른다. 2026 은 반복 사용된 기간이라 결과는 '개발 검증'
판정 (사전 등록) : LGBM v4 대비 Δρ whiff 95% CI 하한 > −0.02 이고, 다음 시즌 ρ · 안정성 r 이 E10 보다 0.005 넘게 낮지 않을 것
"""
import _root  # noqa: F401  프로젝트 루트 기준으로 실행 (experiments/_root.py)
import argparse, json, math, os, sys, time, warnings
os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count()))
import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chin_v2 as cv  # noqa: E402
import chin_v3 as c3  # noqa: E402

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument('--part', choices=['unit', 'synth', 'real', 'diag'], required=True)
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
ap.add_argument('--batch', default='auto')
ap.add_argument('--stages', default='E10,E11,E12,E16')
ap.add_argument('--fresh', action='store_true')
ap.add_argument('--rule-es', choices=['block', 'none'], default='block',
                help='규칙 탐색 잔차 트리 : block = 남긴 시간 블록으로 조기 종료 (사전 계획), none = 트리 200개 고정 (사후 진단 변형)')
ap.add_argument('--rank-holdout', type=float, default=0.0,
                help='순위 라벨에서 뺄 투수 비율 (seed 42 무작위). 뺀 투수의 검증 그룹으로 투수 암기 여부를 본다 (사후 검증)')
ARGS = ap.parse_args()
SMOKE = ARGS.smoke
SEED = 42
EPOCHS = 2 if SMOKE else 30
STAGES = ARGS.stages.split(',')
BASE = os.path.join('outputs', 'chin_v3', 'smoke' if SMOKE else '', f'dev_{ARGS.device}' if SMOKE else '',
                    f'batch{ARGS.batch}' if str(ARGS.batch) != 'auto' else '', f'rankho{ARGS.rank_holdout}' if ARGS.rank_holdout > 0 else '')
CKDIR = os.path.join(BASE, 'ckpt')                                       # 단계 체크포인트는 변형끼리 공유
RSUF = '' if ARGS.rule_es == 'block' else '_noes'
OUT = os.path.join(BASE, 'rule_noes') if RSUF else BASE               # 결과 표 · 로그는 변형마다 따로
os.makedirs(CKDIR, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, f'{ARGS.part}_log.txt'), 'a', encoding='utf-8')


def log(*a):
    s = f'[{time.time() - T0:6.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def save(df, name, **kw):
    df.to_csv(os.path.join(OUT, name), encoding='utf-8-sig', **kw)


log('시작', vars(ARGS))
DEV, DEV_INFO = c3.pick_device(ARGS.device, ARGS.threads, log=log)
MANIFEST = {'args': vars(ARGS), 'device': DEV_INFO, 'seed': SEED, 'part': ARGS.part,
            'batch_policy': {s: c3.auto_batch(DEV, s, ARGS.batch) for s in ('E10', 'E11')}, 'stages': {}}


def write_manifest():
    MANIFEST['total_sec'] = time.time() - T0
    json.dump(MANIFEST, open(os.path.join(OUT, f'run_manifest_{ARGS.part}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


def record(name, sec, hist, **extra):
    MANIFEST['stages'][name] = {'sec': round(sec, 2), 'epochs': len(hist), 'sec_per_epoch': round(float(np.mean([h['sec'] for h in hist])), 3) if hist else None,
                                'peak_gb': max([h.get('peak_gb', np.nan) for h in hist], default=np.nan), 'batch': hist[-1].get('batch') if hist else None,
                                'device': DEV.type, **extra}
    write_manifest()


BATCH = c3.auto_batch(DEV, 'E11', ARGS.batch)
LR = c3.lr_for(BATCH)
RANK_EVERY = max(1, 4096 // BATCH)     # 순위 손실 1회 / 학습 표본 4096구 (HOF 검토 : 배치 1024 · 4 스텝마다와 같은 비율)
LAM_S = 1e-3


# ===========================================================================
# 단위 점검
# ===========================================================================
def unit_checks():
    g = torch.Generator().manual_seed(SEED)
    n, p = 4000, 6
    X = torch.randn(n, p, generator=g)
    X[:, 3] = (torch.rand(n, generator=g) * 360 - 180) / 104      # 회전축 (도 → 표준화, mean 180 · std 104)
    X[:, 5] = (torch.rand(n, generator=g) < 0.6).float()
    M = torch.zeros(n, p); M[:50, 1] = 1
    kinds = [cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.CIRC, cv.SPLINE, cv.CAT]
    cms = {3: (180.0, 104.0)}
    basis = cv.BasisBank(X, M, kinds, circ_ms=cms)
    rules = c3.RuleSet([[(0, c3.LIN, 0.2, None), (1, c3.LIN, None, 0.5)],
                        [(0, c3.LIN, -0.5, 0.8), (3, c3.CIRK, None, 40.0), (5, c3.CATK, 0.5, None)],
                        [(2, c3.LIN, 0.0, None), (3, c3.CIRK, 300.0, None), (4, c3.LIN, None, 1.0), (1, c3.LIN, -1.0, None)]],
                       X, M, circ_ms=cms)
    res, ok = {}, {}
    # (1) E02 초기값 동일 : MultiCHIN(heads=1) == chin_v2.CHIN(E02)
    m1 = c3.MultiCHIN(basis, heads=1, rank=4, seed=SEED)
    m0 = cv.CHIN(basis, rank=4, use_pair=True, use_triple=True, use_gate=False, seed=SEED)
    with torch.no_grad():
        m0.main.normal_(0, 0.2); m1.main.copy_(m0.main[None])
        res['E02 초기값 동일 (최대 차이)'] = float((m1(X[:500], M[:500])[:, 0] - m0(X[:500], M[:500])).abs().max())
    ok['E02 초기값 동일 (최대 차이)'] = res['E02 초기값 동일 (최대 차이)'] < 1e-5
    # (2) 두 헤드 + 규칙 모델
    m2 = c3.MultiCHIN(basis, heads=2, rank=4, rules=rules, seed=SEED)
    with torch.no_grad():
        m2.gamma.normal_(0, 0.5); m2.main.normal_(0, 0.2); m2.a2.normal_(0, 0.2); m2.a3.normal_(0, 0.2)
    m2.eval()
    with torch.no_grad():
        o = m2(X[:300], M[:300], parts=True)
        s = m2.bias + o['main'].sum(-1) + o['pair'].sum(-1) + o['triple'].sum(-1) + o['rule']
        res['항 합산 재현 (최대 차이)'] = float((s - o['f']).abs().max())
        f_all = m2(X[:300], M[:300])
        f_small = torch.cat([m2(X[i:min(i + 7, 300)], M[i:min(i + 7, 300)]) for i in range(0, 300, 7)])
        res['배치 크기 불변 (최대 차이)'] = float((f_all - f_small).abs().max())
        # 회전축 경계 : 0° ↔ 360° 같은 값, 0.05° ↔ 359.95° 연속
        Xa, Xb, Xc, Xd = (X[:50].clone() for _ in range(4))
        for X_, deg in ((Xa, 0.0), (Xb, 360.0), (Xc, 0.05), (Xd, 359.95)):
            X_[:, 3] = (deg - 180) / 104
        res['회전축 0°/360° (최대 차이)'] = float((rules(Xa, M[:50]) - rules(Xb, M[:50])).abs().max())
        res['회전축 0.05°/359.95° (최대 차이)'] = float((rules(Xc, M[:50]) - rules(Xd, M[:50])).abs().max())
        # 결측이면 해당 규칙 밖 (인자 0)
        Mm = M[:50].clone(); Mm[:, 1] = 1
        res['결측 → 규칙 인자 0 (최대 |ψ+ψ̄|)'] = float((rules(X[:50], Mm)[:, [0, 2]] + rules.psi_mean[[0, 2]]).abs().max())
    for k, thr in (('항 합산 재현 (최대 차이)', 1e-4), ('배치 크기 불변 (최대 차이)', 1e-5), ('회전축 0°/360° (최대 차이)', 1e-5),
                   ('회전축 0.05°/359.95° (최대 차이)', 5e-3), ('결측 → 규칙 인자 0 (최대 |ψ+ψ̄|)', 1e-7)):
        ok[k] = res[k] < thr
    # (3) 규칙 ANOVA 정제 : 성분 합 = 원래 곱 (fp64), 비공집합 성분의 Q 기준 평균 ≈ 0
    vals = torch.rand(2000, 4, dtype=torch.float64, generator=g)
    mu = vals.mean(0)
    comp = c3.purify_rule(vals, mu)
    res['정제 합산 오차 (fp64 최대)'] = float((sum(comp.values()) - vals.prod(1)).abs().max())
    ok['정제 합산 오차 (fp64 최대)'] = res['정제 합산 오차 (fp64 최대)'] < 1e-10
    parts = c3.rule_order_parts(rules, m2.gamma[0].detach(), X[:300], M[:300])
    with torch.no_grad():
        direct = (rules(X[:300], M[:300]).double() @ m2.gamma[0].double()).numpy()
    res['규칙 차수 분해 합 = 규칙 항 (최대 차이)'] = float(np.abs(sum(parts.values()) - direct).max())
    ok['규칙 차수 분해 합 = 규칙 항 (최대 차이)'] = res['규칙 차수 분해 합 = 규칙 항 (최대 차이)'] < 1e-5
    # (4) ZIB : 전부 0 · 전부 양수 배치에서 유한
    for name, y in (('전부 0', torch.zeros(64)), ('전부 양수', torch.rand(64, generator=g) * 0.8 + 1e-9)):
        mm = c3.MultiCHIN(basis, heads=2, rank=4, seed=SEED)
        f = mm(X[:64], M[:64])
        l = c3.data_loss(mm, f, y, 'zib', 0.1, 0.17)
        l.backward()
        gfin = all(torch.isfinite(q.grad).all() for q in mm.parameters() if q.grad is not None)
        res[f'ZIB {name} 배치 손실'] = float(l)
        ok[f'ZIB {name} 배치 유한 (손실·기울기)'] = bool(torch.isfinite(l)) and gfin
    import hof_net_r as hr
    yy = torch.where(torch.rand(500, generator=g) < 0.4, torch.zeros(500), torch.rand(500, generator=g) * 0.8 + 1e-6)
    lz, ml, pr = (torch.randn(500, generator=g) for _ in range(3))
    res['ZIB NLL = hof_net_r 식 (최대 차이)'] = float((c3.zib_nll(yy, lz, ml, pr) - hr.zero_inflated_beta_nll(yy, lz, ml, pr)).abs().max())
    ok['ZIB NLL = hof_net_r 식 (최대 차이)'] = res['ZIB NLL = hof_net_r 식 (최대 차이)'] < 1e-4
    # (5) 그룹 순위 손실 : 유한 · 기울기 전달
    gid = np.repeat(np.arange(20), 50)
    ph = np.random.default_rng(SEED).uniform(0.1, 0.4, 20)
    dr = np.random.default_rng(SEED).beta(ph[:, None] * 50, (1 - ph[:, None]) * 50, size=(20, 50))
    gr = c3.GroupRank(X[:1000], M[:1000], gid, ph, dr, torch.device('cpu'), 'zib', 0.1, 0.17, n_g=16, n_p=8)
    mm = c3.MultiCHIN(basis, heads=2, rank=4, seed=SEED)
    rl = gr.loss(mm); rl.backward()
    res['순위 손실 값'] = float(rl)
    ok['순위 손실 유한 · 기울기 있음'] = bool(torch.isfinite(rl)) and float(mm.main.grad.abs().sum()) > 0
    # (6) 배치 정책
    ok['배치 정책 (E10=1024)'] = c3.auto_batch(DEV, 'E10') == 1024 and c3.auto_batch(DEV, 'E11', '512') == 512
    # (7) CPU vs 장치 순전파
    if DEV.type != 'cpu':
        md = c3.MultiCHIN(cv.BasisBank(X, M, kinds, circ_ms=cms), heads=2, rank=4,
                          rules=c3.RuleSet(rules.rules, X, M, circ_ms=cms), seed=SEED)
        md.load_state_dict(m2.state_dict()); md.to(DEV).eval()
        with torch.no_grad():
            fd_ = md(X[:1000].to(DEV), M[:1000].to(DEV)).cpu()
            fc_ = m2(X[:1000], M[:1000])
        res[f'CPU vs {DEV.type} 순전파 (최대 차이)'] = float((fd_ - fc_).abs().max())
        ok[f'CPU vs {DEV.type} 순전파 (최대 차이)'] = res[f'CPU vs {DEV.type} 순전파 (최대 차이)'] < 1e-4
    log('단위 점검', json.dumps(res, ensure_ascii=False))
    log('단위 점검 통과 여부', json.dumps(ok, ensure_ascii=False))
    assert all(ok.values()), f'단위 점검 실패 : {[k for k, v in ok.items() if not v]}'
    return res


UNIT = unit_checks()
MANIFEST['unit'] = UNIT
write_manifest()
if ARGS.part == 'unit':
    log('끝')
    raise SystemExit


def to_np_nan(X, M):
    """LightGBM 입력 : z 단위, 결측 NaN"""
    a = X.numpy().astype('float64').copy()
    a[M.numpy() > 0.5] = np.nan
    return a


def order_shares(model, X, M, head=0):
    """헤드 출력(logit 또는 표준화 y) 분산 중 차수별 성분 비중 (규칙은 곱측도 정제 후 차수 귀속)"""
    with torch.no_grad():
        o = model(X.to(DEV), M.to(DEV), parts=True)
    f = o['f'][:, head].double().cpu().numpy()
    comp = {1: o['main'][:, head].sum(-1).double().cpu().numpy()}
    if 'pair' in o:
        comp[2] = o['pair'][:, head].sum(-1).double().cpu().numpy()
    if 'triple' in o:
        comp[3] = o['triple'][:, head].sum(-1).double().cpu().numpy()
    if model.rules is not None:
        for k, v in c3.rule_order_parts(model.rules, model.gamma[head].detach(), X, M).items():
            key = min(k, 4)
            if key == 0:
                continue
            comp[key] = comp.get(key, 0) + v
    vf = np.var(f)
    return {f'{k}차{"+" if k == 4 else ""} 분산 비중': float(np.var(v) / vf) for k, v in sorted(comp.items())} | \
        {'고차(≥2) 분산 비중': float(np.var(sum(v for k, v in comp.items() if k >= 2)) / vf) if any(k >= 2 for k in comp) else 0.0}


def oof_and_rules(basis, X, M, y, folds, es, lam, kind_tag, cat_idx, circ_idx, circ_ms, m_max, Xnp, y_mean, y_std, pre_oof=None):
    """fold 별 E02 (MSE) 학습 → OOF 잔차 → 규칙 탐색. 반환 keys, grid, meta, info, oof (pre_oof 가 있으면 OOF 학습 생략)"""
    oof = np.zeros(len(X)) if pre_oof is None else pre_oof
    K = int(folds.max()) + 1
    t0 = time.time()
    for k in (range(K) if pre_oof is None else []):
        trk = torch.from_numpy(np.where(folds != k)[0]).to(DEV)
        evk = np.where(folds == k)[0]
        m = c3.MultiCHIN(basis, heads=1, seed=SEED)
        c3.fit(m, (X[trk], M[trk], y[trk]), es, 'mse', lam, DEV, y_mean, y_std, lr=LR, epochs=EPOCHS, batch=BATCH, seed=SEED,
               log=lambda *a: None, tag=f'{kind_tag} OOF{k}')
        idx = torch.from_numpy(evk).to(DEV)
        oof[evk] = c3.predict_parts(m, X[idx], M[idx], 'mse', y_mean, y_std)['mean']
        log(f'  {kind_tag} OOF fold {k} 완료 ({len(evk)}구)')
    resid = y.double().cpu().numpy() - oof
    keys, grid, meta, info = c3.discover_rules(Xnp, resid, folds, cat_idx, seed=SEED, threads=ARGS.threads, m_max=m_max, log=log,
                                               n_trees=40 if SMOKE else 200, min_rate=0.25 if SMOKE else 0.6, early_stop=ARGS.rule_es == 'block')
    info['oof_sec'] = time.time() - t0
    return keys, grid, meta, info, oof


# ===========================================================================
# 합성 SCM : v2 SCM + 국소 규칙 항 (S 높음 · V 높음 · H 낮음 영역의 추가 효과)
# ===========================================================================
if ARGS.part == 'synth':
    COLS = ['U', 'S', 'A', 'V', 'H', 'E1', 'E2', 'E3', 'hand']
    KINDS = [cv.SPLINE, cv.SPLINE, cv.CIRC, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.CAT]
    iU, iS, iA, iV, iH = 0, 1, 2, 3, 4
    sg = lambda z: 1 / (1 + np.exp(-z)) if isinstance(z, np.ndarray) else torch.sigmoid(z)

    def q_true(U, S, A, V, H, E1, hand, null):
        a = A * (np.pi / 180) if isinstance(A, np.ndarray) else A * (torch.pi / 180)
        tanh, sin, cos = (np.tanh, np.sin, np.cos) if isinstance(A, np.ndarray) else (torch.tanh, torch.sin, torch.cos)
        base = 0.5 * U + 0.3 * V + 0.2 * H + 0.1 * hand + 0.2 * tanh(E1)
        if null:
            return base + 0.3 * S + 0.2 * sin(a)
        local = sg((S - 0.8) / 0.15) * sg((V - 0.5) / 0.15) * sg(-H / 0.15)
        return base + S * (0.6 * cos(a) + 0.4 * V * sin(a) - 0.3 * H * cos(a)) + 0.4 * S * V * sin(a) * tanh(U) + 0.8 * local

    def local_region(R):
        return (R[:, iS] > 0.8) & (R[:, iV] > 0.5) & (R[:, iH] < 0)

    def make(n, rng):
        U, S, E2, E3 = (rng.standard_normal(n) for _ in range(4))
        A = rng.uniform(0, 360, n)
        a = A * np.pi / 180
        V = 0.8 * S * np.cos(a) + 0.3 * U + 0.5 * rng.standard_normal(n)
        H = 0.8 * S * np.sin(a) + 0.2 * U + 0.5 * rng.standard_normal(n)
        E1 = 0.5 * U + np.sqrt(0.75) * rng.standard_normal(n)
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
        x = Zt[:, :8] * torch.tensor(sd, dtype=Zt.dtype) + torch.tensor(mu, dtype=Zt.dtype)
        return q_true(x[:, iU], x[:, iS], x[:, iA], x[:, iV], x[:, iH], x[:, 5], Zt[:, 8], null)

    Xtr, Mtr = z(raw['tr']); Xes, Mes = z(raw['es']); Xte, Mte = z(raw['te'])
    CMS = {iA: (float(mu[iA]), float(sd[iA]))}
    basis = cv.BasisBank(Xtr, Mtr, KINDS, circ_ms=CMS)
    Xnp_tr = to_np_nan(Xtr, Mtr)
    folds = np.random.default_rng(SEED).integers(0, 4, len(Xtr))
    loc_te = local_region(raw['te'])
    rows, hist_all, rule_rows = [], [], []
    lam = {'s': LAM_S, 'o2': 1e-2, 'o3': 3e-2}
    for null in (False, True):
        for r2 in (0.5, 0.03):
            cond = f"{'null' if null else '상호작용+국소'} R²={r2}"
            q = {k: qt(R, null) for k, R in raw.items()}
            noise_sd = np.sqrt(q['tr'].var() * (1 - r2) / r2)
            y = {k: -q[k] + noise_sd * rng.standard_normal(len(q[k])) for k in q}
            ym, ys = float(y['tr'].mean()), float(y['tr'].std())
            yt = {k: torch.tensor(y[k], dtype=torch.float32) for k in y}
            tr = (Xtr.to(DEV), Mtr.to(DEV), yt['tr'].to(DEV))
            es = (Xes.to(DEV), Mes.to(DEV), yt['es'].to(DEV))
            models = {}
            t0 = time.time()
            m = c3.MultiCHIN(basis, heads=1, seed=SEED)
            _, h = c3.fit(m, tr, es, 'mse', lam, DEV, ym, ys, lr=LR, epochs=EPOCHS, batch=BATCH, seed=SEED, log=log, tag=f'[{cond}] E02')
            models['E02'] = m
            hist_all += [dict(r, condition=cond, stage='E02') for r in h]
            record(f'synth {cond} E02', time.time() - t0, h)
            keys, grid, meta, rinfo, _ = oof_and_rules(basis, *tr, folds, es, lam, f'[{cond}]', {8}, iA, CMS, 64, Xnp_tr, ym, ys)
            rule_rows.append({'조건': cond, **{k: v for k, v in rinfo.items() if k != 'trees'}, '규칙 수': len(keys),
                              '규칙 차수 분포': json.dumps(pd.Series([len(k) for k in keys]).value_counts().sort_index().to_dict())})
            for tag, kk in (('E16', keys), ('E16r', c3.random_keys(keys, Xnp_tr, grid, {8}, seed=SEED))):
                if not kk:
                    log(f'[{cond}] {tag} 규칙 없음 → 생략')
                    continue
                rs = c3.RuleSet(c3.keys_to_rules(kk, grid, {8}, iA, CMS), Xtr, Mtr, circ_ms=CMS)
                mr = c3.MultiCHIN(basis, heads=1, rules=rs, seed=SEED)
                mr.load_state_dict(m.state_dict(), strict=False)
                t0 = time.time()
                _, h = c3.fit(mr, tr, es, 'mse', dict(lam, r=1e-2), DEV, ym, ys, lr=LR, epochs=EPOCHS, batch=BATCH, seed=SEED, log=log, tag=f'[{cond}] {tag}')
                record(f'synth {cond} {tag}', time.time() - t0, h)
                hist_all += [dict(r, condition=cond, stage=tag) for r in h]
                models[tag] = mr
            # 참 기울기 · 참 혼합 차분 (z 단위, δ = 0.5)
            zt = Xte.double().clone().requires_grad_(True)
            w_true = torch.autograd.grad(q_true_z(zt, null).sum(), zt)[0].numpy()
            d = 0.5
            shifts = {'0': [], 'S': [iS], 'V': [iV], 'H': [iH], 'SV': [iS, iV], 'VH': [iV, iH]}
            Xd = {}
            for key, sh in shifts.items():
                Z_ = Xte.double().clone()
                for j in sh:
                    Z_[:, j] += d
                Xd[key] = Z_
            with torch.no_grad():
                qd = {k: q_true_z(v, null).numpy() for k, v in Xd.items()}
            I_true = {'SV': qd['SV'] - qd['S'] - qd['V'] + qd['0'], 'VH': qd['VH'] - qd['V'] - qd['H'] + qd['0']}
            qte = q['te']
            for st, mm in models.items():
                pr = lambda Xq: -c3.predict_parts(mm, Xq.float(), Mte, 'mse', ym, ys)['mean']
                qhat = pr(Xte)
                Xg = Xte.clone().requires_grad_(True)
                mm.eval()
                w = -torch.autograd.grad(mm(Xg.to(DEV), Mte.to(DEV))[:, 0].sum(), Xg)[0].numpy() * ys
                big = np.abs(w_true[:, iS]) > 0.25 * np.abs(w_true[:, iS]).std() if not null else np.ones(len(w), bool)
                fd = {k: pr(v) for k, v in Xd.items()}
                I_hat = {'SV': fd['SV'] - fd['S'] - fd['V'] + fd['0'], 'VH': fd['VH'] - fd['V'] - fd['H'] + fd['0']}
                corr = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if b.std() > 1e-9 else np.nan
                sh = order_shares(mm, Xte, Mte)
                rows.append({'조건': cond, 'stage': st, '함수 RMSE / sd(q*)': float(np.sqrt(np.mean((qhat - qte) ** 2)) / qte.std()),
                             '국소 영역 함수 RMSE / sd(q*)': float(np.sqrt(np.mean((qhat[loc_te] - qte[loc_te]) ** 2)) / qte.std()),
                             '예측 R² (관측 y)': float(1 - np.mean((-qhat - y['te']) ** 2) / y['te'].var()),
                             '회전수 기울기 상관': corr(w[:, iS], w_true[:, iS]),
                             '회전수 기울기 부호 정확도': float((np.sign(w[big, iS]) == np.sign(w_true[big, iS])).mean()),
                             '혼합 차분 I(S,V) 상관': corr(I_hat['SV'], I_true['SV']),
                             '혼합 차분 I(V,H) 상관': corr(I_hat['VH'], I_true['VH']),
                             '혼합 차분 I(S,V) RMSE / sd(q*)': float(np.sqrt(np.mean((I_hat['SV'] - I_true['SV']) ** 2)) / qte.std()),
                             **sh, 'params': c3.n_params(mm)})
                log('합성', cond, st, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k not in ('조건', 'stage')})
    synth = pd.DataFrame(rows)
    save(synth, 'synth_results.csv', index=False)
    save(pd.DataFrame(rule_rows), 'synth_rules.csv', index=False)
    save(pd.DataFrame(hist_all), 'synth_train_history.csv', index=False)
    write_manifest()
    log('합성 결과\n' + synth.round(4).to_string())
    log('끝')
    raise SystemExit

# ===========================================================================
# 실데이터 1. 데이터 (chin_v2_experiment.py 1절과 같은 캐시 · split · 변수)
# ===========================================================================
import joblib  # noqa: E402
import lightgbm as lgb  # noqa: E402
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
for _y in (y_tr, y_es, y_va):
    assert np.all((_y >= 0) & (_y < 1)), 'y3 가 [0, 1) 밖 (ZIB 전제 위반)'
tt =lambda a: torch.tensor(np.asarray(a, dtype=np.float32))
(Xtr, Mtr), (Xes, Mes), (Xva, Mva) = XM(tr_rows), XM(es_rows), XM(va_rows)
KINDS = [cv.CIRC if f == 'spin_axis' else cv.SPLINE for f in NUM] + [cv.CAT] * len(CAT)
ia = NUM.index('spin_axis')
CMS = {ia: (float(prep.mean['spin_axis']), float(prep.std['spin_axis']))}
CAT_IDX = set(range(len(NUM), len(NUM) + len(CAT)))
basis = cv.BasisBank(Xtr, Mtr, KINDS, circ_ms=CMS)
TR = (Xtr.to(DEV), Mtr.to(DEV), tt(y_tr).to(DEV))                  # v3 루프 : y 원 단위
ES = (Xes.to(DEV), Mes.to(DEV), tt(y_es).to(DEV))
ystd = lambda y: torch.tensor((y - Y_MEAN) / Y_STD, dtype=torch.float32)
log('입력 텐서 장치', TR[0].device, '| 배치', BATCH, '학습률', round(LR, 5), '순위 손실 간격', RANK_EVERY)

# 평가 함수 (hofnet_experiment.py 4절 정의를 그대로 실행)
_src = open('experiments/hofnet_experiment.py', encoding='utf-8').read()
exec(_src[_src.index('def within_corr'):_src.index('scalers, stuff_cols, rows = {}, {}, {}')])
T_season = {}


def season_x(y):
    if y not in T_season:
        T_season[y] = XM(fr[y])
    return T_season[y]


def quick_rho(pred25):
    """검증 투수×구종 ρ(구위 20–80, whiff%) — stuff_metrics 와 같은 정의 (E10 재현 판정용)"""
    sc = sp.StuffScaler().fit(pred25[is_tr & ~d25['waste'].to_numpy()])
    col = '_q'
    d25[col] = pd.Series(sc.transform(pred25).astype('float32'), index=d25.index).where(~d25['waste'])
    return float(validity(d25[~is_tr], col)['투수×구종 ρ(구위, whiff%)'])


def ckpt_path(name):
    if name.startswith('E16'):
        name += RSUF
    return os.path.join(CKDIR, f'chin_v3_{name}_seed42.pt')


def run_or_load(name, model, train_fn):
    """저장본이 있으면 불러오고 (--fresh 제외), 없으면 train_fn(model) -> info 로 학습 후 저장"""
    path = ckpt_path(name)
    if os.path.exists(path) and not ARGS.fresh:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['state'])
        model.to(DEV)
        log(f'[{name}] 저장본 사용', ck['info'].get('lam'))
        MANIFEST['stages'].setdefault(name, ck.get('manifest', {}))
        return ck['info']
    t0 = time.time()
    info, hist = train_fn(model)
    info['train_sec'] = time.time() - t0
    info['params'] = c3.n_params(model) if isinstance(model, c3.MultiCHIN) else cv.n_params(model)
    record(name, info['train_sec'], hist, **{k: v for k, v in info.items() if k in ('lam', 'lam_r', 'M')})
    torch.save({'state': model.state_dict(), 'info': info, 'manifest': MANIFEST['stages'][name], 'device': DEV_INFO}, path)
    pd.DataFrame(hist).to_csv(os.path.join(CKDIR, f'hist_{name}{RSUF if name.startswith("E16") else ""}.csv'), index=False, encoding='utf-8-sig')
    return info


MODELS, KIND, INFO = {}, {}, {}
GRID_INT = [1e-2] if SMOKE else [1e-3, 1e-2, 1e-1]

# ===========================================================================
# 2. E10 : E02 재현 (chin_v2.fit 그대로, 배치 1024)
# ===========================================================================
if 'E10' in STAGES:
    def train_e10(_):
        best, hist = (float('inf'), None, None), []
        tr10, es10 = (TR[0], TR[1], ystd(y_tr).to(DEV)), (ES[0], ES[1], ystd(y_es).to(DEV))
        for l in GRID_INT:
            m = cv.CHIN(basis, use_pair=True, use_triple=True, use_gate=False, seed=SEED)
            es_mse, h = cv.fit(m, tr10, es10, {'s': LAM_S, 'o2': l, 'o3': 3 * l}, DEV, epochs=EPOCHS, batch=c3.auto_batch(DEV, 'E10', ARGS.batch),
                               seed=SEED, log=log, tag=f'E10 λ={l}')
            hist += [dict(r, batch=c3.auto_batch(DEV, 'E10', ARGS.batch), lam=l) for r in h]
            if es_mse < best[0]:
                best = (es_mse, m, l)
        e10.load_state_dict(best[1].state_dict())
        return {'lam': best[2], 'holdout': best[0]}, hist

    e10 = cv.CHIN(basis, use_pair=True, use_triple=True, use_gate=False, seed=SEED).to(DEV)
    INFO['E10'] = run_or_load('E10', e10, train_e10)
    MODELS['E10'], KIND['E10'] = e10, 'v2'
    LAM_E02 = INFO['E10']['lam']
    p25 = cv.predict(e10, *season_x(2025)) * Y_STD + Y_MEAN
    rho10 = quick_rho(p25)
    old = pd.read_csv(os.path.join('outputs', 'chin_v2', 'stuff_metrics.csv'), index_col=0, encoding='utf-8-sig').loc['CHIN E02', '검증 투수×구종 ρ(구위, whiff%)']
    ck_old = torch.load(os.path.join('outputs', 'chin_v2', 'chin_E02_seed42.pt'), map_location='cpu', weights_only=False)
    m_old = cv.CHIN(basis, **ck_old['cfg'], seed=SEED); m_old.load_state_dict(ck_old['state']); m_old.to(DEV)
    pcorr = float(np.corrcoef(cv.predict(e10, Xva, Mva), cv.predict(m_old, Xva, Mva))[0, 1])
    REPRO = {'E10 ρ whiff': rho10, '기존 E02 ρ whiff': float(old), '차이': rho10 - float(old), '검증 예측 상관 (기존 E02)': pcorr, 'λ': LAM_E02}
    log('E10 재현', REPRO)
    MANIFEST['E10_repro'] = REPRO
    write_manifest()
    if not SMOKE and abs(rho10 - float(old)) > 0.002:
        log('E10 재현 실패 (|차이| > 0.002) → 중단. 원인 확인 후 다시 실행')
        raise SystemExit(2)
else:
    LAM_E02 = 0.1
LAM = {'s': LAM_S, 'o2': LAM_E02, 'o3': 3 * LAM_E02}


def train_multi(model, kind, lam, rank=None, lam_r=0.0, params=None, lr=None, tag=''):
    def fn(m):
        best, hist = c3.fit(m, TR, ES, kind, lam, DEV, Y_MEAN, Y_STD, params=params, lr=lr or LR, epochs=EPOCHS, batch=BATCH, seed=SEED,
                            rank=rank, lam_r=lam_r, rank_every=RANK_EVERY, log=log, tag=tag)
        return {'lam': lam, 'lam_r': lam_r, 'holdout': best}, hist
    return fn


# E10b : 같은 E02 를 v3 루프 · 자동 배치로 (λ = E10 선택값)
e10b = c3.MultiCHIN(basis, heads=1, seed=SEED)
INFO['E10b'] = run_or_load('E10b', e10b, train_multi(e10b, 'mse', LAM, tag='E10b'))
MODELS['E10b'], KIND['E10b'] = e10b, 'mse'

# ===========================================================================
# 3. E11 (ZIB) · E12 (+그룹 순위)
# ===========================================================================
if 'E11' in STAGES or 'E12' in STAGES or 'E16' in STAGES:
    best11 = None
    for l in ([1e-1] if SMOKE else [1e-2, 1e-1]):
        m = c3.init_zib_bias(c3.MultiCHIN(basis, heads=2, seed=SEED), y_tr)
        nm = f'E11_l{l}'
        inf = run_or_load(nm, m, train_multi(m, 'zib', {'s': LAM_S, 'o2': l, 'o3': 3 * l}, tag=nm))
        log(f'{nm} holdout ZIB NLL {inf["holdout"]:.5f}')
        if best11 is None or inf['holdout'] < best11[0]:
            best11 = (inf['holdout'], m, l, inf)
    LAM11 = {'s': LAM_S, 'o2': best11[2], 'o3': 3 * best11[2]}
    MODELS['E11'], KIND['E11'], INFO['E11'] = best11[1], 'zib', best11[3]
    log('E11 선택 λ', best11[2])

# 그룹 순위 재료 : 2025 학습기간 투수×구종 (waste 제외, 투구 ≥ 100 · 스윙 ≥ 20), 라벨 = 학습기간 whiff% 만
gtr = d25[is_tr & ~d25['waste'].to_numpy()]
assert (gtr['game_date'] < valid_start).all(), '검증기간 성적이 순위 라벨에 들어감'
gtr = gtr.assign(pt=gtr['pitch_type'].astype(str), sw=gtr['description'].isin(ew.SWING_DESC), wh=gtr['description'].isin(sp.WHIFF_DESC))
gstat = gtr.groupby(['pitcher', 'pt']).agg(n=('sw', 'size'), sw=('sw', 'sum'), wh=('wh', 'sum'))
gstat = gstat[(gstat['n'] >= (20 if SMOKE else 100)) & (gstat['sw'] >= (5 if SMOKE else 20))]
if ARGS.rank_holdout > 0:
    _gp = np.unique(gstat.index.get_level_values('pitcher'))
    HELD = set(np.random.default_rng(SEED).choice(_gp, int(round(ARGS.rank_holdout * len(_gp))), replace=False).tolist())
    gstat = gstat[~gstat.index.get_level_values('pitcher').isin(HELD)]
    log(f'순위 라벨 제외 투수 {len(HELD)}명 / {len(_gp)}명')
RANK_PITCHERS = set(gstat.index.get_level_values('pitcher').tolist())
p_hat = (gstat['wh'] / gstat['sw']).to_numpy()
_c = p_hat.mean() * (1 - p_hat.mean()) / p_hat.var() - 1
PA, PB = p_hat.mean() * _c, (1 - p_hat.mean()) * _c
draws = np.random.default_rng(SEED).beta(PA + gstat['wh'].to_numpy()[:, None], PB + (gstat['sw'] - gstat['wh']).to_numpy()[:, None], size=(len(gstat), 200))
gkey = pd.MultiIndex.from_arrays([gtr['pitcher'].to_numpy(), gtr['pt'].to_numpy()])
gcode = pd.Series(np.arange(len(gstat)), index=gstat.index).reindex(gkey).to_numpy()
okg = ~np.isnan(gcode)
Xg, Mg = XM(gtr[okg])
RANK = {kind: c3.GroupRank(Xg, Mg, gcode[okg].astype(int), p_hat, draws, DEV, kind, Y_MEAN, Y_STD, n_g=min(64, len(gstat)), seed=SEED)
        for kind in ('zib', 'mse')}
log(f'순위 그룹 {len(gstat)}개 (학습기간 투구 {int(okg.sum()):,}구), Beta 사전 a={PA:.1f} b={PB:.1f}')
MANIFEST['rank_groups'] = {'groups': int(len(gstat)), 'rows': int(okg.sum())}

if 'E12' in STAGES or 'E16' in STAGES:
    for lr_ in ([0.05] if SMOKE else [0.05, 0.01, 0.1]):
        m = c3.init_zib_bias(c3.MultiCHIN(basis, heads=2, seed=SEED), y_tr)
        nm = 'E12' if lr_ == 0.05 else f'E12_r{lr_}'
        INFO[nm] = run_or_load(nm, m, train_multi(m, 'zib', LAM11, rank=RANK['zib'], lam_r=lr_, tag=nm))
        MODELS[nm], KIND[nm] = m, 'zib'


# ===========================================================================
# 4b. 원인 진단 (--part diag) : 저장된 체크포인트만 쓴다. 새 학습 없음 (LGBM two-part 분해용 재적합만)
# ===========================================================================
def run_diag():
    D = os.path.join(OUT, 'diag')
    os.makedirs(D, exist_ok=True)
    V = d25[~is_tr & ~d25['waste'].to_numpy()].copy()
    V['pt'] = V['pitch_type'].astype(str)
    V['sw'] = V['description'].isin(ew.SWING_DESC)
    V['wh'] = V['description'].isin(sp.WHIFF_DESC)
    V['xc'] = V['estimated_woba_using_speedangle'].where(V['type'] == 'X')
    Xv, Mv = XM(V)

    # 배치 1024 체크포인트 (같은 구조, 같은 λ)
    alt = {}
    b1 = os.path.join('outputs', 'chin_v3', 'batch1024', 'ckpt')
    for nm, file, heads in (('E10b', 'chin_v3_E10b_seed42.pt', 1), ('E11', f'chin_v3_E11_l{LAM11["o2"]}_seed42.pt', 2),
                            ('E12', 'chin_v3_E12_seed42.pt', 2), ('E12_r0.1', 'chin_v3_E12_r0.1_seed42.pt', 2)):
        m = c3.MultiCHIN(basis, heads=heads, seed=SEED)
        m.load_state_dict(torch.load(os.path.join(b1, file), map_location='cpu', weights_only=False)['state'])
        alt[nm] = m.to(DEV)

    # 투구별 성분 : score = −E[y], ZIB 는 π (헛스윙 확률), μ (접촉 시 Beta 평균)
    comp = {}
    for tag, m, kind in [('E10 (배치 1024)', MODELS['E10'], 'v2'), ('E10b (배치 4096)', MODELS['E10b'], 'mse'), ('E10b (배치 1024)', alt['E10b'], 'mse'),
                         ('E11 (배치 4096)', MODELS['E11'], 'zib'), ('E11 (배치 1024)', alt['E11'], 'zib'),
                         ('E12 (배치 4096)', MODELS['E12'], 'zib'), ('E12 (배치 1024)', alt['E12'], 'zib'),
                         ('E12 λr0.1 (배치 4096)', MODELS['E12_r0.1'], 'zib'), ('E12 λr0.1 (배치 1024)', alt['E12_r0.1'], 'zib')]:
        if kind == 'v2':
            comp[tag] = {'score': -(cv.predict(m, Xv, Mv) * Y_STD + Y_MEAN)}
            continue
        p = c3.predict_parts(m, Xv, Mv, kind, Y_MEAN, Y_STD)
        c = {'score': -p['mean']}
        if kind == 'zib':
            mu = p['a'] / (p['a'] + p['b'])
            c.update({'π (헛스윙 확률)': p['pi'], '−μ (접촉 질)': -mu, 'log(1−π)': np.log1p(-p['pi']), 'log μ': np.log(mu)})
        comp[tag] = c
    Fv = v4.model_frame(V[v4.input_features])[FEATS]
    comp['LGBM v4'] = {'score': -v4.predict(V[v4.input_features])}
    lgp = {k: v for k, v in v4.lgbm.get_params().items() if k not in ('objective', 'class_weight', 'importance_type')}
    lgp['n_jobs'] = ARGS.threads
    fit_rows = pd.concat([tr_rows, es_rows])
    Ff = v4.model_frame(fit_rows[v4.input_features])[FEATS]
    yf = fit_rows['y3'].to_numpy()
    clf = lgb.LGBMClassifier(**lgp).fit(Ff, (yf == 0).astype(int))
    reg = lgb.LGBMRegressor(**lgp).fit(Ff[yf > 0], yf[yf > 0])
    p0, mu_l = clf.predict_proba(Fv)[:, 1], reg.predict(Fv)
    comp['LGBM two-part (각도 보정 전)'] = {'score': -(1 - p0) * mu_l, 'π (헛스윙 확률)': p0, '−μ (접촉 질)': -mu_l,
                                       'log(1−π)': np.log1p(-p0), 'log μ': np.log(np.clip(mu_l, 1e-6, None))}

    # 그룹 (투수×구종, 검증기간 투구 ≥ 100) 평균
    key = pd.MultiIndex.from_arrays([V['pitcher'].to_numpy(), V['pt'].to_numpy()], names=['pitcher', 'pt'])
    base = pd.DataFrame({'n': 1, 'sw': V['sw'].to_numpy(), 'wh': V['wh'].to_numpy(), 'xc': V['xc'].to_numpy()}, index=key)
    g = base.groupby(level=[0, 1]).agg(n=('n', 'sum'), sw=('sw', 'sum'), wh=('wh', 'sum'), xc=('xc', 'mean'))
    keep = g['n'] >= 100
    g = g[keep]
    whiff, xcon = g['wh'] / g['sw'], g['xc']
    gm = {}
    for tag, c in comp.items():
        for part, v in c.items():
            gm[(tag, part)] = pd.Series(v, index=key).groupby(level=[0, 1]).mean()[keep]
    rows = []
    for (tag, part), s in gm.items():
        rows.append({'model': tag, '성분': part, 'ρ whiff%': stats.spearmanr(s, whiff).statistic,
                     'ρ xwOBAcon': stats.spearmanr(s, xcon, nan_policy='omit').statistic})
    t1 = pd.DataFrame(rows)
    # 그룹 분산 분해 : log E[y] = log(1−π) + log μ
    for tag, c in comp.items():
        if 'log μ' in c:
            a, b = gm[(tag, 'log(1−π)')], gm[(tag, 'log μ')]
            va_, vb, cab = a.var(), b.var(), np.cov(a, b)[0, 1]
            tot = va_ + vb + 2 * cab
            t1.loc[(t1['model'] == tag) & (t1['성분'] == 'score'), ['그룹 분산 비중 log(1−π)', '그룹 분산 비중 log μ', '그룹 분산 비중 2cov']] = \
                [va_ / tot, vb / tot, 2 * cab / tot]
    save(t1, 'diag/components.csv', index=False)
    log('성분별 그룹 ρ\n' + t1.round(4).to_string())

    # 잡음 천장 : 검증기간 whiff% 의 그룹 내 절반 나눔 신뢰도 (seed 42, 200회 평균)
    rng_ = np.random.default_rng(SEED)
    Vs = V[V['sw']].assign(gk=pd.MultiIndex.from_arrays([V.loc[V['sw'], 'pitcher'].to_numpy(), V.loc[V['sw'], 'pt'].to_numpy()]).to_numpy())
    Vs = Vs[pd.Index(Vs['gk']).isin(g.index)]
    codes, uniq = pd.factorize(Vs['gk'])
    whv = Vs['wh'].to_numpy().astype(float)
    rs = []
    for _ in range(200):
        half = rng_.uniform(size=len(Vs)) < 0.5
        w1 = np.bincount(codes, whv * half) / np.maximum(np.bincount(codes, half), 1)
        w2 = np.bincount(codes, whv * ~half) / np.maximum(np.bincount(codes, ~half), 1)
        rs.append(stats.spearmanr(w1, w2).statistic)
    r_half = float(np.mean(rs))
    r_full = 2 * r_half / (1 + r_half)
    # 학습기간 whiff% 자체 (순위 라벨) 로 검증 whiff% 를 맞히면
    lab = (gstat['wh'] / gstat['sw']).rename('train_whiff')
    jj = pd.concat([whiff.rename('val_whiff'), lab], axis=1, join='inner')
    noise = {'검증 그룹 수': int(len(g)), '그룹당 스윙 중앙값': float(g['sw'].median()),
             'whiff% 절반 나눔 ρ (평균 200회)': r_half, 'Spearman-Brown 전체 신뢰도': r_full, '천장 ≈ √신뢰도': float(np.sqrt(r_full)),
             '학습기간 whiff% → 검증 whiff% ρ (라벨 그룹)': float(stats.spearmanr(jj['train_whiff'], jj['val_whiff']).statistic),
             '라벨이 있는 검증 그룹 수': int(len(jj))}
    for tag in ('LGBM v4', 'E11 (배치 4096)', 'E12 (배치 4096)', 'E12 (배치 1024)', 'E10 (배치 1024)'):
        s = gm[(tag, 'score')]
        noise[f'{tag} : 같은 그룹 ρ (점수, 검증 whiff%)'] = float(stats.spearmanr(s.reindex(jj.index), jj['val_whiff']).statistic)
        noise[f'{tag} : ρ (점수, 학습기간 whiff%)'] = float(stats.spearmanr(s.reindex(jj.index), jj['train_whiff']).statistic)
    save(pd.Series(noise).to_frame('value'), 'diag/noise_ceiling.csv')
    log('잡음 천장 ' + json.dumps(noise, ensure_ascii=False, indent=1))

    # 설정 간 그룹 점수 일치도
    pairs = [('E10 (배치 1024)', 'E10b (배치 4096)'), ('E10b (배치 4096)', 'E10b (배치 1024)'), ('E11 (배치 4096)', 'E11 (배치 1024)'),
             ('E12 (배치 4096)', 'E12 (배치 1024)'), ('E12 λr0.1 (배치 4096)', 'E12 λr0.1 (배치 1024)'), ('E11 (배치 4096)', 'E12 (배치 4096)'),
             ('E11 (배치 1024)', 'E12 (배치 1024)'), ('LGBM v4', 'E10 (배치 1024)'), ('LGBM v4', 'E12 (배치 4096)'), ('LGBM v4', 'E12 (배치 1024)')]
    agree = pd.DataFrame([{'A': a, 'B': b, '그룹 점수 ρ': stats.spearmanr(gm[(a, 'score')], gm[(b, 'score')]).statistic,
                           '투구별 점수 r': float(np.corrcoef(comp[a]['score'], comp[b]['score'])[0, 1])} for a, b in pairs])
    save(agree, 'diag/agreement.csv', index=False)
    log('설정 간 일치도\n' + agree.round(4).to_string())


if ARGS.part == 'diag':
    run_diag()
    raise SystemExit(0)

# ===========================================================================
# 4. E16 : OOF 잔차 → 규칙 탐색 → 평활 국소 규칙 (E10b · E12 에 각각)
# ===========================================================================
RULE_META = {}
if 'E16' in STAGES:
    Xnp_tr = to_np_nan(Xtr, Mtr)
    rk = tr_rows['game_date'].rank(method='first').to_numpy()
    folds = np.minimum((rk - 1) * 4 // len(rk), 3).astype(int)          # 날짜순 4블록
    rpath = os.path.join(OUT, 'selected_rules.json')
    opath = os.path.join(CKDIR, 'oof_e02.npy')
    if os.path.exists(rpath) and not ARGS.fresh:
        rj = json.load(open(rpath, encoding='utf-8'))
        keys = [tuple(tuple(kk) for kk in r['key']) for r in rj['rules']]
        grid = [np.array(g_) for g_ in rj['grid']]
        oof = np.load(opath)
        log(f'규칙 저장본 사용 ({len(keys)}개)')
        RULE_META = rj['info']
    else:
        PRE_OOF = np.load(opath) if os.path.exists(opath) and not ARGS.fresh else None
        keys, grid, meta, rinfo, oof = oof_and_rules(basis, *TR, folds, ES, LAM, 'E02', CAT_IDX, ia, CMS, 16 if SMOKE else 128, Xnp_tr, Y_MEAN, Y_STD,
                                                     pre_oof=PRE_OOF)
        rinfo['rule_es'] = ARGS.rule_es
        RULE_META = rinfo
        for r_ in meta:
            r_['features'] = [(NUM + CAT)[kk[0]] for kk in r_['key']]
        json.dump({'rules': meta, 'grid': [g_.tolist() for g_ in grid], 'info': rinfo, 'feats': NUM + CAT},
                  open(rpath, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
        np.save(opath, oof)
    MANIFEST['rules'] = {k: v for k, v in RULE_META.items()}
    log('규칙 차수 분포', pd.Series([len(k) for k in keys], dtype=int).value_counts().sort_index().to_dict())
    if not keys:
        log('선택된 규칙이 없음 → E16 생략 (규칙 탐색 결과는 selected_rules.json)')
        STAGES = [s for s in STAGES if s != 'E16']
if 'E16' in STAGES:

    def rule_model(kk, heads, init):
        rs = c3.RuleSet(c3.keys_to_rules(kk, grid, CAT_IDX, ia, CMS), Xtr, Mtr, circ_ms=CMS)
        m = c3.MultiCHIN(basis, heads=heads, rules=rs, seed=SEED)
        m.load_state_dict(init.state_dict(), strict=False)
        return m

    best16 = None
    for M_ in ([16] if SMOKE else [64, 128]):
        kk = keys[:M_]
        m = rule_model(kk, 1, e10b)
        nm = f'E16a_M{M_}'
        inf = run_or_load(nm, m, train_multi(m, 'mse', dict(LAM, r=1e-2), tag=nm))
        inf['M'] = len(kk)
        log(f'{nm} holdout MSE(표준화) {inf["holdout"]:.5f}')
        if best16 is None or inf['holdout'] < best16[0]:
            best16 = (inf['holdout'], m, len(kk), inf)
    M_STAR = best16[2]
    MODELS['E16a'], KIND['E16a'], INFO['E16a'] = best16[1], 'mse', best16[3]
    log('E16a 선택 M', M_STAR)
    rkeys = c3.random_keys(keys[:M_STAR], Xnp_tr, grid, CAT_IDX, seed=SEED)
    log(f'E16r 무작위 규칙 {len(rkeys)}개')
    if rkeys:
        m = rule_model(rkeys, 1, e10b)
        INFO['E16r'] = run_or_load('E16r', m, train_multi(m, 'mse', dict(LAM, r=1e-2), tag='E16r'))
        INFO['E16r']['M'] = len(rkeys)
        MODELS['E16r'], KIND['E16r'] = m, 'mse'
    m = rule_model(keys[:M_STAR], 2, MODELS['E12'])
    INFO['E16b'] = run_or_load('E16b', m, train_multi(m, 'zib', dict(LAM11, r=1e-2), rank=RANK['zib'], lam_r=0.05, tag='E16b'))
    MODELS['E16b'], KIND['E16b'] = m, 'zib'
    # E16t (진단) : E10b + OOF 잔차 트리 그대로 (63잎, holdout 조기 종료)
    base_es = c3.predict_parts(e10b, Xes, Mes, 'mse', Y_MEAN, Y_STD)['mean']
    t0 = time.time()
    TREE16 = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.02, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=SEED, n_jobs=ARGS.threads, verbose=-1)
    TREE16.fit(Xnp_tr, y_tr - oof, eval_set=[(to_np_nan(Xes, Mes), y_es - base_es)], callbacks=[lgb.early_stopping(100, verbose=False)])
    MANIFEST['stages']['E16t'] = {'sec': round(time.time() - t0, 2), 'device': 'cpu (LightGBM)', 'trees': int(TREE16.best_iteration_ or 0)}
    KIND['E16t'] = 'tree'

# ===========================================================================
# 5. 비교군 : LGBM v4 (데이터 기준) · HOF-Net-R P4 seed 42 (웹 운영) · LGBM two-part (tr+es, v4 하이퍼파라미터)
# ===========================================================================
ck = torch.load(os.path.join('outputs', 'hofnet_r', 'hofnet_r_seed42.pt'), map_location='cpu', weights_only=False)
assert ck['num'] == NUM and ck['cat'] == CAT and ck['cats'] == prep.cats, 'HOF-Net-R 변수·범주 불일치'
prep_h = hn.Prep.from_state(NUM, CAT, ck['mean'], ck['std'], ck['cats'])
T_h = lambda df: prep_h(df[FEATS])
hnet = hr.HOFNetR(len(NUM), prep.cat_cards); hnet.load_state_dict(ck['net']); hnet.to(DEV).eval()
zh = hr.ZIBHead(hnet.K * hnet.w.shape[1], hnet.d_r); zh.load_state_dict(ck['zib']); zh.to(DEV).eval()


class TwoPartLGBM:
    """E[y] = (1 − P(y=0)) · E[y | y>0] (분류 + 양수 회귀)"""

    def __init__(self, clf, reg):
        self.clf, self.reg = clf, reg

    def predict(self, Xf):
        return (1 - self.clf.predict_proba(Xf)[:, 1]) * self.reg.predict(Xf)


t0 = time.time()
lgp = {k: v for k, v in v4.lgbm.get_params().items() if k not in ('objective', 'class_weight', 'importance_type')}
lgp['n_jobs'] = ARGS.threads
fit_rows = pd.concat([tr_rows, es_rows])
Ff = v4.model_frame(fit_rows[v4.input_features])[FEATS]
yf = fit_rows['y3'].to_numpy()
clf = lgb.LGBMClassifier(**lgp).fit(Ff, (yf == 0).astype(int))
reg = lgb.LGBMRegressor(**lgp).fit(Ff[yf > 0], yf[yf > 0])
LG2 = sm.AngleAdjustedStuffModel(TwoPartLGBM(clf, reg), FEATS, v4.vaa_coef, vaa_default=getattr(v4, 'vaa_default', None))
MANIFEST['stages']['LGBM two-part'] = {'sec': round(time.time() - t0, 2), 'device': 'cpu (LightGBM)', 'rows': len(fit_rows)}
log('LGBM two-part 학습', round(time.time() - t0, 1), 's')

NAMES = {'E10': 'CHIN E10 (E02 재현)', 'E10b': 'CHIN E10b (E02, v3 루프)', 'E11': 'CHIN E11 (+ZIB)', 'E12': 'CHIN E12 (+ZIB+순위 0.05)',
         'E12_r0.01': 'CHIN E12 순위 0.01 (민감도)', 'E12_r0.1': 'CHIN E12 순위 0.1 (민감도)', 'E16a': 'CHIN E16a (E02+규칙)',
         'E16r': 'CHIN E16r (무작위 규칙 대조)', 'E16b': 'CHIN E16b (E12+규칙)', 'E16t': 'E16t 진단 (E02+잔차 트리)'}
LG, HOF, L2 = 'LGBM v4', 'HOF-Net-R P4 (ZIB)', 'LGBM two-part'


def predict_df(name, df, X=None, M=None):
    """E[y] (원 단위)"""
    if name == LG:
        return v4.predict(df[v4.input_features])
    if name == L2:
        return LG2.predict(df[v4.input_features])
    if name == HOF:
        return hr.zib_predict_net(hnet, zh, T_h(df), M=4, seed=SEED)['mean']
    if X is None:
        X, M = XM(df)
    if name == 'E16t':
        return c3.predict_parts(e10b, X, M, 'mse', Y_MEAN, Y_STD)['mean'] + TREE16.predict(to_np_nan(X, M))
    m, k = MODELS[name], KIND[name]
    if k == 'v2':
        return cv.predict(m, X, M) * Y_STD + Y_MEAN
    return c3.predict_parts(m, X, M, k, Y_MEAN, Y_STD)['mean']


CANDS = [LG, HOF, L2] + [k for k in NAMES if k in KIND]
label = lambda k: NAMES.get(k, k)

# ===========================================================================
# 6. 점 예측 · 분포 지표
# ===========================================================================


def zib_nll_np(y, pi, a, b):
    pi = np.clip(pi, 1e-6, 1 - 1e-6)
    out = -np.log(pi)
    pos = y > 0
    out[pos] = -np.log(1 - pi[pos]) - stats.beta.logpdf(y[pos], a[pos], b[pos])
    return out


preds_va, point = {}, {}
for k in CANDS:
    preds_va[k] = predict_df(k, va_rows, Xva, Mva)
    r = {'RMSE': float(np.sqrt(np.mean((y_va - preds_va[k]) ** 2))), 'R2': float(1 - np.mean((y_va - preds_va[k]) ** 2) / np.var(y_va))}
    dist = None
    if k == HOF:
        dist = hr.zib_predict_net(hnet, zh, T_h(va_rows), seed=SEED)
    elif KIND.get(k) == 'zib':
        dist = c3.predict_parts(MODELS[k], Xva, Mva, 'zib', Y_MEAN, Y_STD)
    if dist is not None:
        zm = hr.zib_metrics(y_va, dist['pi'], dist['a'], dist['b'], dist['mean'])
        r.update({'ZIB NLL': float(zib_nll_np(y_va, dist['pi'], dist['a'], dist['b']).mean()), 'CRPS': zm['CRPS'], '보정 오차': zm['보정 오차'],
                  '0점 Brier': zm['0점 Brier'], '예측 P(0) 평균': zm['예측 P(0) 평균'], '실제 0 비율': zm['실제 0 비율']})
    if k in INFO:
        r.update({'params': INFO[k].get('params'), 'train_sec': INFO[k].get('train_sec'), 'holdout': INFO[k].get('holdout')})
    point[label(k)] = r
point = pd.DataFrame(point).T
save(point, 'point_metrics.csv')
log('점 예측\n' + point.round(5).to_string())

# ===========================================================================
# 7. 구위 점수 지표 (chin_v2_experiment.py 4절과 같은 정의)
# ===========================================================================
stuff_rows, cand = [], {}
d26 = fr[2026]
raw_lgbm = None
for k in CANDS:
    pred = {y: predict_df(k, fr[y], *season_x(y)) if k not in (LG, L2, HOF) else predict_df(k, fr[y]) for y in fr}
    cand[k] = pred[2025]
    sc = v4_scaler if k == LG else sp.StuffScaler().fit(pred[2025][is_tr & ~d25['waste'].to_numpy()])
    col = 's_cur'
    for y in fr:
        rawv = sc.transform(pred[y]).astype('float32')
        fr[y]['raw_cur'] = rawv
        fr[y][col] = pd.Series(rawv, index=fr[y].index).where(~fr[y]['waste'])
    r = {'model': label(k)}
    r.update({f'검증 {a}': v for a, v in validity(fr[2025][~is_tr], col).items()})
    for a, b in [(2024, 2025), (2025, 2026)]:
        mm = pd.concat([pt_means(fr[a], col), pt_means(fr[b], col)], axis=1, join='inner')
        r[f'안정성 r(구위 {a}, 구위 {b})'] = mm.corr().iloc[0, 1]
        ww = pd.concat([pt_means(fr[a], col), pt_whiff(fr[b])], axis=1, join='inner')
        r[f'예측력 ρ(구위 {a}, whiff% {b})'] = stats.spearmanr(ww.iloc[:, 0], ww.iloc[:, 1]).statistic
    for y in (2024, 2026):
        bk = buckets(fr[y], col)
        r[f'{y} Whiff 격차'] = bk.loc['60+', 'whiff'] - bk.loc['<40', 'whiff']
    r['투수×구종 내 corr(점수, 높이 정규화)'] = within_corr(d26, col, 'plate_z_norm')
    if k == LG:
        raw_lgbm = d26['raw_cur'].to_numpy().copy()
    else:
        r['LGBM v4 와의 투구별 점수 상관 (2026)'] = float(np.corrcoef(d26['raw_cur'], raw_lgbm)[0, 1])
    stuff_rows.append(r)
    log('구위 지표', label(k), round(r['검증 투수×구종 ρ(구위, whiff%)'], 4))
stuff = pd.DataFrame(stuff_rows).set_index('model')

# 투수×구종 그룹 (원점수 평균) : 전체 · 구종 내 ρ, 투수 군집 bootstrap
B = 200 if SMOKE else 1000
rng = np.random.default_rng(SEED)
dv = fr[2025][~is_tr].copy()
dv['swing'], dv['whiff'] = dv['description'].isin(ew.SWING_DESC), dv['description'].isin(sp.WHIFF_DESC)
for k, v in cand.items():
    dv[k] = pd.Series(-v[~is_tr], index=dv.index).where(~dv['waste'])
pp = dv.groupby(['pitcher', 'pitch_type'], observed=True).agg(n=('swing', 'size'), sw=('swing', 'sum'), wh=('whiff', 'sum'),
                                                               **{k: (k, 'mean') for k in cand}).query('n >= 100').reset_index()
pp['wr'] = pp['wh'] / pp['sw']
rho = lambda s, k: stats.spearmanr(s[k], s['wr']).statistic
pt_ = pp['pitch_type'].astype(str)
for k in cand:
    stuff.loc[label(k), '원점수 그룹 ρ whiff'] = rho(pp, k)
    stuff.loc[label(k), '포심 내 ρ (원점수)'] = rho(pp[pt_ == 'FF'], k) if (pt_ == 'FF').sum() > 5 else np.nan
    within = [rho(pp[pt_ == t], k) for t in pt_.unique() if (pt_ == t).sum() >= 10]
    stuff.loc[label(k), '구종 내 ρ 평균 (macro)'] = float(np.mean(within)) if within else np.nan
save(stuff, 'stuff_metrics.csv')
log('구위 지표\n' + stuff.T.round(4).to_string())

pits = pp['pitcher'].unique()
grp = {p_: np.where(pp['pitcher'].to_numpy() == p_)[0] for p_ in pits}
pairs_cmp = [(k, LG) for k in cand if k != LG] + [(k, HOF) for k in cand if k not in (LG, HOF, L2)]
for a, b in (('E11', 'E10b'), ('E12', 'E11'), ('E16a', 'E10b'), ('E16b', 'E12'), ('E16a', 'E16r'), ('E10b', 'E10')):
    if a in cand and b in cand:
        pairs_cmp.append((a, b))
rb = {pc: [] for pc in pairs_cmp}
for _ in range(B if len(pits) >= 10 else 0):
    s = pp.iloc[np.concatenate([grp[p_] for p_ in rng.choice(pits, len(pits))])]
    base = {k: rho(s, k) for k in cand}
    for a, b in pairs_cmp:
        rb[(a, b)].append(base[a] - base[b])
rho_boot = pd.DataFrame({f'{label(a)} − {label(b)}': {'ρ 차이 (원점수 그룹)': rho(pp, a) - rho(pp, b),
                                                      '95% CI 하한': float(np.quantile(v, 0.025)) if v else np.nan,
                                                      '95% CI 상한': float(np.quantile(v, 0.975)) if v else np.nan} for (a, b), v in rb.items()}).T
save(rho_boot, 'bootstrap_rho_whiff.csv')
log(f'ρ whiff bootstrap (투수×구종 {len(pp)}개)\n' + rho_boot.round(4).to_string())

# 순위 라벨에 쓰인 투수(seen) vs 안 쓰인 투수(unseen) 의 검증 그룹 ρ — 순위 손실이 투수를 외웠는지 점검
seen = pp['pitcher'].isin(RANK_PITCHERS).to_numpy()
su_rows = {}
for nm_, msk in (('seen', seen), ('unseen', ~seen)):
    sub = pp[msk]
    if len(sub) < 10:
        continue
    for k in cand:
        su_rows.setdefault(label(k), {})[f'ρ {nm_} (그룹 {len(sub)})'] = rho(sub, k)
    sp_ = sub['pitcher'].unique()
    sg_ = {p_: np.where(sub['pitcher'].to_numpy() == p_)[0] for p_ in sp_}
    bd = {k: [] for k in cand if k != LG}
    for _ in range(B if len(sp_) >= 10 else 0):
        s = sub.iloc[np.concatenate([sg_[p_] for p_ in rng.choice(sp_, len(sp_))])]
        b0 = rho(s, LG)
        for k in bd:
            bd[k].append(rho(s, k) - b0)
    for k, v in bd.items():
        if v:
            su_rows[label(k)][f'Δρ vs LGBM {nm_} CI'] = f'{rho(sub, k) - rho(sub, LG):+.4f} [{np.quantile(v, 0.025):+.4f}, {np.quantile(v, 0.975):+.4f}]'
seen_unseen = pd.DataFrame(su_rows).T
save(seen_unseen, 'seen_unseen.csv')
log(f'순위 라벨 투수 seen {int(seen.sum())} / unseen {int((~seen).sum())} 그룹\n' + seen_unseen.to_string())

# RMSE bootstrap vs LGBM v4
pit = va_rows['pitcher'].to_numpy()
upit, inv = np.unique(pit, return_inverse=True)
cnt = np.stack([np.bincount(rng.integers(0, len(upit), len(upit)), minlength=len(upit)) for _ in range(B)])
w = cnt[:, inv]
ref = (y_va - preds_va[LG]) ** 2
boot = {}
for k, v in preds_va.items():
    if k == LG:
        continue
    s_ = (y_va - v) ** 2
    d_ = np.sqrt((w * s_).sum(1) / w.sum(1)) - np.sqrt((w * ref).sum(1) / w.sum(1))
    boot[label(k)] = {'RMSE 차이 (모델 − LGBM)': float(np.sqrt(s_.mean()) - np.sqrt(ref.mean())),
                      '95% CI 하한': float(np.quantile(d_, 0.025)), '95% CI 상한': float(np.quantile(d_, 0.975))}
boot = pd.DataFrame(boot).T
save(boot, 'bootstrap_rmse.csv')
log('RMSE bootstrap\n' + boot.round(5).to_string())
del w

# ===========================================================================
# 8. 설명 구조 : 차수별 분산 비중 (규칙은 곱측도 정제) · 선택 규칙
# ===========================================================================
va_nw = va_rows[~va_rows['waste'].to_numpy()].sample(min(int((~va_rows['waste']).sum()), 20000), random_state=SEED)
Xs, Ms = XM(va_nw)
shares = {}
for k in ('E10b', 'E11', 'E12', 'E16a', 'E16r', 'E16b'):
    if k not in MODELS:
        continue
    for h, hn_ in enumerate(['whiff logit', 'contact logit'] if KIND[k] == 'zib' else ['y (표준화)']):
        shares[f'{label(k)} · {hn_}'] = order_shares(MODELS[k], Xs, Ms, head=h)
shares = pd.DataFrame(shares).T
save(shares, 'order_shares.csv')
log('차수별 분산 비중\n' + shares.round(4).to_string())

# ===========================================================================
# 9. 판정 (사전 등록)
# ===========================================================================
ref10 = 'E10' if 'E10' in cand else 'E10b'
nx, stab = '예측력 ρ(구위 2025, whiff% 2026)', '안정성 r(구위 2025, 구위 2026)'
verdict = {}
for k in cand:
    if k in (LG, L2, 'E16t') or k.startswith('E12_r'):
        continue
    rr = rho_boot.loc[f'{label(k)} − {label(LG)}'] if f'{label(k)} − {label(LG)}' in rho_boot.index else None
    sr = stuff.loc[label(k)]
    v = {'ρ whiff (20–80)': float(sr['검증 투수×구종 ρ(구위, whiff%)']), '원점수 그룹 ρ': float(sr['원점수 그룹 ρ whiff']),
         'Δρ vs LGBM (원점수)': float(rr['ρ 차이 (원점수 그룹)']) if rr is not None else np.nan,
         'Δρ CI 하한': float(rr['95% CI 하한']) if rr is not None else np.nan,
         '비열등 (CI 하한 > −0.02)': bool(rr is not None and rr['95% CI 하한'] > -0.02),
         '다음 시즌 ρ': float(sr[nx]), '안정성 r': float(sr[stab])}
    if k != HOF:
        r10 = stuff.loc[label(ref10)]
        v['다음 시즌 · 안정성이 E10 보다 0.005 넘게 낮지 않음'] = bool(sr[nx] >= r10[nx] - 0.005 and sr[stab] >= r10[stab] - 0.005)
        v['채택 조건 충족'] = bool(v['비열등 (CI 하한 > −0.02)'] and v['다음 시즌 · 안정성이 E10 보다 0.005 넘게 낮지 않음'])
    verdict[label(k)] = v
summary = {'unit': UNIT, 'device': DEV_INFO, 'batch': BATCH, 'lr': LR,
           'n': {'train': len(tr_rows), 'holdout': len(es_rows), 'valid': len(va_rows), 'pp_groups': int(len(pp))},
           'E10_repro': MANIFEST.get('E10_repro'), 'info': INFO, 'rules': RULE_META, 'verdict': verdict, 'smoke': SMOKE, 'total_sec': time.time() - T0}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
write_manifest()
log('판정', json.dumps(verdict, ensure_ascii=False, indent=1))
log('끝')
