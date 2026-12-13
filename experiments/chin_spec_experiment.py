"""
CHIN v2 · v3 사양 충실 재실행 (seed 42, 실험용 — 운영 모델 · models/ · web/ 미변경)
사양 추적표 : outputs/chin_spec/spec_trace.csv (항목 ID 를 주석에 [V3-xx] · [V2-xx] · [I-xx] 로 표시)

실행 : python experiments/chin_spec_experiment.py --part PART [--smoke] [--device auto|cpu|cuda] [--threads 8] [--fresh] [--only E11,E12]
  unit     : 단위 점검
  repro    : E10 = 기존 E02 재현 (캐시 특성 · 기존 분할 · chin_v2.fit 그대로). |Δρ| > 0.002 면 중단 (exit 2)
  v3       : outer 3 fold 중첩 선택 E10s → E11 → E12 → E14 · E15 · E16 · E17 · E18, 선택 구성 + 대조군 final 재학습
  v2       : final 창 holdout 선택 (v2 사양) E01 · E02 격자 → E03 → E04a · E04b → E05 (+ 대조군)
  e19      : 통과 요소 통합 (outer 판정) → outer · final 평가 · Pareto
  e13      : E19 구성 (+LightGBM) 을 2024 + 2025 tr 로 재학습
  synth_v3 · synth_v2 : 합성 SCM (생성 seed 42 하나)
  final    : final 창 (2025 va) 전체 지표 · 투수 군집 bootstrap · 설명 분석 · 사전 등록 판정 → outputs/chin_spec/tables · summary.json
학습 공통 : AdamW · 배치 1024 (v2 는 {512, 1024, 2048} 격자) · TF32 끔 · 조기 종료 = 내부 시간 블록 지표 (v3 : es 그룹 ρ, v2 : es MSE)
"""
import _root  # noqa: F401
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
import traceback
import warnings
from itertools import combinations, product

os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count()))
import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chin_spec as cs  # noqa: E402
import chin_spec_data as D  # noqa: E402
import chin_spec_effects as fx  # noqa: E402
import chin_v2 as cv  # noqa: E402

warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')
ap = argparse.ArgumentParser()
ap.add_argument('--part', required=True, choices=['unit', 'repro', 'v3', 'v2', 'e19', 'e13', 'synth_v3', 'synth_v2', 'final'])
ap.add_argument('--smoke', action='store_true')
ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda', 'mps'])
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--fresh', action='store_true')
ap.add_argument('--only', default='')
ARGS = ap.parse_args()
SMOKE, SEED = ARGS.smoke, 42
EPOCHS, PATIENCE = (2 if SMOKE else 30), 4
B_BOOT = 50 if SMOKE else 1000
ONLY = set(ARGS.only.split(',')) - {''}
OUT = os.path.join(D.OUTD, 'smoke', f'dev_{ARGS.device}') if SMOKE else D.OUTD
for sub in ('runs', 'ckpt', 'tables', 'logs', 'inner'):
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(OUT, 'logs', f'{ARGS.part}_log.txt'), 'a', encoding='utf-8')


def log(*a):
    s = f'[{time.time() - T0:7.0f}s] ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + '\n'); LOG.flush()


torch.backends.cuda.matmul.allow_tf32 = False                        # [V3-66]
torch.backends.cudnn.allow_tf32 = False
DEV, DEV_INFO = cv.pick_device(ARGS.device, ARGS.threads, log=log)
log('시작', vars(ARGS))
MAN_PATH = os.path.join(OUT, f'run_manifest_{ARGS.part}.json')
MANIFEST = {'args': vars(ARGS), 'device': DEV_INFO, 'seed': SEED, 'runs': {}, 'failed': [], 'windows': {}}
REG_PATH = os.path.join(OUT, 'registry.json')
REG = json.load(open(REG_PATH, encoding='utf-8')) if os.path.exists(REG_PATH) else {}


def write_manifest():
    MANIFEST['total_sec'] = time.time() - T0
    json.dump(MANIFEST, open(MAN_PATH, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


def save_reg():
    json.dump(REG, open(REG_PATH, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


def save_tab(df, name, **kw):
    df.to_csv(os.path.join(OUT, 'tables', name), encoding='utf-8-sig', **kw)


def G(full, smoke=None):
    """격자 : smoke 에서는 앞 1개 (또는 지정값)"""
    return (smoke if smoke is not None else full[:1]) if SMOKE else full


NAMES = D.NUM + D.CAT
P = len(NAMES)
PAIRS = list(combinations(range(P), 2))
TRIPLES = list(combinations(range(P), 3))
CAT_IDX = D.CAT_IDX
NUM_IDX = list(range(len(D.NUM)))

# ===========================================================================
# 1. 데이터 · 창
# ===========================================================================
FR, HITS, WINS, CTX = None, None, {}, {}
OUTER = ['outer4', 'outer5', 'outer6']


def data():
    global FR, HITS
    if FR is None:
        FR = D.load_frames(smoke=SMOKE, seed=SEED)
        HITS = {y: D.hit_table(y, log=log) for y in (2024, 2025)}
        MANIFEST['alignment'] = D.check_alignment(FR, HITS)


def W(name):
    if name not in WINS:
        data()
        if '_in' in name:
            base, k = name.split('_in')
            WINS[name] = D.inner_window(W(base), int(k), log=log)
        elif name.startswith('outer'):
            WINS.update(D.make_windows(FR, HITS, ['outer'], log=log, smoke=SMOKE, seed=SEED))
        else:
            WINS.update(D.make_windows(FR, HITS, [name], log=log, smoke=SMOKE, seed=SEED))
        MANIFEST['windows'][name] = WINS[name].manifest()
        write_manifest()
    return WINS[name]


def nonwaste(d):
    return d[~d['waste'].fillna(False).to_numpy()]


class Groups:
    """투수×구종 그룹. 기존 평가 정의 (chin_v2_experiment 4절 · hofnet_experiment.validity) 그대로 :
    그룹 투구 수 n · 스윙 · 헛스윙은 waste 포함 전체 투구로 세고 (n ≥ min_n), 그룹 점수 평균은 waste 가 아닌 투구만.
    whiff% = 헛스윙 / 전체 스윙 (파울 포함) [V3-04]. xwOBAcon = 타구 (type X) 평균"""

    def __init__(self, d, min_n, min_n_pitcher=300):
        key = d['pitcher'].astype('int64').astype(str).to_numpy() + '|' + d['pt'].to_numpy()
        codes, uniq = pd.factorize(key)
        nw = ~d['waste'].fillna(False).to_numpy().astype(bool)
        sw = np.bincount(codes, weights=d['swing'].to_numpy(float))
        wh = np.bincount(codes, weights=d['whiff'].to_numpy(float))
        n = np.bincount(codes)
        n_nw = np.bincount(codes, weights=nw.astype(float))
        xc = d['estimated_woba_using_speedangle'].where(d['type'] == 'X').to_numpy('float64', na_value=np.nan)
        xcs = np.bincount(codes, weights=np.nan_to_num(xc))
        xcn = np.bincount(codes, weights=np.isfinite(xc).astype(float))
        keep = (n >= min_n) & (sw > 0) & (n_nw > 0)
        remap = np.full(len(n), -1)
        remap[keep] = np.arange(keep.sum())
        self.code = np.where(nw, remap[codes], -1)                 # 점수 평균에 들어가는 행 (waste 아님)
        self.n, self.G = n_nw[keep].astype(float), int(keep.sum())
        self.wr = (wh / sw)[keep]
        self.xc = np.where(xcn > 0, xcs / np.maximum(xcn, 1), np.nan)[keep]
        u = np.asarray(uniq)[keep]
        self.pt = np.array([s.split('|')[1] for s in u])
        self.pitcher = np.array([int(s.split('|')[0]) for s in u])
        pc, _ = pd.factorize(d['pitcher'].astype('int64').to_numpy())
        pn, psw = np.bincount(pc), np.bincount(pc, weights=d['swing'].to_numpy(float))
        pwh = np.bincount(pc, weights=d['whiff'].to_numpy(float))
        pn_nw = np.bincount(pc, weights=nw.astype(float))
        pk = (pn >= min_n_pitcher) & (psw > 0) & (pn_nw > 0)
        pr = np.full(len(pn), -1)
        pr[pk] = np.arange(pk.sum())
        self.pcode, self.pn, self.pwr = np.where(nw, pr[pc], -1), pn_nw[pk].astype(float), (pwh / np.maximum(psw, 1))[pk]

    def means(self, q):
        ok = self.code >= 0
        return np.bincount(self.code[ok], weights=q[ok], minlength=self.G) / self.n

    def metrics(self, q, light=False):
        S = self.means(q)
        sr = lambda a, b: float(stats.spearmanr(a, b, nan_policy='omit').statistic) if len(a) > 3 else np.nan
        r = {'rho': sr(S, self.wr), 'groups': self.G}
        if light:
            return r
        r['rho_xw'] = sr(S, self.xc)
        within, wts = [], []
        for t in np.unique(self.pt):
            m = self.pt == t
            if m.sum() >= 10:
                within.append(sr(S[m], self.wr[m])); wts.append(m.sum())
        r['rho_macro'] = float(np.mean(within)) if within else np.nan                 # [V3-30]
        r['rho_micro'] = float(np.average(within, weights=wts)) if within else np.nan
        r['rho_ff'] = sr(S[self.pt == 'FF'], self.wr[self.pt == 'FF']) if (self.pt == 'FF').sum() >= 10 else np.nan
        ok = self.pcode >= 0
        Sp = np.bincount(self.pcode[ok], weights=q[ok], minlength=len(self.pn)) / self.pn
        r['rho_pitcher'] = sr(Sp, self.pwr)
        return r


class WCtx:
    """창별 장치 텐서 · 그룹 · Q 표본 · 기저 캐시"""

    def __init__(self, name):
        w = W(name)
        self.name, self.win = name, w
        self.fit_cpu = w.get('fit')
        self.fit = tuple(t.to(DEV) for t in self.fit_cpu)
        self.es = w.get('es', DEV)
        self.ym, self.ys = w.y_mean, w.y_std
        self.n_fit = len(self.fit[0])
        self.row_ids = torch.arange(self.n_fit, device=DEV)
        self.es_all = w.all_es                                   # waste 포함 (Groups 가 점수 평균에서만 제외)
        self.es_groups = Groups(self.es_all, 10 if SMOKE else 30)
        self.es_XM = tuple(t.to(DEV) for t in w.xm(self.es_all))
        self.has_eval = len(w.eval) > 0
        if self.has_eval:
            self.ev_all = w.all_eval
            self.ev_groups = Groups(self.ev_all, 30 if SMOKE else 100, 100 if SMOKE else 300)
            self.ev_XM = w.xm(self.ev_all)
            self.ev = w.get('eval')
        Xc, Mc = self.fit_cpu[0], self.fit_cpu[1]
        self.Q = tuple(t.to(DEV) for t in cs.q_sample(Xc, Mc, 16384 if SMOKE else 65536, seed=SEED))
        self.Qproj = tuple(t.to(DEV) for t in cs.q_sample(Xc, Mc, 2048 if SMOKE else 16384, seed=SEED + 1))     # 고정 기준 표본 [V2-09]
        self.Qind = tuple(t.to(DEV) for t in cs.q_sample(Xc, Mc, 2048 if SMOKE else 16384, seed=SEED + 2))      # 독립 기준 표본
        self.bases = {}

    def basis(self, ns=7, K=2):
        if (ns, K) not in self.bases:
            self.bases[(ns, K)] = cs.make_basis(self.fit_cpu[0], self.fit_cpu[1], D.KINDS, self.win.cms, ns, K, seed=SEED).to(DEV)
        return self.bases[(ns, K)]


def ctx(name):
    if name not in CTX:
        CTX[name] = WCtx(name)
    return CTX[name]


# ===========================================================================
# 2. 모델 구성 · 학습 · 캐시
# ===========================================================================
V3_BASE = dict(family='v3', head='mse', n_spline=7, fourier_k=2, rank=8, pair=True, triple=True, members=1, lr=1e-3, batch=1024,
               lam_s=0.01, lam_sm=0.001, omega='linear', rank_loss=None, kd=None, ikd=None, rules=None, adaptive=False, stage_b=True)
V2_BASE = dict(family='v2', head='mse', n_spline=7, fourier_k=2, rank=8, pair=True, triple=True, members=1, lr=1e-3, batch=1024,
               l_int=1e-2, lam_smooth=1e-3, gate=None, h=32, l_gate=1e-3, resid_order=None, init=None, indep=0, n_proto=256, K=64,
               ref_hard=False)
KIND = lambda cfg: 'mse' if cfg['head'] == 'mse' else 'zib'
HEADS = {'mse': 1, 'zib': 2, 'zib_in': 3}
MODELS = {}
GATE_PREFIX = ('tok_w', 'tok_id', 'pair_emb', 'gate_mlp', 'ref_proj', 'ctx_mlp')


def V3(**kw):
    c = copy.deepcopy(V3_BASE); c.update(kw)
    return c


def V2(**kw):
    c = copy.deepcopy(V2_BASE); c.update(kw)
    return c


def strip(cfg):
    """해시용 : 이름 · 설명 키는 빼고 구성만"""
    return {k: (strip(v) if isinstance(v, dict) else v) for k, v in cfg.items() if k not in ('name', 'desc')}


PROJ_VERSION = {2: 'exact-lstsq-v2', 3: 'kernel-ridge-gcv-v1'}       # 투영 방식이 바뀌면 캐시 무효화


def cfg_id(cfg):
    c_ = strip(cfg)
    if cfg.get('gate'):
        c_['_proj'] = PROJ_VERSION.get(cfg.get('resid_order'), 'none')
    s = json.dumps(c_, sort_keys=True, default=str)
    return f"{cfg.get('name', 'cfg')}_{hashlib.sha1(s.encode()).hexdigest()[:10]}"


def load_compatible(dst, src):
    sd, own = src.state_dict(), dst.state_dict()
    n = 0
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape and not k.startswith(('basis.', 'rules.', 'ref.', 'proj_res.')):
            own[k] = v.clone(); n += 1
    dst.load_state_dict(own)
    return n


def build(wname, cfg):
    wc = ctx(wname)
    basis = wc.basis(cfg['n_spline'], cfg['fourier_k'])
    heads = HEADS[cfg['head']]
    rules = rules_for(wname, cfg['rules']) if cfg.get('rules') else None
    gate = cfg.get('gate')
    ref = reference_for(wname, cfg) if gate in ('ref', 'ref_global', 'ref_random', 'mlp') else None

    def mk(_):
        m = cs.CHINS(basis, heads=heads, rank=cfg['rank'], use_pair=cfg['pair'], use_triple=cfg['triple'], rules=rules,
                     members=1 if cfg.get('indep') else cfg['members'], gate=gate, h=cfg.get('h', 32), ref=ref, seed=SEED)
        if heads >= 2:
            cs.init_zib_bias(m, wc.fit_cpu[2])
            if heads == 3:
                with torch.no_grad():
                    m.bias[:, 2] = 1.0                            # softplus(1) — 상수 κ 초기값과 같음
        return m
    m = cs.IndepEnsemble(mk, cfg['indep']) if cfg.get('indep') else mk(None)
    if gate is not None:
        m.proj_res = cs.make_projection(basis.p, basis.d, cfg['resid_order'], (cfg['members'], heads), basis.used, len(wc.Qproj[0]))
    return m.to(DEV)


def es_eval_fn(wname, cfg):
    wc = ctx(wname)
    kind = KIND(cfg)
    v2 = cfg['family'] == 'v2'

    def fn(model):
        pr = cs.predict(model, *wc.es_XM, kind, wc.ym, wc.ys)
        rho = wc.es_groups.metrics(-pr['mean'], light=True)['rho']
        Xe, Me, ye = wc.es
        with torch.no_grad():
            model.eval()
            f = torch.cat([model(Xe[i:i + 8192], Me[i:i + 8192]) for i in range(0, len(Xe), 8192)])
            if kind == 'mse':
                loss = float(((f[..., 0].mean(1) - (ye - wc.ym) / wc.ys) ** 2).mean())     # 앙상블 평균 holdout MSE (표준화)
            else:
                loss = float(cs.member_loss(model, f, ye, kind, wc.ym, wc.ys))
        if v2:
            return -loss, {'es_mse_std': loss, 'es_rho': rho}
        return (rho if np.isfinite(rho) else -1.0), {'es_rho': rho, 'es_loss': loss}
    return fn


def fit_cfg(wname, cfg, extra=None):
    wc = ctx(wname)
    c = dict(lr=cfg['lr'], wd=1e-4, epochs=EPOCHS, patience=PATIENCE, batch=cfg['batch'], seed=SEED, clip=5.0, Qpool=wc.Q,
             head_scale=torch.ones(HEADS[cfg['head']], device=DEV), q_batch=1024, fn_every=4, rank_every=4, ikd_every=4,
             XQ_proj=wc.Qproj[0], MQ_proj=wc.Qproj[1], proj_every_steps=25)
    if cfg['family'] == 'v3':
        c['lam'] = {'s': cfg['lam_sm'], 'fs': cfg['lam_s'], 'omega': cfg['omega']}
        if cfg.get('rules'):
            c['purify'] = cfg['rules'].get('purify', True)
    else:
        c['lam'] = {'s': cfg['lam_smooth'], 'o2': cfg['l_int'] if cfg['pair'] else 0, 'o3': 3 * cfg['l_int'] if cfg['triple'] else 0,
                    'c': cfg['l_gate'] if cfg.get('gate') else 0}
    c.update(extra or {})
    return c


def objective_terms(wname, cfg):
    """순위 · 증류 · 상호작용 증류 객체 (v3)"""
    out = {}
    if cfg.get('rank_loss'):
        out['rank'], out['lam_r'] = rank_obj(wname, cfg), cfg['rank_loss']['lam']
    if cfg.get('kd'):
        out['kd'], out['lam_d'] = kd_obj(wname, cfg['kd']['target']), cfg['kd']['lam']
    if cfg.get('ikd'):
        out['ikd'], out['lam_i'] = ikd_obj(wname, cfg['ikd']['delta']), cfg['ikd']['lam']
    return out


def zero_head_grad_hooks(model, head):
    hs = []
    for q in model.coef_params():
        hs.append(q.register_hook(lambda g, h=head: g.index_fill(1, torch.tensor([h], device=g.device), 0.0)))
    return hs


def train_v3(wname, cfg, model, tag):
    wc = ctx(wname)
    kind = KIND(cfg)
    es = es_eval_fn(wname, cfg)
    obj = objective_terms(wname, cfg)
    hist, info = [], {}
    full = fit_cfg(wname, cfg, obj)
    # Stage A : 구조 탐색 [V3-35]. 규칙 · adaptive rank 는 기준 모델 (init) 이 Stage A
    if cfg.get('init'):
        base, _ = run(wname, cfg['init'])
        info['init_copied'] = load_compatible(model, base.to(DEV))
    else:
        sA, h = cs.fit(model, wc.fit, kind, DEV, wc.ym, wc.ys, es, full, log=log, tag=f'{tag} A', row_ids=wc.row_ids)
        hist += [dict(r, phase='A') for r in h]
        info['A_select'] = sA
    if cfg.get('adaptive'):                                         # [I-05]
        masks = cs.adaptive_rank_masks(model, *wc.Q[:2])
        with torch.no_grad():
            for nm_, (mk_, ranks) in masks.items():
                getattr(model, nm_).copy_(mk_)
                info[f'{nm_}_ranks'] = pd.Series(ranks).value_counts().sort_index().to_dict()
        log(f'  {tag} adaptive rank : 2차 {info.get("mask2_ranks")} · 3차 {info.get("mask3_ranks")}')
    # Stage B : 기저 고정 재적합
    if cfg.get('stage_b', True):
        t0 = time.time()
        simple = kind == 'mse' and cfg['members'] == 1 and not cfg.get('gate') and not cfg.get('indep')
        if simple:
            info['B'] = cs.stage_b_sgr(model, wc.fit[0], wc.fit[1], (wc.fit[2] - wc.ym) / wc.ys, lam1=cfg['lam_s'], lam2=1e-4,
                                       iters=200 if SMOKE else 20000, log=log)
        else:                                                       # ZIB : 고정 precision 헤드별 계수 재적합
            cB = fit_cfg(wname, cfg)
            cB['lam'] = {'fs': cfg['lam_s'], 'omega': cfg['omega']}
            hooks = zero_head_grad_hooks(model, 2) if HEADS[cfg['head']] == 3 else []
            sB, h = cs.fit(model, wc.fit, kind, DEV, wc.ym, wc.ys, es, cB, log=log, tag=f'{tag} B', params=model.coef_params(), row_ids=wc.row_ids)
            for hk in hooks:
                hk.remove()
            hist += [dict(r, phase='B') for r in h]
            info['B'] = {'select': sB}
        info['B_sec'] = time.time() - t0
        info['B_select'] = es(model)[0]
    # Stage C : 결합 AdamW [V3-36]
    sC, h = cs.fit(model, wc.fit, kind, DEV, wc.ym, wc.ys, es, full, log=log, tag=f'{tag} C', row_ids=wc.row_ids)
    hist += [dict(r, phase='C') for r in h]
    info['C_select'] = sC
    return hist, info


def gate_params(model):
    return [q for n_, q in model.named_parameters() if n_.startswith(GATE_PREFIX)]


def train_v2(wname, cfg, model, tag):
    wc = ctx(wname)
    es = es_eval_fn(wname, cfg)
    hist, info = [], {}
    c = fit_cfg(wname, cfg)
    if cfg.get('gate'):
        base, _ = run(wname, cfg['init'])                           # 정적 항은 이전 단계에서 시작 [V2-02]
        info['init_copied'] = load_compatible(model, base.to(DEV))
        c1 = dict(c, lr=1e-3)
        s1, h = cs.fit(model, wc.fit, 'mse', DEV, wc.ym, wc.ys, es, c1, log=log, tag=f'{tag} gate', params=gate_params(model), row_ids=wc.row_ids)
        hist += [dict(r, phase='gate') for r in h]
        c2 = dict(c, lr=3e-4)
        s2, h = cs.fit(model, wc.fit, 'mse', DEV, wc.ym, wc.ys, es, c2, log=log, tag=f'{tag} joint', row_ids=wc.row_ids)
        hist += [dict(r, phase='joint') for r in h]
        info['select'] = s2
        info['proj'] = model.proj_res.info
        info['indep_lower_share'], info['proj_instability'] = cs.lower_order_residual(model, *wc.Qind, stability=True)   # [V2-09]
        log(f'  {tag} 투영 {model.proj_res.info} · 독립 표본 하위 차수 잔존 비율 {info["indep_lower_share"]:.2e}'
            f' · 투영 불안정도 ‖P_Q h̃ − P_Q2 h̃‖²/‖h̃‖² {info["proj_instability"]:.3f}')
    else:
        s, h = cs.fit(model, wc.fit, 'mse', DEV, wc.ym, wc.ys, es, c, log=log, tag=tag, row_ids=wc.row_ids)
        hist += h
        info['select'] = s
    return hist, info


def eval_model(wname, model, kind):
    """창 평가 구간 : 그룹 ρ (전체 · xwOBAcon · 구종 내 macro/micro · 포심 · 투수) + 표본 RMSE · NLL · ECE"""
    wc = ctx(wname)
    if not wc.has_eval:
        return {}
    pr = cs.predict(model, *wc.ev_XM, kind, wc.ym, wc.ys)
    r = wc.ev_groups.metrics(-pr['mean'])
    Xe, Me, ye = wc.ev
    ps = cs.predict(model, Xe, Me, kind, wc.ym, wc.ys)
    y = ye.numpy().astype('float64')
    r.update(point_metrics(y, ps, kind))
    return r


def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(q, p, side='right') - 1, 0, bins - 1)
    out = 0.0
    for k in range(bins):
        m = b == k
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def point_metrics(y, ps, kind):
    m = ps['mean'] if isinstance(ps, dict) else ps
    r = {'rmse': float(np.sqrt(np.mean((y - m) ** 2))), 'r2': float(1 - np.mean((y - m) ** 2) / np.var(y)), 'mae': float(np.mean(np.abs(y - m))),
         'ece': ece(y, m)}
    if isinstance(ps, dict) and kind == 'zib':
        pi, mu, kap = ps['pi'].mean(1), ps['mu'].mean(1), ps['kappa'].mean(1)
        r.update(zib_dist_metrics(y, pi, mu, kap))
    elif isinstance(ps, dict) and 'pi' in ps:                      # LightGBM two-part : π 만
        r['brier0'] = float(np.mean((ps['pi'] - (y == 0)) ** 2))
        r['ece0'] = ece((y == 0).astype(float), ps['pi'])
    return r


def zib_dist_metrics(y, pi, mu, kap, n_grid=200):
    """ZIB NLL · 0점 Brier · 0점 보정 · CRPS (수치 적분) [V3-46 · V3-60]"""
    a, b = np.clip(mu * kap, 1e-6, None), np.clip((1 - mu) * kap, 1e-6, None)
    pos = y > 0
    nll = -np.log(np.clip(pi, 1e-9, 1))
    nll[pos] = -np.log(np.clip(1 - pi[pos], 1e-9, 1)) - stats.beta.logpdf(np.clip(y[pos], 1e-6, 1 - 1e-6), a[pos], b[pos])
    grid = (np.arange(n_grid) + 0.5) / n_grid
    crps = np.zeros(len(y))
    for i0 in range(0, len(y), 4096):
        sl = slice(i0, i0 + 4096)
        Fz = pi[sl, None] + (1 - pi[sl, None]) * stats.beta.cdf(grid[None], a[sl, None], b[sl, None])
        H = (grid[None] >= y[sl, None]).astype(float)
        crps[sl] = ((Fz - H) ** 2).mean(1)
    return {'zib_nll': float(nll.mean()), 'crps': float(crps.mean()), 'brier0': float(np.mean((pi - (y == 0)) ** 2)),
            'ece0': ece((y == 0).astype(float), pi), 'p0_pred': float(pi.mean()), 'p0_obs': float((y == 0).mean())}


def ckpt_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()[:16]


def run(wname, cfg):
    """(창, 구성) 학습 또는 저장본 적재. 반환 (model, res). 실패 run 은 기록 후 (None, res) [V2-25]"""
    cid = cfg_id(cfg)
    key = (wname, cid)
    if key in MODELS:
        return MODELS[key]
    rdir, cdir = os.path.join(OUT, 'runs', wname), os.path.join(OUT, 'ckpt', wname)
    os.makedirs(rdir, exist_ok=True); os.makedirs(cdir, exist_ok=True)
    rpath, cpath = os.path.join(rdir, f'{cid}.json'), os.path.join(cdir, f'{cid}.pt')
    model = build(wname, cfg)
    if os.path.exists(rpath) and os.path.exists(cpath) and not ARGS.fresh:
        model.load_state_dict(torch.load(cpath, map_location=DEV, weights_only=False)['state'])
        res = json.load(open(rpath, encoding='utf-8'))
        MODELS[key] = (model, res)
        return MODELS[key]
    tag = f'[{wname}] {cfg.get("name", "")}'
    t0 = time.time()
    if DEV.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    try:
        hist, info = (train_v3 if cfg['family'] == 'v3' else train_v2)(wname, cfg, model, tag)
    except (FloatingPointError, RuntimeError) as e:
        MANIFEST['failed'].append({'window': wname, 'cfg': cid, 'error': repr(e)[:500], 'trace': traceback.format_exc()[-2000:]})
        write_manifest()
        log(f'  {tag} 실패 : {e!r}')
        res = {'cfg_id': cid, 'failed': True, 'error': repr(e)[:500]}
        json.dump(res, open(rpath, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
        MODELS[key] = (None, res)
        return MODELS[key]
    sec = time.time() - t0
    kind = KIND(cfg)
    res = {'cfg_id': cid, 'cfg': strip(cfg), 'name': cfg.get('name'), 'window': wname, 'train_sec': sec, 'peak_gb': cs.peak_mem_gb(DEV),
           'params': cs.n_params(model) if not cfg.get('indep') else sum(cs.n_params(n_) for n_ in model.nets), 'info': info,
           'epochs': len(hist), 'es': es_eval_fn(wname, cfg)(model)[1], 'eval': eval_model(wname, model, kind), 'device': DEV.type}
    torch.save({'state': model.state_dict(), 'cfg': strip(cfg)}, cpath)
    res['ckpt_sha256'] = ckpt_hash(cpath)
    json.dump(res, open(rpath, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
    pd.DataFrame(hist).to_csv(os.path.join(rdir, f'{cid}_hist.csv'), index=False, encoding='utf-8-sig')
    MANIFEST['runs'][f'{wname}/{cid}'] = {k: res[k] for k in ('train_sec', 'peak_gb', 'params', 'epochs', 'ckpt_sha256', 'device')}
    write_manifest()
    ev = res['eval']
    log(f'  {tag} 완료 {sec:.0f}s · 파라미터 {res["params"]:,} · es ρ {res["es"].get("es_rho", np.nan):.4f}'
        + (f' · 평가 ρ {ev["rho"]:.4f} xw {ev["rho_xw"]:.4f} RMSE {ev["rmse"]:.5f}' if ev else ''))
    MODELS[key] = (model, res)
    return MODELS[key]


# ===========================================================================
# 3. 내부 (inner forward) : OOF 잔차 · LightGBM 교사 · 상호작용 증류 재료 · 규칙 · 순위 · 참조
# ===========================================================================
INNER_K = 5
RANK_OBJ, KD_OBJ, IKD_OBJ, TEACH, DISC = {}, {}, {}, {}, {}


def inner_name(wname, k):
    return f'{wname}_in{k}'


def oof_resid(wname, base_cfg):
    """forward OOF : 블록 k (≥1) 예측 = 블록 < k 로 학습한 base 구성 (내부 창의 전처리 · y3) [V3-08]. warm-up 블록 0 은 −1"""
    cid = cfg_id(base_cfg)
    path = os.path.join(OUT, 'inner', f'oof_{wname}_{cid}.npz')
    win = W(wname)
    if os.path.exists(path) and not ARGS.fresh:
        z = np.load(path)
        return z['resid'], z['blocks']
    oof = np.full(len(win.fit), np.nan)
    kind = KIND(base_cfg)
    for k in range(1, INNER_K):
        iw = W(inner_name(wname, k))
        m, res = run(iw.name, base_cfg)
        rows = win.inner == k
        assert iw.cutoff < win.fit['game_date'].to_numpy()[rows].min(), 'OOF 모델이 예측 블록 이후 자료로 학습됨 [V3-70]'
        X, M = iw.xm(win.fit[rows])
        oof[rows] = cs.predict(m, X, M, kind, iw.y_mean, iw.y_std)['mean']
    resid = win.fit['y'].to_numpy() - oof
    blocks = np.where(win.inner >= 1, win.inner, -1)
    np.savez(path, resid=np.nan_to_num(resid), blocks=blocks, oof=oof)
    return np.nan_to_num(resid), blocks


def teachers(wname):
    """forward LightGBM 교사 (MSE · two-part) [V3-32] : 블록 k 교사 = 내부 창 k (블록 < k, 내부 전처리 · y3) 로 학습"""
    if wname in TEACH:
        return TEACH[wname]
    win = W(wname)
    n = len(win.fit)
    qT, piT, muT, mask = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    tl, cut = {}, {}
    t0 = time.time()
    for k in range(1, INNER_K):
        iw = W(inner_name(wname, k))
        tr = pd.concat([iw.fit, iw.es])
        Xi = iw.np_nan(tr)
        yi = tr['y'].to_numpy()
        m1 = D.LGBMMSE(ARGS.threads).fit(Xi, yi)
        m2 = D.LGBMTwoPart(ARGS.threads).fit(Xi, yi)
        rows = win.inner == k
        assert iw.cutoff < win.fit['game_date'].to_numpy()[rows].min(), '교사 학습에 미래 블록 [V3-70]'
        Xr = iw.np_nan(win.fit[rows])
        qT[rows] = -m1.predict(Xr)
        piT[rows], muT[rows] = m2.parts(Xr)
        mask[rows] = 1.0
        tl[k] = (iw, m1, m2)
        cut[k] = {'teacher_train_to': str(iw.cutoff.date()), 'predict_from': str(pd.Timestamp(win.fit['game_date'].to_numpy()[rows].min()).date())}
    TEACH[wname] = {'qT': qT, 'piT': piT, 'muT': muT, 'mask': mask, 'models': tl, 'cutoff': cut}
    MANIFEST.setdefault('teachers', {})[wname] = {'cutoff': cut, 'sec': time.time() - t0, 'warmup_rows': int((mask == 0).sum())}
    write_manifest()
    log(f'  [{wname}] forward 교사 {INNER_K - 1}개 ({time.time() - t0:.0f}s), warm-up 제외 {int((mask == 0).sum()):,}행')
    return TEACH[wname]


def kd_obj(wname, target):
    key = (wname, target)
    if key not in KD_OBJ:
        t = teachers(wname)
        KD_OBJ[key] = cs.KD(t['qT'], t['piT'], t['muT'], t['mask'], target, ctx(wname).ys, DEV)
    return KD_OBJ[key]


def ikd_obj(wname, delta, n=None):
    """상호작용 증류 재료 [V3-34, I-07] : 비 warm-up 학습 행 × 무작위 쌍. ΔT = 그 행 블록 교사의 혼합 차분 (교사 좌표로 δ 환산),
    가중치 = 교사 4개 부호 합의율 × 네 꼭짓점 지원 영역 × 두 변수 관측"""
    key = (wname, delta)
    if key in IKD_OBJ:
        return IKD_OBJ[key]
    n = n or (5000 if SMOKE else 100_000)
    path = os.path.join(OUT, 'inner', f'ikd_{wname}_d{delta}.npz')
    win, wc = W(wname), ctx(wname)
    if os.path.exists(path) and not ARGS.fresh:
        z = np.load(path)
        rows, pj, pk, dT, w = z['rows'], z['pj'], z['pk'], z['dT'], z['w']
    else:
        t = teachers(wname)
        rng = np.random.default_rng(SEED)
        cand = np.where(t['mask'] > 0)[0]
        rows = rng.choice(cand, n, replace=True)
        pidx = rng.integers(0, len(PAIRS), n)
        pj, pk = np.array([PAIRS[i][0] for i in pidx]), np.array([PAIRS[i][1] for i in pidx])
        df = win.fit.iloc[rows]
        blk = win.inner[rows]
        Mn = wc.fit_cpu[1].numpy()[rows] > 0.5
        obs = ~Mn[np.arange(n), pj] & ~Mn[np.arange(n), pk]
        wsd = win.prep.std.reindex(D.NUM).to_numpy()
        deltas = {}
        for k, (iw, m1, _) in t['models'].items():
            Xt = iw.np_nan(df)
            isd = iw.prep.std.reindex(D.NUM).to_numpy()

            def sh(Z, jj):
                Z = Z.copy()
                ar = np.arange(len(Z))
                for j_ in np.unique(jj):
                    m_ = jj == j_
                    if j_ in CAT_IDX:
                        Z[ar[m_], j_] = 1 - Z[ar[m_], j_]
                    else:
                        Z[ar[m_], j_] += delta * wsd[j_] / isd[j_]
                return Z
            q = lambda Z: -m1.predict(Z)
            deltas[k] = q(sh(sh(Xt, pj), pk)) - q(sh(Xt, pj)) - q(sh(Xt, pk)) + q(Xt)
        dmat = np.stack([deltas[k] for k in sorted(deltas)], 1)
        dT = dmat[np.arange(n), blk - 1]
        agree = (np.sign(dmat) == np.sign(dT)[:, None]).mean(1)
        sup = cv.Support(wc.fit_cpu[0][:, NUM_IDX], DEV, q=0.99, n_ref=5000 if SMOKE else 20000, seed=SEED)
        X0 = wc.fit_cpu[0][rows].clone()
        ok = sup.inside(X0[:, NUM_IDX])
        for js in (pj, pk, None):
            Z = X0.clone()
            for jj in ([pj, pk] if js is None else [js]):
                num_m = ~np.isin(jj, list(CAT_IDX))
                Z[np.where(num_m)[0], jj[num_m]] += delta
            ok &= sup.inside(Z[:, NUM_IDX])
        w = agree * ok * obs
        np.savez(path, rows=rows, pj=pj, pk=pk, dT=dT, w=w)
        MANIFEST.setdefault('ikd', {})[f'{wname}/d{delta}'] = {'n': int(n), 'support_share': float(ok.mean()), 'mean_agree': float(agree.mean()),
                                                                 'weight_mean': float(w.mean())}
        write_manifest()
    IKD_OBJ[key] = cs.InteractionKD(wc.fit[0], wc.fit[1], rows, pj, pk, dT, w, delta, DEV, n=256 if SMOKE else 512, seed=SEED, cat_idx=CAT_IDX)
    return IKD_OBJ[key]


def rank_obj(wname, cfg):
    rl = cfg['rank_loss']
    key = (wname, KIND(cfg), rl['alpha'], rl['c'], cfg_id(rl['tref']))
    if key not in RANK_OBJ:
        wc, win = ctx(wname), W(wname)
        rg = D.rank_groups(win, 'fit', min_n=20 if SMOKE else 100, min_sw=5 if SMOKE else 20)
        obj = cs.GroupRankS(rg['X'], rg['M'], rg['rows_g'], rg['t_g'], rg['W'], rg['N'], DEV, KIND(cfg), wc.ym, wc.ys, alpha=rl['alpha'],
                            n_g=min(32, rg['n_groups']), T=1.0, seed=SEED, cap=128)
        tm, _ = run(wname, rl['tref'])
        sd = obj.score_sd(tm.to(DEV))
        obj.T = rl['c'] * max(sd, 1e-6)                             # T = c · sd(그룹 평균 원점수) [V3-27]
        obj.info = {'groups': rg['n_groups'], 'rows': rg['n_rows'], 'sd': sd, 'T': obj.T, 'eb': obj.eb}
        MANIFEST.setdefault('rank', {})[f'{wname}/{rl["alpha"]}/{rl["c"]}'] = obj.info
        write_manifest()
        RANK_OBJ[key] = obj
    return RANK_OBJ[key]


def discovery(wname, base_cfg, support):
    key = (wname, cfg_id(base_cfg), support)
    if key in DISC:
        return DISC[key]
    path = os.path.join(OUT, 'inner', f'rules_{wname}_{cfg_id(base_cfg)}_s{support}.json')
    win = W(wname)
    Xnp = win.np_nan(win.fit)
    if os.path.exists(path) and not ARGS.fresh:
        j = json.load(open(path, encoding='utf-8'))
        cand = [dict(c, rep=tuple(tuple(it) for it in c['rep'])) for c in j['cand']]
        grid = [np.array(g) for g in j['grid']]
        info = j['info']
    else:
        resid, blocks = oof_resid(wname, base_cfg)
        cand, grid, info = cs.discover_rules_fwd(Xnp, resid, blocks, CAT_IDX, min_support=support, min_rate=0.6, seed=SEED,
                                                 threads=ARGS.threads, n_trees=40 if SMOKE else 200, log=log)
        json.dump({'cand': [dict(c, rep=[list(it) for it in c['rep']], folds=sorted(c['folds'])) for c in cand],
                   'grid': [g.tolist() for g in grid], 'info': info, 'names': NAMES}, open(path, 'w', encoding='utf-8'), ensure_ascii=False, default=float)
    DISC[key] = (cand, grid, info, Xnp)
    return DISC[key]


def rule_keys(wname, rc):
    cand, grid, info, Xnp = discovery(wname, rc['base'], rc['support'])
    keys = cs.dedupe_keys([c['rep'] for c in cand], Xnp, grid, CAT_IDX)[:rc['M']]
    if rc.get('random'):
        keys = cs.random_keys_m(keys, Xnp, grid, CAT_IDX, min_support=rc['support'], seed=SEED)
    return keys, grid


def rules_for(wname, rc):
    keys, grid = rule_keys(wname, rc)
    if not keys:
        return None
    win, wc = W(wname), ctx(wname)
    rr = cs.keys_to_rules_m(keys, grid, CAT_IDX, D.CIRC_IDX, win.cms)
    return cs.Rules(rr, wc.fit_cpu[0], wc.fit_cpu[1], circ_ms=win.cms, tau=rc['tau'], mode=rc['mode']).to(DEV)


def reference_for(wname, cfg):
    wc = ctx(wname)
    g = np.random.default_rng(SEED)
    N0 = min(cfg['n_proto'], wc.n_fit)
    rows = np.sort(g.choice(wc.n_fit, N0, replace=False))
    Xc, Mc = wc.fit_cpu[0], wc.fit_cpu[1]
    pairs = torch.tensor(PAIRS, dtype=torch.long)
    ref = cs.Reference(Xc[rows], Mc[rows], rows, pairs, D.CIRC_IDX, W(wname).cms, K=cfg['K'], hard=cfg.get('ref_hard', False))
    Zs = ref._embed(Xc[:5000], Mc[:5000], D.CIRC_IDX, W(wname).cms)
    d1 = torch.cdist(Zs, ref.Z).min(1).values
    ref.support_thr = float(torch.quantile(d1, 0.95))                 # 먼 이웃 게이트 약화 기준
    return ref.to(DEV)


# ===========================================================================
# 4. 선택 (outer fold) · 판정 보조
# ===========================================================================
def select(stage, cfgs, windows=None, key='rho'):
    """outer 평가 블록 그룹 ρ 평균으로 선택 [I-03]. 표 저장 · REG 기록. 반환 (best cfg, 표)"""
    windows = windows or OUTER
    rows = []
    for c in cfgs:
        rs = [run(w, c)[1] for w in windows]
        ok = all(not r.get('failed') for r in rs)
        row = {'stage': stage, 'name': c.get('name'), 'desc': c.get('desc', ''), 'cfg_id': cfg_id(c), 'failed': not ok}
        for w, r in zip(windows, rs):
            for m_ in ('rho', 'rho_xw', 'rho_macro', 'rmse', 'zib_nll', 'ece'):
                row[f'{w} {m_}'] = r.get('eval', {}).get(m_, np.nan) if ok else np.nan
            row[f'{w} sec'] = r.get('train_sec', np.nan)
        for m_ in ('rho', 'rho_xw', 'rho_macro', 'rmse', 'zib_nll', 'ece'):
            row[f'mean {m_}'] = float(np.nanmean([row[f'{w} {m_}'] for w in windows])) if ok else np.nan
        row['score'] = row[f'mean {key}'] if ok else -np.inf
        rows.append(row)
    df = pd.DataFrame(rows)
    best = int(np.nanargmax(df['score'].to_numpy()))
    save_tab(df, f'selection_{stage}.csv', index=False)
    REG.setdefault('selected', {})[stage] = cfgs[best]
    REG.setdefault('cfgs', {})[stage] = cfgs
    REG.setdefault('tables', {})[stage] = df[['name', 'desc', 'cfg_id', 'mean rho', 'mean rho_xw', 'score']].to_dict('records')
    save_reg()
    log(f'[선택 {stage}] {cfgs[best].get("name")} {cfgs[best].get("desc", "")} — outer 평균 ρ {df["score"].iloc[best]:.4f}\n'
        + df[['name', 'desc', 'mean rho', 'mean rho_xw', 'mean rmse']].round(4).to_string(index=False))
    return cfgs[best], df


def outer_mean(cfg, m_='rho'):
    vals = [run(w, cfg)[1].get('eval', {}).get(m_, np.nan) for w in OUTER]
    return float(np.nanmean(vals))


def lgbm_outer(kind):
    """비교군 LightGBM (v4 하이퍼파라미터, 창 학습 구간 적합 + es 전체) 을 각 창 평가 구간에서 [V3-24 · V3-59]"""
    out = {}
    for w in OUTER + ['final']:
        out[w] = lgbm_eval(w, kind)
    return out


LGB = {}


def lgbm_model(wname, kind):
    key = (wname, kind)
    if key not in LGB:
        win = W(wname)
        tr = pd.concat([win.fit, win.es])
        t0 = time.time()
        m = (D.LGBMMSE if kind == 'mse' else D.LGBMTwoPart)(ARGS.threads).fit(win.np_nan(tr), tr['y'].to_numpy())
        LGB[key] = (m, time.time() - t0)
    return LGB[key]


def lgbm_eval(wname, kind):
    wc = ctx(wname)
    m, sec = lgbm_model(wname, kind)
    win = W(wname)
    Xa = win.np_nan(wc.ev_all)
    r = wc.ev_groups.metrics(-m.predict(Xa))
    Xs = win.np_nan(win.eval)
    y = win.eval['y'].to_numpy()
    if kind == 'mse':
        r.update(point_metrics(y, m.predict(Xs), 'mse'))
    else:
        pi, mu = m.parts(Xs)
        r.update(point_metrics(y, {'mean': (1 - pi) * mu, 'pi': pi}, 'lgbm2'))
    r['train_sec'] = sec
    return r


def guard_ok(cand, ref):
    """outer 판정 guardrail [V3-63, 승인 해석 ②] : xwOBAcon ρ 가 0.05 넘게 나빠지지 않음 (ρ 는 음수가 좋음), ECE +0.005 이내"""
    return (outer_mean(cand, 'rho_xw') - outer_mean(ref, 'rho_xw') <= 0.05) and (outer_mean(cand, 'ece') - outer_mean(ref, 'ece') <= 0.005)


# ===========================================================================
# 5. v3 단계
# ===========================================================================
def part_v3():
    sel = REG.setdefault('selected', {})
    lg = {k: lgbm_outer(k) for k in ('mse', 'twopart')}
    REG['lgbm_outer'] = {k: {w: {m_: v.get(m_) for m_ in ('rho', 'rho_xw', 'rmse', 'ece')} for w, v in d.items()} for k, d in lg.items()}
    REG['lgbm_outer_mean'] = {k: float(np.mean([d[w]['rho'] for w in OUTER])) for k, d in lg.items()}
    save_reg()
    log('LightGBM outer 평균 ρ', REG['lgbm_outer_mean'])
    # E10s : v3 학습 루프의 E02 (MSE) — 공통 격자 lr × λs × λsmooth 전체 곱 [V3-37 · V3-38 · V3-68, I-02]
    if not ONLY or 'E10s' in ONLY:
        cfgs = [V3(name='E10s', desc=f'lr={lr} λs={ls} λsm={lm}', lr=lr, lam_s=ls, lam_sm=lm)
                for lr, ls, lm in product(G([1e-3, 3e-4]), G([0.001, 0.01, 0.1, 1.0], [0.01]), G([0.0, 0.001, 0.01], [0.001]))]
        best, _ = select('E10s_grid', cfgs)
        best2 = dict(best, omega='exp', desc=best['desc'] + ' ω=3^(|T|-1)')
        best, _ = select('E10s', [best, best2])
    E02s = sel['E10s']
    # E11 : ZIB 두 헤드 (상수 κ), λs 재선택 · 입력 의존 κ 별도 검증 [V3-21 · V3-22]
    if not ONLY or 'E11' in ONLY:
        cfgs = [dict(E02s, name='E11', head='zib', lam_s=ls, omega=E02s['omega'], desc=f'ZIB κ 상수 λs={ls}') for ls in G([0.001, 0.01, 0.1, 1.0], [0.01])]
        select('E11', cfgs)
        e11 = sel['E11']
        select('E11in', [e11, dict(e11, name='E11in', head='zib_in', desc=e11['desc'] + ' · κ 입력 의존')])
    E11s = sel['E11']
    # E12 : 그룹 순위 (λr · 혼합 α at c=1 → T 배율 c) [V3-25~29, I-04]
    if not ONLY or 'E12' in ONLY:
        rk = lambda lam, a, c: dict(E11s, name='E12', rank_loss={'lam': lam, 'alpha': a, 'c': c, 'tref': E11s}, desc=f'λr={lam} α={a} c={c}')
        cfgs = [rk(l, a, 1.0) for l, a in product(G([0.01, 0.05, 0.1], [0.05]), G([1.0, 0.5], [1.0]))]
        b, _ = select('E12_grid', cfgs)
        r = b['rank_loss']
        cfgs2 = [b] + [rk(r['lam'], r['alpha'], c) for c in G([0.5, 2.0], [])]
        select('E12', cfgs2)
        REG['E12_vs_E11_outer'] = {'E12s': outer_mean(sel['E12']), 'E11s': outer_mean(E11s)}
        save_reg()
    E12s = sel['E12']
    # E14 : OOF LightGBM 교사 증류 (원점수 → whiff/contact) [V3-32 · V3-39]
    if not ONLY or 'E14' in ONLY:
        cfgs = [dict(E12s, name='E14', kd={'lam': l, 'target': t}, desc=f'KD λd={l} {t}')
                for t, l in product(G(['raw', 'parts']), G([0.01, 0.05, 0.1], [0.05]))]
        select('E14', cfgs)
    # E15 : rank {1,2,4,16} 균일 + adaptive (rank 16 학습 → 조합별 rank) [V3-07, I-05]
    if not ONLY or 'E15' in ONLY:
        cfgs = [dict(E12s, name='E15', rank=r_, desc=f'rank {r_} 균일') for r_ in G([1, 2, 4, 16], [4])]
        r16 = dict(E12s, name='E15', rank=16, desc='rank 16 균일')
        cfgs.append(dict(E12s, name='E15ad', rank=16, adaptive=True, init=r16, desc='adaptive rank (rank 16 → 조합별 {1,2,4,8,16})'))
        select('E15', cfgs)
    # E16 : 평활 국소 규칙 (E02s · E12s 각각) + 대조군 [V3-08~17 · V3-49 · V3-69]
    if not ONLY or 'E16' in ONLY:
        for tagb, base in (('E02', E02s), ('E12', E12s)):
            rc = lambda M_, s_, tau, **kw: {'base': base, 'M': M_, 'support': s_, 'tau': tau, 'mode': 'soft', 'purify': True, 'random': False, **kw}
            mk = lambda r_, d_: dict(base, name=f'E16_{tagb}', rules=r_, init=base, desc=d_)
            cfgs = [mk(rc(M_, s_, 0.2), f'M={M_} 지지={s_} τ=0.2') for M_, s_ in product(G([32, 64, 128, 256], [32]), G([0.01, 0.025, 0.05], [0.025]))]
            b, _ = select(f'E16_{tagb}_grid', cfgs)
            r = b['rules']
            cfgs2 = [b] + [mk(rc(r['M'], r['support'], t_), f'M={r["M"]} 지지={r["support"]} τ={t_}') for t_ in G([0.1, 0.4], [])]
            b, _ = select(f'E16_{tagb}', cfgs2)
            r = b['rules']
            ctrl = [b,
                    mk(dict(r, mode='hard'), 'hard 규칙'),
                    mk(dict(r, purify=False), '정제 전 (규칙 전체를 최고차 성분으로 수축)'),
                    mk(dict(r, mode='high'), '4차 전용 (|T|≤3 정제 성분 제거)'),
                    mk(dict(r, random=True), '무작위 규칙 (같은 차수 분포)')]
            for c_ in ctrl[1:]:
                c_['name'] = f'E16_{tagb}_ctrl'
            select(f'E16_{tagb}_controls', ctrl)
            REG.setdefault('E16t', {})[tagb] = {w: tree_diag(w, base) for w in OUTER + ['final']}
            save_reg()
    # E17 : 상호작용 증류 (λi → δ 민감도) [V3-34]
    if not ONLY or 'E17' in ONLY:
        cfgs = [dict(E12s, name='E17', ikd={'lam': l, 'delta': 0.5}, desc=f'IKD λi={l} δ=0.5') for l in G([0.01, 0.05])]
        b, _ = select('E17', cfgs)
        sens = [b] + [dict(b, ikd=dict(b['ikd'], delta=d_), desc=f'IKD λi={b["ikd"]["lam"]} δ={d_} (민감도)', name='E17_sens') for d_ in G([0.25, 1.0], [])]
        _, df = select('E17_delta', sens)
        REG['selected']['E17'] = b                                    # δ 는 민감도 보고만 (선택값 0.5 유지)
        save_reg()
    # E18 : TabM 식 공유 앙상블 [V3-50]
    if not ONLY or 'E18' in ONLY:
        select('E18', [dict(E12s, name='E18', members=m_, desc=f'공유 앙상블 {m_}') for m_ in G([4, 8, 16], [4])])
    final_refits_v3()


def tree_diag(wname, base):
    """E16t 진단 : base + forward OOF 잔차 LightGBM (es 잔차로 조기 종료) — 예측 상한 진단 [V3-15]"""
    import lightgbm as lgb
    win, wc = W(wname), ctx(wname)
    resid, blocks = oof_resid(wname, base)
    Xnp = win.np_nan(win.fit)
    ok = blocks >= 0
    bm, _ = run(wname, base)
    kind = KIND(base)
    es_base = cs.predict(bm, wc.es[0], wc.es[1], kind, wc.ym, wc.ys)['mean']
    t = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.02, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=SEED, n_jobs=ARGS.threads, verbose=-1)
    t.fit(Xnp[ok], resid[ok], eval_set=[(win.np_nan(win.es), win.es['y'].to_numpy() - es_base)], callbacks=[lgb.early_stopping(100, verbose=False)])
    TREES[(wname, cfg_id(base))] = t
    if not wc.has_eval:
        return {}
    qa = -(cs.predict(bm, *wc.ev_XM, kind, wc.ym, wc.ys)['mean'] + t.predict(win.np_nan(wc.ev_all)))
    r = wc.ev_groups.metrics(qa)
    y = win.eval['y'].to_numpy()
    r.update(point_metrics(y, cs.predict(bm, wc.ev[0], wc.ev[1], kind, wc.ym, wc.ys)['mean'] + t.predict(win.np_nan(win.eval)), 'mse'))
    r['trees'] = int(t.best_iteration_ or 0)
    return r


TREES = {}


def final_refits_v3():
    """선택 구성 + 대조군을 final 창 (tr 적합 · es 조기 종료) 에서 재학습 → va 1회 평가 [I-03]"""
    sel = REG['selected']
    fin = REG.setdefault('final_v3', {})
    for st in ['E10s', 'E11', 'E11in', 'E12', 'E14', 'E15', 'E16_E02', 'E16_E12', 'E17', 'E18']:
        if st in sel:
            run('final', sel[st])
            fin[st] = sel[st]
    for st in ('E16_E02_controls', 'E16_E12_controls'):
        for c in REG.get('cfgs', {}).get(st, [])[1:]:
            run('final', c)
            fin[f'{st}:{c["desc"]}'] = c
    save_reg()


# ===========================================================================
# 6. v2 단계 (final 창 holdout 선택, v2 사양 [V2-01 · V2-11 · V2-23])
# ===========================================================================
def select_holdout(stage, cfgs, wname='final'):
    rows = []
    for c in cfgs:
        m, r = run(wname, c)
        ok = not r.get('failed')
        rows.append({'stage': stage, 'name': c.get('name'), 'desc': c.get('desc', ''), 'cfg_id': cfg_id(c), 'failed': not ok,
                     'es_mse_std': r['es'].get('es_mse_std', np.nan) if ok else np.nan, 'es_rho': r['es'].get('es_rho', np.nan) if ok else np.nan,
                     'params': r.get('params'), 'train_sec': r.get('train_sec'),
                     **({f'va {k}': r['eval'].get(k) for k in ('rho', 'rho_xw', 'rmse')} if ok else {})})
    df = pd.DataFrame(rows)
    best = int(np.nanargmin(df['es_mse_std'].fillna(np.inf).to_numpy()))
    save_tab(df, f'v2_selection_{stage}.csv', index=False)
    REG.setdefault('selected_v2', {})[stage] = cfgs[best]
    REG.setdefault('cfgs_v2', {})[stage] = cfgs
    save_reg()
    log(f'[v2 선택 {stage}] {cfgs[best].get("desc")} — holdout MSE {df["es_mse_std"].iloc[best]:.5f}\n'
        + df[['name', 'desc', 'es_mse_std', 'es_rho']].round(5).to_string(index=False))
    return cfgs[best], df


def part_v2():
    s2 = REG.setdefault('selected_v2', {})
    if not ONLY or 'E02' in ONLY:
        # 기저 격자 (spline × Fourier) → rank → 배치 → lr → λ (단계별) [V2-01, I-12, 승인 해석 ③]
        cfgs = [V2(name='v2E02', n_spline=ns, fourier_k=k, desc=f'spline {ns} · Fourier {k}') for ns, k in product(G([6, 8, 10, 12], [8]), G([1, 2, 3], [2]))]
        b, _ = select_holdout('E02_basis', cfgs)
        b, _ = select_holdout('E02_rank', [b] + [dict(b, rank=r_, desc=b['desc'] + f' · rank {r_}') for r_ in G([4, 16], [])])
        b, _ = select_holdout('E02_batch', [b] + [dict(b, batch=bs, desc=b['desc'] + f' · 배치 {bs}') for bs in G([512, 2048], [])])
        b, _ = select_holdout('E02_lr', [b, dict(b, lr=3e-4, desc=b['desc'] + ' · lr 3e-4')] if not SMOKE else [b])
        b, _ = select_holdout('E02', [b] + [dict(b, l_int=l_, desc=b['desc'] + f' · λ2={l_}') for l_ in G([1e-3, 1e-1], [])])
        e01 = dict(b, name='v2E01', triple=False, desc='E01 (2차까지) · ' + b['desc'])
        select_holdout('E01', [e01])
        select_holdout('main', [dict(b, name='v2main', pair=False, triple=False, desc='주효과만')])
    E02v = s2['E02']
    if not ONLY or 'E03' in ONLY:
        # 공유 앙상블 (TabM 식) 멤버 {1, 4, 8, 16} vs 독립 앙상블 (같은 파라미터 · 같은 wall-clock) [V2-07 · V2-08]
        cfgs = [E02v] + [dict(E02v, name='v2E03', members=m_, desc=f'공유 앙상블 {m_}') for m_ in G([4, 8, 16], [4])]
        b_sel, df = select_holdout('E03', cfgs)
        # 독립 앙상블 비교의 기준 = 공유 앙상블 (멤버 ≥ 4) 중 holdout 최선. 선택이 단일 모델 (M=1) 이어도 비교가 성립하도록
        b = cfgs[1 + int(np.nanargmin(df['es_mse_std'].iloc[1:].fillna(np.inf).to_numpy()))]
        m1, r1 = run('final', E02v)
        mb, rb = run('final', b)
        n_par = max(1, int(round(rb['params'] / r1['params'])))
        n_time = max(1, int(round(rb['train_sec'] / max(r1['train_sec'], 1e-9))))
        ind = [dict(E02v, name='v2E03_indep', indep=n_par, desc=f'독립 앙상블 {n_par} (같은 파라미터)'),
               dict(E02v, name='v2E03_indep', indep=n_time, desc=f'독립 앙상블 {n_time} (같은 wall-clock)')]
        select_holdout('E03_indep', ind)
        REG['E03_shared_ref'] = b
        REG['E03_budget'] = {'shared_members': b['members'], 'shared_params': rb['params'], 'single_params': r1['params'], 'n_equal_params': n_par,
                             'shared_sec': rb['train_sec'], 'single_sec': r1['train_sec'], 'n_equal_time': n_time}
        save_reg()
    if not ONLY or 'E04' in ONLY:
        e01 = s2['E01']
        a = [dict(E02v, name='v2E04a', gate='item', resid_order=3, h=h_, l_gate=lg_, init=E02v, desc=f'E04a 게이트 h={h_} λc={lg_} (P≤3 잔차화)')
             for h_, lg_ in product(G([16, 32, 64], [16]), G([1e-3, 1e-2]))]
        select_holdout('E04a', a)
        b_ = [dict(e01, name='v2E04b', gate='item', resid_order=2, h=h_, l_gate=lg_, init=e01, desc=f'E04b 게이트 h={h_} λc={lg_} (3차 대체, P≤2)')
              for h_, lg_ in product(G([16, 32, 64], [16]), G([1e-3, 1e-2]))]
        select_holdout('E04b', b_)
    if not ONLY or 'E05' in ONLY:
        ea, eb = s2['E04a'], s2['E04b']
        ra, rb_ = run('final', ea)[1], run('final', eb)[1]
        e04 = ea if ra['es']['es_mse_std'] <= rb_['es']['es_mse_std'] else eb
        REG['E05_base'] = e04['name']
        mk = lambda **kw: dict(e04, name='v2E05', **kw)
        cfgs = [mk(gate='ref', n_proto=n0, K=k_, desc=f'item+ref N0={n0} K={k_}') for n0, k_ in product(G([128, 256, 512], [128]), G([32, 64, 128], [32]))
                if k_ <= n0]
        b, _ = select_holdout('E05', cfgs)
        ctrl = [b, dict(b, name='v2E05_ctrl', gate='ref_global', desc='대조 : 고정 전역 요약'),
                dict(b, name='v2E05_ctrl', gate='ref_random', desc='대조 : 무작위 이웃'),
                dict(b, name='v2E05_ctrl', gate='mlp', desc='대조 : 같은 차원 MLP 맥락'),
                dict(b, name='v2E05_ctrl', ref_hard=True, desc='민감도 : hard KNN')]
        select_holdout('E05_controls', ctrl)


# ===========================================================================
# 7. E19 · E13
# ===========================================================================
def part_e19():
    sel = REG['selected']
    E11s, E12s = sel['E11'], sel['E12']
    base = E12s if outer_mean(E12s) > outer_mean(E11s) and guard_ok(E12s, E11s) else E11s
    passed, rows = {}, []
    for st, field in (('E14', 'kd'), ('E15', 'rank'), ('E16_E12', 'rules'), ('E17', 'ikd'), ('E18', 'members')):
        if st not in sel:
            continue
        c = sel[st]
        d = outer_mean(c) - outer_mean(E12s)
        g = guard_ok(c, E12s)
        ok = d > 0 and g
        rows.append({'요소': st, 'outer ρ': outer_mean(c), 'E12s outer ρ': outer_mean(E12s), 'Δ': d, 'guardrail': g, '통과': ok})
        if ok:
            passed[st] = c
    if outer_mean(sel.get('E11in', E11s)) > outer_mean(E11s) and guard_ok(sel['E11in'], E11s):
        passed['E11in'] = sel['E11in']
    g = dict(base, name='E19g', desc='통합 전역 : ' + (', '.join(k for k in passed if k != 'E16_E12') or '추가 요소 없음'))
    if 'E11in' in passed:
        g['head'] = 'zib_in'
    if 'E14' in passed:
        g['kd'] = passed['E14']['kd']
    if 'E17' in passed:
        g['ikd'] = passed['E17']['ikd']
    if 'E18' in passed:
        g['members'] = passed['E18']['members']
    if 'E15' in passed:
        g['rank'], g['adaptive'] = passed['E15']['rank'], passed['E15']['adaptive']
        if g['adaptive']:
            g['init'] = dict(g, adaptive=False, init=None, rank=16, name='E19g_r16')
    if 'E16_E12' in passed:                                      # 규칙 = E16(E12) 선택 규칙 집합, Stage A = 통합 전역 모델
        e19 = dict(g, name='E19', rules=passed['E16_E12']['rules'], init=g, adaptive=False, desc='통합 : ' + ', '.join(passed))
    else:
        e19 = dict(g, name='E19', desc='통합 : ' + (', '.join(passed) or '통과 요소 없음'))
    tab = pd.DataFrame(rows)
    save_tab(tab, 'e19_elements.csv', index=False)
    log('E19 요소 판정 (outer)\n' + tab.round(4).to_string(index=False))
    select('E19', [e19])
    run('final', e19)
    REG['E19'] = {'cfg': e19, 'passed': list(passed), 'base': base.get('name')}
    save_reg()


def part_e13():
    e19 = REG['selected'].get('E19') or REG['E19']['cfg']
    m, r = run('e13', e19)
    lg = {k: lgbm_eval('e13', k) for k in ('mse', 'twopart')}
    lf = {k: lgbm_eval('final', k) for k in ('mse', 'twopart')}
    rf = run('final', e19)[1]
    tab = pd.DataFrame({'E19 (2025 tr)': rf['eval'], 'E19 (2024+2025 tr)': r['eval'], 'LGBM MSE (2025 tr+es)': lf['mse'],
                        'LGBM MSE (2024+2025)': lg['mse'], 'LGBM two-part (2025 tr+es)': lf['twopart'], 'LGBM two-part (2024+2025)': lg['twopart']}).T
    save_tab(tab, 'e13.csv')
    log('E13\n' + tab[['rho', 'rho_xw', 'rho_macro', 'rmse']].round(4).to_string())


# ===========================================================================
# 8. final 평가 (2025 va = 개발 검증 [V3-64]) · bootstrap · 판정 · 설명 분석
# ===========================================================================
class Cand:
    """평가 후보 : E[y] 예측 함수 (임의 프레임) + va 표본 분포 예측"""

    def __init__(self, label, kind, predict_df, dist_va=None, info=None, wname='final', family=''):
        self.label, self.kind, self.predict_df, self.dist_va, self.info, self.wname, self.family = label, kind, predict_df, dist_va, info or {}, wname, family


def chin_cand(label, wname, cfg, family):
    m, r = run(wname, cfg)
    if m is None:
        return None
    kind = KIND(cfg)
    win, wc = W(wname), ctx(wname)

    def pdf(df):
        X, M = win.xm(df)
        return cs.predict(m, X, M, kind, wc.ym, wc.ys)['mean']

    def dist():
        X, M = win.xm(W('final').eval) if wname != 'final' else (wc.ev[0], wc.ev[1])
        return cs.predict(m, X, M, kind, wc.ym, wc.ys)
    c = Cand(label, kind, pdf, dist, {'params': r['params'], 'train_sec': r['train_sec'], 'peak_gb': r['peak_gb'], 'cfg_id': r['cfg_id']}, wname, family)
    c.model, c.cfg = m, cfg
    return c


def lgbm_cand(label, wname, kind):
    m, sec = lgbm_model(wname, kind)
    win = W(wname)
    pdf = lambda df: m.predict(win.np_nan(df))

    def dist():
        Xs = win.np_nan(W('final').eval)
        if kind == 'mse':
            return m.predict(Xs)
        pi, mu = m.parts(Xs)
        return {'mean': (1 - pi) * mu, 'pi': pi}
    c = Cand(label, 'mse' if kind == 'mse' else 'lgbm2', pdf, dist, {'train_sec': sec, 'params': None}, wname, 'LightGBM')
    c.lgbm = m
    return c


def fixed_cand(label, prefix, family):
    """미리 계산한 예측 (repro_preds.npz : 기존 파이프라인 E10 · 운영 LGBM v4) — 참고 후보. key = 연도 × 10⁷ + 원본 index"""
    f = os.path.join(OUT, 'repro_preds.npz')
    if not os.path.exists(f):
        return None
    z = np.load(f)
    s = pd.concat([pd.Series(z[f'{prefix}_{y}'], index=y * 10_000_000 + z[f'index_{y}']) for y in (2024, 2025, 2026)])
    pdf = lambda df: s.reindex(df['key'].to_numpy()).to_numpy()
    c = Cand(label, 'mse', pdf, lambda: pdf(W('final').eval), {'params': None, 'train_sec': None}, 'final', family)
    c.fixed = True
    return c


def latency(c, n_rep=100):
    if getattr(c, 'fixed', False):
        return {}
    """추론 지연 p50 · p95 (ms) : 단건 · 1024 배치 [V2-20]"""
    df = W('final').eval.head(1024)
    out = {}
    for nm_, d in (('1행', df.head(1)), ('1024행', df)):
        if hasattr(c, 'model'):
            X, M = W(c.wname).xm(d)
            X, M = X.to(DEV), M.to(DEV)
            c.model.eval()
            f = lambda: (c.model(X, M), cv.sync(DEV))
        else:
            Xn = W(c.wname).np_nan(d)
            f = lambda: c.lgbm.predict(Xn)
        with torch.no_grad():
            for _ in range(5):
                f()
            ts = []
            for _ in range(n_rep):
                t0 = time.perf_counter(); f(); ts.append((time.perf_counter() - t0) * 1000)
        out[f'추론 {nm_} p50 ms'] = float(np.percentile(ts, 50)); out[f'추론 {nm_} p95 ms'] = float(np.percentile(ts, 95))
    return out


def pt_means(d, col, min_n=100):
    g = d.groupby(['pitcher', 'pt'])[col].agg(['mean', 'count'])
    return g[g['count'] >= min_n]['mean']


def pt_rate(d, min_n=100):
    g = d.groupby(['pitcher', 'pt']).agg(n=('swing', 'size'), sw=('swing', 'sum'), wh=('whiff', 'sum'))
    g = g[(g['n'] >= min_n) & (g['sw'] > 0)]
    return g['wh'] / g['sw']


def pt_xwoba(d, min_n=100):
    x = d.assign(xc=d['estimated_woba_using_speedangle'].where(d['type'] == 'X'))
    g = x.groupby(['pitcher', 'pt']).agg(n=('swing', 'size'), xc=('xc', 'mean'))
    return g[g['n'] >= min_n]['xc']


def within_corr(d, col, loc, min_n=100):
    x = pd.DataFrame({'g': d['pitcher'].astype(str) + '|' + d['pt'], 'a': d[col].to_numpy(float), 'b': d[loc].to_numpy('float64', na_value=np.nan)}).dropna()
    s = x.groupby('g').agg(n=('a', 'size'))
    r = x.groupby('g').apply(lambda t: t['a'].corr(t['b']) if len(t) >= min_n else np.nan)
    ok = r.notna() & np.isfinite(r)
    return float(np.average(r[ok], weights=s['n'][ok])) if ok.any() else np.nan


def part_final():
    data()
    fw = W('final')
    wc = ctx('final')
    cands = [lgbm_cand('LightGBM MSE', 'final', 'mse'), lgbm_cand('LightGBM two-part', 'final', 'twopart')]
    for st, cfg in REG.get('final_v3', {}).items():
        cands.append(chin_cand(f'v3 {st} · {cfg.get("desc", "")}', 'final', cfg, 'CHIN v3'))
    for st, cfg in REG.get('selected_v2', {}).items():
        if st in ('E02_basis', 'E02_rank', 'E02_batch', 'E02_lr'):
            continue
        cands.append(chin_cand(f'v2 {st} · {cfg.get("desc", "")}', 'final', cfg, 'CHIN v2'))
    if REG.get('E03_shared_ref'):                                      # 독립 앙상블 비교 기준 (공유 앙상블 M ≥ 4)
        cands.append(chin_cand(f'v2 E03_shared · {REG["E03_shared_ref"].get("desc", "")}', 'final', REG['E03_shared_ref'], 'CHIN v2'))
    for st in ('E03_indep', 'E05_controls'):
        for c in REG.get('cfgs_v2', {}).get(st, [])[(0 if st == 'E03_indep' else 1):]:
            cands.append(chin_cand(f'v2 {st} · {c.get("desc", "")}', 'final', c, 'CHIN v2'))
    if 'E19' in REG.get('selected', {}):
        cands.append(chin_cand('E19 통합', 'final', REG['selected']['E19'], 'CHIN v3'))
        if os.path.exists(os.path.join(OUT, 'runs', 'e13')):
            cands.append(chin_cand('E13 · E19 (2024+2025 tr)', 'e13', REG['selected']['E19'], 'CHIN v3'))
            cands.append(lgbm_cand('E13 · LightGBM MSE (2024+2025)', 'e13', 'mse'))
            cands.append(lgbm_cand('E13 · LightGBM two-part (2024+2025)', 'e13', 'twopart'))
    cands.append(fixed_cand('참고 · E10 (기존 파이프라인 재현)', 'e10', '참고'))
    cands.append(fixed_cand('참고 · LGBM v4 (운영)', 'lgbm_v4', '참고'))
    cands = [c for c in cands if c is not None]
    seen_ = set()
    cands = [c for c in cands if not (c.label in seen_ or seen_.add(c.label))]      # 같은 구성이 두 경로로 들어온 경우 하나만
    LG1 = 'LightGBM MSE'
    log(f'final 후보 {len(cands)}개')
    # 프레임 : 2025 전체 (학습 기간 기준 CDF · va 그룹), 2024 · 2026 (안정성 · 다음 시즌)
    fr = {y: FR[y] for y in FR}                                      # 기존 평가 정의 : waste 포함 프레임, 점수만 waste 에서 NaN
    nwm = {y: ~fr[y]['waste'].fillna(False).to_numpy().astype(bool) for y in fr}
    tr_mask = fr[2025]['split'].isin(['tr', 'es']).to_numpy() & nwm[2025]
    assert np.array_equal(fr[2025].loc[fr[2025]['split'] == 'va', 'key'].to_numpy(), wc.ev_all['key'].to_numpy()), 'va 행 순서 불일치'
    va25 = fr[2025][fr[2025]['split'] == 'va']
    dev_pitchers = set(pd.concat([fw.all_fit, fw.all_es])['pitcher'].tolist())
    rows, gm = [], {}
    yva = fw.eval['y'].to_numpy()
    for c in cands:
        t0 = time.time()
        pred = {y: c.predict_df(fr[y]) for y in fr}
        q25 = -pred[2025]
        sc = __import__('stuff_pipeline').StuffScaler().fit(pred[2025][tr_mask])          # 기준 CDF = 학습 기간 [V3-61]
        s2080 = {y: np.where(nwm[y], sc.transform(pred[y]), np.nan) for y in fr}
        r = {'후보': c.label, '계열': c.family, '창': c.wname}
        va_idx = (fr[2025]['split'] == 'va').to_numpy()
        g = wc.ev_groups
        mt = g.metrics(q25[va_idx])
        r.update({f'va {k}': v for k, v in mt.items()})
        r['va ρ (20–80 그룹 평균)'] = g.metrics(s2080[2025][va_idx], light=True)['rho']
        gm[c.label] = g.means(q25[va_idx])
        # 미관측 투수 [I-11]
        unseen = ~np.isin(g.pitcher, list(dev_pitchers))
        S = gm[c.label]
        r['va 미관측 투수 그룹 수'] = int(unseen.sum())
        r['va 미관측 투수 ρ'] = float(stats.spearmanr(S[unseen], g.wr[unseen]).statistic) if unseen.sum() > 5 else np.nan
        # 점 · 분포 [V3-46 · V3-60]
        dist = c.dist_va()
        r.update({f'va {k}': v for k, v in point_metrics(yva, dist, c.kind).items()})
        # 시즌 : 안정성 · 다음 시즌 whiff · contact [V3-31 · V3-60]
        for y in fr:
            fr[y]['_s'] = s2080[y]
        for a, b in ((2024, 2025), (2025, 2026)):
            mm = pd.concat([pt_means(fr[a], '_s'), pt_means(fr[b], '_s')], axis=1, join='inner')
            r[f'안정성 r({a},{b})'] = float(mm.corr().iloc[0, 1])
        ww = pd.concat([pt_means(fr[2025], '_s'), pt_rate(fr[2026])], axis=1, join='inner')
        r['다음 시즌 ρ(2025 점수, 2026 whiff%)'] = float(stats.spearmanr(ww.iloc[:, 0], ww.iloc[:, 1]).statistic)
        xx = pd.concat([pt_means(fr[2025], '_s'), pt_xwoba(fr[2026])], axis=1, join='inner').dropna()
        r['다음 시즌 ρ(2025 점수, 2026 xwOBAcon)'] = float(stats.spearmanr(xx.iloc[:, 0], xx.iloc[:, 1]).statistic)
        # 위치 누설 [V3-02, I-11]
        va25 = va25.assign(_s=s2080[2025][va_idx])
        r['위치 누설 corr(점수, 높이) va'] = within_corr(va25, '_s', 'plate_z_norm')
        r['위치 누설 corr(점수, 높이) 2026'] = within_corr(fr[2026], '_s', 'plate_z_norm')
        pz = va25['plate_z'].to_numpy('float64', na_value=np.nan)
        okz = np.isfinite(pz) & np.isfinite(va25['_s'].to_numpy(float))
        coef = np.polyfit(va25['_s'].to_numpy()[okz], pz[okz], 3)
        r['위치 누설 R²(점수 → plate_z) va'] = float(1 - np.var(pz[okz] - np.polyval(coef, va25['_s'].to_numpy()[okz])) / np.var(pz[okz]))
        r.update(c.info)
        r.update(latency(c, 20 if SMOKE else 100))
        rows.append(r)
        log(f'  final {c.label} ρ {r["va rho"]:.4f} xw {r["va rho_xw"]:.4f} RMSE {r["va rmse"]:.5f} ({time.time() - t0:.0f}s)')
    tab = pd.DataFrame(rows).set_index('후보')
    save_tab(tab, 'final_metrics.csv')
    # 투수 군집 paired bootstrap [V3-62]
    g = wc.ev_groups
    pits = np.unique(g.pitcher)
    gidx = {p_: np.where(g.pitcher == p_)[0] for p_ in pits}
    rng = np.random.default_rng(SEED)
    labels = [c.label for c in cands]
    lab = {c.label: c for c in cands}
    pairs = [(a, LG1) for a in labels if a != LG1] + [(a, 'LightGBM two-part') for a in labels if lab[a].family.startswith('CHIN')]
    find = lambda pre: next((l_ for l_ in labels if l_.startswith(pre)), None)
    internal = [('v3 E12', 'v3 E11 '), ('v3 E16_E02 ', 'v3 E16_E02_controls:무작위'), ('v3 E16_E12 ', 'v3 E16_E12_controls:무작위'),
                ('v2 E04a', 'v2 E02 '), ('v2 E04b', 'v2 E01 '), ('v2 E05 ', 'v2 E04a'), ('v2 E05 ', 'v2 E05_controls · 대조 : 고정'),
                ('v2 E05 ', 'v2 E05_controls · 대조 : 무작위'), ('v2 E05 ', 'v2 E05_controls · 대조 : 같은'), ('v3 E10s', 'v2 E02 '),
                ('E19', 'v3 E12'), ('E13 · E19', 'E19'), ('v3 E11in', 'v3 E11 '), ('v2 E03 ', 'v2 E02 ')]
    for a, b in internal:
        la, lb = find(a), find(b)
        if la and lb and la != lb:
            pairs.append((la, lb))
    sh = find('v2 E03_shared')
    for l_ in labels:                                                   # 공유 vs 독립 앙상블 (같은 파라미터 · 같은 wall-clock) [V2-07 · V2-08]
        if sh and l_.startswith('v2 E03_indep'):
            pairs.append((sh, l_))
    v4 = find('참고 · LGBM v4')                                         # 참고 : 운영 LGBM v4 대비 (같은 그룹, 기존 파이프라인 예측)
    if v4:
        pairs += [(a, v4) for a in labels if lab[a].family.startswith('CHIN')]
    sr = lambda S, wr: stats.spearmanr(S, wr).statistic
    base = {k: sr(v, g.wr) for k, v in gm.items()}
    boot = {pc: [] for pc in pairs}
    for _ in range(B_BOOT):
        ix = np.concatenate([gidx[p_] for p_ in rng.choice(pits, len(pits))])
        rr = {k: sr(v[ix], g.wr[ix]) for k, v in gm.items()}
        for a, b in pairs:
            boot[(a, b)].append(rr[a] - rr[b])
    bt = pd.DataFrame([{'A': a, 'B': b, 'Δρ (A−B)': base[a] - base[b], 'CI 하한': float(np.quantile(v, 0.025)), 'CI 상한': float(np.quantile(v, 0.975))}
                       for (a, b), v in boot.items()])
    save_tab(bt, 'final_bootstrap_rho.csv', index=False)
    # RMSE bootstrap vs LightGBM MSE
    pit = fw.eval['pitcher'].to_numpy()
    up, inv = np.unique(pit, return_inverse=True)
    cnt = np.stack([np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)) for _ in range(B_BOOT)])
    wgt = cnt[:, inv]
    dva = {c.label: (c.dist_va()['mean'] if isinstance(c.dist_va(), dict) else c.dist_va()) for c in cands}
    ref = (yva - dva[LG1]) ** 2
    rb = []
    for k, v in dva.items():
        if k == LG1:
            continue
        s_ = (yva - v) ** 2
        d_ = np.sqrt((wgt * s_).sum(1) / wgt.sum(1)) - np.sqrt((wgt * ref).sum(1) / wgt.sum(1))
        rb.append({'후보': k, 'ΔRMSE (후보 − LGBM MSE)': float(np.sqrt(s_.mean()) - np.sqrt(ref.mean())),
                   'CI 하한': float(np.quantile(d_, 0.025)), 'CI 상한': float(np.quantile(d_, 0.975))})
    rb = pd.DataFrame(rb)
    save_tab(rb, 'final_bootstrap_rmse.csv', index=False)
    # 사전 등록 판정 [V3-62 · V3-63 · V2-22]
    ver = []
    for c in cands:
        if not c.family.startswith('CHIN'):
            continue
        rr_ = bt[(bt['A'] == c.label) & (bt['B'] == LG1)].iloc[0]
        r2_ = bt[(bt['A'] == c.label) & (bt['B'] == 'LightGBM two-part')]
        rm = rb[rb['후보'] == c.label].iloc[0]
        row = tab.loc[c.label]
        lgr = tab.loc[LG1]
        v = {'후보': c.label, '창': c.wname, 'Δρ vs LGBM MSE': rr_['Δρ (A−B)'], 'CI': f'[{rr_["CI 하한"]:+.4f}, {rr_["CI 상한"]:+.4f}]',
             '비열등 −0.02': bool(rr_['CI 하한'] > -0.02), '비열등 −0.01 (v2 기준)': bool(rr_['CI 하한'] > -0.01), '우월': bool(rr_['CI 하한'] > 0),
             'Δρ vs LGBM two-part': float(r2_['Δρ (A−B)'].iloc[0]) if len(r2_) else np.nan,
             'two-part CI': f'[{r2_["CI 하한"].iloc[0]:+.4f}, {r2_["CI 상한"].iloc[0]:+.4f}]' if len(r2_) else '',
             'xwOBAcon guardrail (열화 ≤ 0.05)': bool(row['va rho_xw'] - lgr['va rho_xw'] <= 0.05),
             'ECE guardrail (+0.005 이내)': bool(row['va ece'] - lgr['va ece'] <= 0.005),
             'RMSE 비열등 (CI 상한 < +0.0002)': bool(rm['CI 상한'] < 0.0002)}
        ver.append(v)
    ver = pd.DataFrame(ver)
    save_tab(ver, 'final_verdict.csv', index=False)
    internal_v = bt[~bt['B'].isin([LG1, 'LightGBM two-part'])].assign(**{'CI 하한 > 0': lambda d: d['CI 하한'] > 0})
    save_tab(internal_v, 'final_internal_tests.csv', index=False)
    log('final 판정\n' + ver.to_string(index=False))
    log('내부 비교\n' + internal_v.round(4).to_string(index=False))
    effects_final(cands)
    summ = {'n_candidates': len(cands), 'device': DEV_INFO, 'smoke': SMOKE, 'groups_va': int(g.G), 'pitchers_va': int(len(pits)),
            'verdict': ver.to_dict('records'), 'internal': internal_v.to_dict('records'), 'registry_selected': {k: v.get('desc') for k, v in REG.get('selected', {}).items()}}
    json.dump(summ, open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


def effects_final(cands):
    """설명 분석 (주요 후보) [V3-19 · V3-20 · V3-41 · V3-43 · V3-44 · V2-13 · V3-71]"""
    fw, wc = W('final'), ctx('final')
    va = nonwaste(fw.all_eval)
    n_rows = 600 if SMOKE else 4000
    smp = va.sample(min(n_rows, len(va)), random_state=SEED)
    X, M = fw.xm(smp)
    sup = cv.Support(wc.fit_cpu[0][:, NUM_IDX], DEV, q=0.99, n_ref=5000 if SMOKE else 20000, seed=SEED)
    keys = ('v3 E10s', 'v3 E12 ', 'v3 E16_E02 ', 'v3 E16_E12 ', 'E19', 'v2 E02 ', 'v2 E04a', 'v2 E04b', 'v2 E05 ')
    out_pairs, out_paths, out_order, out_grad, out_tri, out_rules = [], [], [], [], [], []
    for c in cands:
        if not hasattr(c, 'model') or not any(c.label.startswith(k) for k in keys) or c.wname != 'final':
            continue
        kind = c.kind
        t0 = time.time()
        gr = fx.gradients(c.model, X, M, kind, wc.ym, wc.ys)
        for j, nm_ in enumerate(NAMES):
            rec = {'후보': c.label, '변수': nm_, 'mean |∂q/∂x|': float(np.abs(gr['q'][:, j]).mean()), 'mean ∂q/∂x': float(gr['q'][:, j].mean())}
            if 'whiff_path' in gr:
                a, b = np.abs(gr['whiff_path'][:, j]).mean(), np.abs(gr['contact_path'][:, j]).mean()
                rec.update({'whiff 경로 mean|·|': float(a), 'contact 경로 mean|·|': float(b), 'whiff 경로 비중': float(a / max(a + b, 1e-12))})
            out_grad.append(rec)
        I, OK = fx.mixed_differences(c.model, X, M, kind, wc.ym, wc.ys, PAIRS, CAT_IDX, support=sup, num_idx=NUM_IDX)
        mt = fx.max_t(I, OK, smp['pitcher'].to_numpy(), B=B_BOOT, seed=SEED)
        fl = fx.warn_flags(mt)
        for i_, (j, k) in enumerate(PAIRS):
            out_pairs.append({'후보': c.label, '쌍': f'{NAMES[j]} × {NAMES[k]}', '평균 I': mt['est'][i_], 'se': mt['se'][i_],
                              'max-T 동시 구간': f'[{mt["lo"][i_]:+.5f}, {mt["hi"][i_]:+.5f}]', '동시 유의': bool(mt['lo'][i_] > 0 or mt['hi'][i_] < 0),
                              '단일 구간': f'[{mt["lo1"][i_]:+.5f}, {mt["hi1"][i_]:+.5f}]', '부호 일치율': mt['sign_agree'][i_],
                              '지원 영역 비율': mt['coverage'][i_], '경고': fl[i_], 'max-T 임계값': mt['crit']})
        if kind == 'zib':
            top = np.argsort(-np.nan_to_num(np.abs(mt['est'])))[:10]
            hp = fx.hessian_paths(c.model, X, M, kind, [PAIRS[i_] for i_ in top], n=128 if SMOKE else 512)
            for h_ in hp or []:
                out_paths.append({'후보': c.label, '쌍': f'{NAMES[h_["pair"][0]]} × {NAMES[h_["pair"][1]]}', **{k: v for k, v in h_.items() if k != 'pair'}})
        tri = fx.third_differences(c.model, X[:1000], M[:1000], kind, wc.ym, wc.ys, TRIPLES if not SMOKE else TRIPLES[:20], CAT_IDX)
        tri = sorted(tri, key=lambda t: -t['mean|Δ3|'])[:30]
        out_tri += [{'후보': c.label, '세 변수': ' × '.join(NAMES[i_] for i_ in t['triple']), 'mean|Δ3|': t['mean|Δ3|'], 'mean Δ3': t['mean Δ3']} for t in tri]
        for h in range(c.model.heads):
            if h == 2:
                continue
            comp = fx.components(c.model, X, M, head=h)
            rec = {'후보': c.label, '헤드': ['whiff logit', 'contact logit'][h] if kind == 'zib' else 'y (표준화)', **fx.order_shares(comp)}
            ok_rows = sup.inside(X[:, NUM_IDX])
            try:
                rec.update(fx.hier_orth_shares(c.model, X[:2000], M[:2000], ok=ok_rows[:2000], head=h))
            except RuntimeError as e:
                rec['계층적 직교화'] = f'실패 {e!r}'[:200]
            mv = fx.member_variability(c.model, X, M, kind, wc.ym, wc.ys)
            if mv is not None:
                rec['멤버 간 예측 sd'] = mv
            out_order.append(rec)
        if getattr(c.model, 'rules', None) is not None and c.cfg.get('rules'):
            rc = c.cfg['rules']
            keys_f, grid_f = rule_keys('final', rc)
            outer_lists = [rule_keys(w, rc)[0] for w in OUTER if os.path.exists(os.path.join(OUT, 'runs', w))]
            gam = c.model.gamma.detach().cpu().numpy()
            for i_, k_ in enumerate(keys_f):
                out_rules.append({'후보': c.label, '규칙': json.dumps(cs.key_json(k_, NAMES), ensure_ascii=False), '차수': len(k_),
                                  'outer 선택 빈도': cs.match_rate(k_, outer_lists) if outer_lists else np.nan,
                                  'γ (헤드별)': json.dumps(np.round(gam[:, :, i_].mean(0), 5).tolist())})
        log(f'  설명 분석 {c.label} ({time.time() - t0:.0f}s)')
    for nm_, rows_ in (('effects_gradients', out_grad), ('effects_pairs_maxT', out_pairs), ('effects_hessian_paths', out_paths),
                       ('effects_order_shares', out_order), ('effects_third', out_tri), ('effects_rules', out_rules)):
        if rows_:
            save_tab(pd.DataFrame(rows_), f'{nm_}.csv', index=False)


# ===========================================================================
# 9. 합성 SCM (생성 seed 42 하나 [V3-52 사용자 결정]) — v3 [V3-53~56] · v2 [V2-18 · V2-19]
# ===========================================================================
SYN_KINDS = [cv.SPLINE, cv.SPLINE, cv.CIRC, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.SPLINE, cv.CAT]
SYN_NAMES = ['U', 'S', 'A', 'V', 'H', 'E1', 'E2', 'E3', 'hand']
iU, iS, iA, iV, iH = 0, 1, 2, 3, 4
sg = lambda z: 1 / (1 + np.exp(-z)) if isinstance(z, np.ndarray) else torch.sigmoid(z)


def syn_make(n, rng, dep=True, corr=1.0, shift=0.0):
    U, S, E2, E3 = (rng.standard_normal(n) for _ in range(4))
    A = rng.uniform(0, 360, n)
    a = A * np.pi / 180
    if dep:
        V = corr * (0.8 * S * np.cos(a) + 0.3 * U) + 0.5 * rng.standard_normal(n)
        H = corr * (0.8 * S * np.sin(a) + 0.2 * U) + 0.5 * rng.standard_normal(n)
        E1 = corr * 0.5 * U + np.sqrt(max(1 - 0.25 * corr ** 2, 0.05)) * rng.standard_normal(n)
    else:                                                            # 독립 입력 (주변 분산은 종속 경우와 비슷하게)
        V, H, E1 = 0.75 * rng.standard_normal(n), 0.72 * rng.standard_normal(n), rng.standard_normal(n)
    if shift:
        S = S + shift * 1.0
        V = V + shift * np.std(V)
    hand = (rng.uniform(size=n) < 0.7).astype(float)
    return np.column_stack([U, S, A, V, H, E1, E2, E3, hand])


def syn_q(R, kind, loc=(0.8, 0.5, 0.0), lib=np):
    """참 원점수 q* (클수록 좋은 구위). kind : signal (상호작용 · 부호 역전 · 4차 맥락 · 국소 3차) · null (가산만)"""
    U, S, A, V, H, E1, hand = (R[:, i] for i in (0, 1, 2, 3, 4, 5, 8))
    a = A * (math.pi / 180)
    tanh, sin, cos = (np.tanh, np.sin, np.cos) if lib is np else (torch.tanh, torch.sin, torch.cos)
    base = 0.5 * U + 0.3 * V + 0.2 * H + 0.1 * hand + 0.2 * tanh(E1)
    if kind == 'null':
        return base + 0.3 * S + 0.2 * sin(a)
    local = sg((S - loc[0]) / 0.15) * sg((V - loc[1]) / 0.15) * sg((loc[2] - H) / 0.15)
    return base + S * (0.6 * cos(a) + 0.4 * V * sin(a) - 0.3 * H * cos(a)) + 0.4 * S * V * sin(a) * tanh(U) + 0.8 * local


def narrow_loc(R, target=0.02):
    """매우 좁은 국소 [I-10] : 국소 영역 (hard) 지지가 target 이 되도록 경계를 같이 민다"""
    lo, hi = 0.0, 3.0
    for _ in range(40):
        c = (lo + hi) / 2
        sup = ((R[:, iS] > 0.8 + c) & (R[:, iV] > 0.5 + c) & (R[:, iH] < -c)).mean()
        lo, hi = (c, hi) if sup > target else (lo, c)
    return (0.8 + c, 0.5 + c, -c)


class SynData:
    def __init__(self, cond, rng, n=(100_000, 10_000, 20_000)):
        self.cond = cond
        dep = cond.get('dep', True)
        corr = cond.get('corr', 1.0)
        self.raw = {k: syn_make(nn_, rng, dep, corr, cond.get('shift', 0.0) if k == 'te' else 0.0) for k, nn_ in zip(('tr', 'es', 'te'), n)}
        self.loc = narrow_loc(self.raw['tr']) if cond.get('narrow') else (0.8, 0.5, 0.0)
        qk = 'null' if cond.get('null') else 'signal'
        self.qk = qk
        self.q = {k: syn_q(R, qk, self.loc) for k, R in self.raw.items()}
        if cond.get('twopart'):                                     # 두 부분 생성 [V3-53]
            s_ = cond.get('scale', 1.0)
            qs = (self.q['tr'].mean(), self.q['tr'].std())
            self.pi = {k: sg(-1.0 + s_ * 1.2 * (q - qs[0]) / qs[1]) for k, q in self.q.items()}
            zc = {k: (0.5 * R[:, iU] + 0.3 * R[:, iV] - 0.3 * R[:, iH] * np.cos(R[:, iA] * np.pi / 180)) for k, R in self.raw.items()}
            self.mu = {k: sg(-1.2 - s_ * 0.8 * v) for k, v in zc.items()}
            kap = 8.0
            self.y = {}
            for k in self.raw:
                z0 = rng.uniform(size=len(self.pi[k])) < self.pi[k]
                b = rng.beta(self.mu[k] * kap, (1 - self.mu[k]) * kap)
                self.y[k] = np.where(z0, 0.0, np.clip(b, 1e-4, 1 - 1e-4))
            self.ey = {k: (1 - self.pi[k]) * self.mu[k] for k in self.raw}
            self.q = {k: -v for k, v in self.ey.items()}               # 원점수 = −E[y]
            self.realized_r2 = float(np.var(self.ey['te']) / np.var(self.y['te']))
        else:
            r2 = cond['r2']
            noise = np.sqrt(self.q['tr'].var() * (1 - r2) / r2)
            self.y = {k: -self.q[k] + noise * rng.standard_normal(len(self.q[k])) for k in self.q}
            self.realized_r2 = float(np.var(self.q['te']) / np.var(self.y['te']))
        self.mu_, self.sd_ = self.raw['tr'][:, :8].mean(0), self.raw['tr'][:, :8].std(0)
        self.cms = {iA: (float(self.mu_[iA]), float(self.sd_[iA]))}
        self.T = {k: self.z(R) for k, R in self.raw.items()}
        self.yt = {k: torch.tensor(self.y[k], dtype=torch.float32) for k in self.y}
        self.ym, self.ys = float(self.y['tr'].mean()), float(self.y['tr'].std())
        self.loc_te = (self.raw['te'][:, iS] > self.loc[0]) & (self.raw['te'][:, iV] > self.loc[1]) & (self.raw['te'][:, iH] < self.loc[2])

    def z(self, R):
        Z = R.copy(); Z[:, :8] = (R[:, :8] - self.mu_) / self.sd_
        return torch.tensor(Z, dtype=torch.float32), torch.zeros(len(R), R.shape[1])

    def qz(self, Zt):
        """z 좌표 텐서 → q* (자동 미분용)"""
        x = Zt[:, :8] * torch.tensor(self.sd_, dtype=Zt.dtype) + torch.tensor(self.mu_, dtype=Zt.dtype)
        R = torch.cat([x, Zt[:, 8:9]], 1)
        if self.cond.get('twopart'):
            raise NotImplementedError
        return syn_q(R, self.qk, self.loc, lib=torch)

    def np_nan(self, k):
        return self.T[k][0].numpy().astype('float64')


def syn_train(sd, model, kind, fam, lam, tag, init=None, gate=False, Qproj=None, purify=True):
    """합성용 학습 : v3 = A → B → C (holdout 손실 조기 종료), v2 = 단일 학습 또는 게이트 단계 학습"""
    tr = tuple(t.to(DEV) for t in (sd.T['tr'][0], sd.T['tr'][1], sd.yt['tr']))
    es = tuple(t.to(DEV) for t in (sd.T['es'][0], sd.T['es'][1], sd.yt['es']))

    def es_eval(m):
        with torch.no_grad():
            m.eval()
            f = torch.cat([m(es[0][i:i + 8192], es[1][i:i + 8192]) for i in range(0, len(es[0]), 8192)])
            loss = float(((f[..., 0].mean(1) - (es[2] - sd.ym) / sd.ys) ** 2).mean()) if kind == 'mse' else float(cs.member_loss(m, f, es[2], kind, sd.ym, sd.ys))
        return -loss, {'holdout': loss}
    Q = tuple(t.to(DEV) for t in cs.q_sample(sd.T['tr'][0], sd.T['tr'][1], 16384, seed=SEED))
    c = dict(lr=1e-3, wd=1e-4, epochs=EPOCHS, patience=PATIENCE, batch=1024, seed=SEED, clip=5.0, Qpool=Q, head_scale=torch.ones(model.heads, device=DEV),
             q_batch=1024, fn_every=4, lam=lam, purify=purify)
    if Qproj is not None:
        c.update(XQ_proj=Qproj[0], MQ_proj=Qproj[1], proj_every_steps=25)
    model.to(DEV)
    if init is not None:
        load_compatible(model, init)
    if fam == 'v2':
        if gate:
            cs.fit(model, tr, kind, DEV, sd.ym, sd.ys, es_eval, dict(c, lr=1e-3), log=log, tag=f'{tag} gate', params=gate_params(model))
            s, _ = cs.fit(model, tr, kind, DEV, sd.ym, sd.ys, es_eval, dict(c, lr=3e-4), log=log, tag=f'{tag} joint')
        else:
            s, _ = cs.fit(model, tr, kind, DEV, sd.ym, sd.ys, es_eval, c, log=log, tag=tag)
        return s
    if init is None:
        cs.fit(model, tr, kind, DEV, sd.ym, sd.ys, es_eval, c, log=log, tag=f'{tag} A')
    if kind == 'mse' and model.M == 1:
        cs.stage_b_sgr(model, tr[0], tr[1], (tr[2] - sd.ym) / sd.ys, lam1=lam['fs'], lam2=1e-4, iters=200 if SMOKE else 20000, log=log)
    else:
        cs.fit(model, tr, kind, DEV, sd.ym, sd.ys, es_eval, dict(c, lam={'fs': lam['fs'], 'omega': lam.get('omega', 'linear')}), log=log, tag=f'{tag} B',
               params=model.coef_params())
    s, _ = cs.fit(model, tr, kind, DEV, sd.ym, sd.ys, es_eval, c, log=log, tag=f'{tag} C')
    return s


def syn_eval(sd, name, pred_fn, grad_fn=None, model=None, kind='mse', pairs5=None):
    """함수 오차 · 국소 영역 오차 · 기울기 · 혼합 차분 · null 오검출 · CI 포함률 · 맥락별 순위 보존 [V3-55 · V2-19]"""
    Xte, Mte = sd.T['te']
    qte = sd.q['te']
    qh = pred_fn(Xte)
    sdq = qte.std()
    r = {'model': name, '함수 RMSE / sd(q*)': float(np.sqrt(np.mean((qh - qte) ** 2)) / sdq),
         '예측 R² (관측 y)': float(1 - np.mean((-qh - sd.y['te']) ** 2) / np.var(sd.y['te'])) if not sd.cond.get('twopart') else
         float(1 - np.mean((-qh - sd.y['te']) ** 2) / np.var(sd.y['te']))}
    if sd.loc_te.sum() > 20:
        r['국소 영역 함수 RMSE / sd(q*)'] = float(np.sqrt(np.mean((qh[sd.loc_te] - qte[sd.loc_te]) ** 2)) / sdq)
    # 맥락별 순위 보존 : A 사분면 × 투구손 8 맥락의 Spearman 평균 [V2-19]
    ctxs = (np.floor(sd.raw['te'][:, iA] / 90).astype(int) * 2 + sd.raw['te'][:, 8].astype(int))
    r['맥락별 순위 보존 ρ'] = float(np.mean([stats.spearmanr(qh[ctxs == c_], qte[ctxs == c_]).statistic for c_ in np.unique(ctxs)]))
    if not sd.cond.get('twopart'):
        n_g = 4000 if not SMOKE else 800
        zt = Xte[:n_g].double().clone().requires_grad_(True)
        wt = torch.autograd.grad(sd.qz(zt).sum(), zt)[0].numpy()
        if grad_fn is not None:
            wh = grad_fn(Xte[:n_g])
            r['표준화 기울기 RMSE'] = float(np.sqrt(np.mean((wh[:, :8] - wt[:, :8]) ** 2)) / sdq)
            big = np.abs(wt[:, iS]) > 0.25 * np.abs(wt[:, iS]).std()
            r['S 기울기 부호 정확도'] = float((np.sign(wh[big, iS]) == np.sign(wt[big, iS])).mean())
            r['S 기울기 상관'] = float(np.corrcoef(wh[:, iS], wt[:, iS])[0, 1])
        # 혼합 차분 (z δ=0.5) : 앞 5 변수 10 쌍
        d = 0.5
        X0 = Xte[:n_g].double()
        qd = lambda Z: sd.qz(Z).detach().numpy()

        def sh(Z, js):
            Z = Z.clone()
            for j in js:
                Z[:, j] += d
            return Z
        It, Ih = [], []
        for j, k in pairs5:
            It.append(qd(sh(X0, [j, k])) - qd(sh(X0, [j])) - qd(sh(X0, [k])) + qd(X0))
            Ih.append(pred_fn(sh(X0, [j, k]).float()) - pred_fn(sh(X0, [j]).float()) - pred_fn(sh(X0, [k]).float()) + pred_fn(X0.float()))
        It, Ih = np.stack(It, 1), np.stack(Ih, 1)
        r['혼합 차분 RMSE / sd(q*)'] = float(np.sqrt(np.mean((Ih - It) ** 2)) / sdq)
        for c_, (j, k) in enumerate(pairs5):
            if (j, k) in ((iS, iV), (iV, iH)):
                r[f'I({SYN_NAMES[j]},{SYN_NAMES[k]}) 상관'] = float(np.corrcoef(Ih[:, c_], It[:, c_])[0, 1]) if It[:, c_].std() > 1e-9 else np.nan
        # max-T (행 50개 군집 고정 예측 bootstrap) : null 오검출 · 참값 포함률 [V3-55 한계 명시]
        grp = np.arange(n_g) // 50
        mt = fx.max_t(Ih, np.ones_like(Ih, bool), grp, B=B_BOOT, seed=SEED)
        truth = It.mean(0)
        flagged = (mt['lo'] > 0) | (mt['hi'] < 0)
        r['max-T 유의 쌍 비율'] = float(flagged.mean())
        r['max-T 참값 포함률 (고정 예측 CI)'] = float(((mt['lo'] <= truth) & (truth <= mt['hi'])).mean())
        if sd.qk == 'null':
            r['null 오검출 (유의 쌍 비율)'] = float(flagged.mean())
            r['null 평균 |I| / sd(q*)'] = float(np.abs(Ih).mean() / sdq)
    if model is not None and hasattr(model, 'main'):
        comp = fx.components(model, Xte[:5000], Mte[:5000], head=0)
        r.update(fx.order_shares(comp))
        r['params'] = cs.n_params(model)
    return r


def chin_fns(m, kind, sd):
    pred = lambda X: -cs.predict(m, X, torch.zeros_like(X), kind, sd.ym, sd.ys)['mean']

    def grad(X):
        g = fx.gradients(m, X, torch.zeros_like(X), kind, sd.ym, sd.ys)
        return g['q']
    return pred, grad


def lgbm_fns(m):
    pred = lambda X: -m.predict(X.double().numpy())

    def grad(X, h=1e-3):
        Xn = X.double().numpy()
        out = np.zeros((len(Xn), Xn.shape[1]))
        for j in range(8):
            a, b = Xn.copy(), Xn.copy()
            a[:, j] += h; b[:, j] -= h
            out[:, j] = (-m.predict(a) + m.predict(b)) / (2 * h)
        return out
    return pred, grad


def syn_conditions(kind):
    if kind == 'v3':
        cs_ = [('강 신호 R²0.5', dict(r2=0.5)), ('약 신호 R²0.03', dict(r2=0.03)), ('null R²0.5', dict(r2=0.5, null=True)),
               ('null R²0.03', dict(r2=0.03, null=True)), ('매우 좁은 국소 (지지 2%) R²0.5', dict(r2=0.5, narrow=True)),
               ('상관 ×0.5 R²0.5', dict(r2=0.5, corr=0.5)), ('상관 ×1.5 R²0.5', dict(r2=0.5, corr=1.5)), ('시즌 shift (+0.3 sd) R²0.5', dict(r2=0.5, shift=0.3)),
               ('두 부분 생성 (강)', dict(twopart=True, scale=1.0)), ('두 부분 생성 (약)', dict(twopart=True, scale=0.2))]
    else:
        cs_ = []
        for dep in (False, True):
            for null in (False, True):
                for r2 in (0.5, 0.03):
                    cs_.append((f'{"종속" if dep else "독립"} 입력 · {"null" if null else "신호"} R²{r2}', dict(dep=dep, null=null, r2=r2)))
        cs_ += [('종속 · 분포 이동 (+0.3 sd) R²0.5', dict(dep=True, r2=0.5, shift=0.3)), ('종속 · 두 부분 생성', dict(dep=True, twopart=True, scale=1.0))]
    return cs_[:2] if SMOKE else cs_


def part_synth(kind):
    rng = np.random.default_rng(SEED)
    pairs5 = list(combinations(range(5), 2))
    rows, rule_rows = [], []
    n = (8000, 1500, 3000) if SMOKE else (100_000, 10_000, 20_000)
    for cname, cond in syn_conditions(kind):
        t0 = time.time()
        sd = SynData(cond, rng, n)
        two = cond.get('twopart', False)
        log(f'[합성 {kind}] {cname} 실현 R² {sd.realized_r2:.3f}')
        Xtr_np, ytr = sd.np_nan('tr'), sd.y['tr']
        import lightgbm as lgb
        m1 = lgb.LGBMRegressor(**D.lgbm_params(ARGS.threads)).fit(Xtr_np, ytr)
        rows.append(dict(syn_eval(sd, 'LightGBM MSE', *lgbm_fns(m1), pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2))
        if two:
            m2 = D.LGBMTwoPart(ARGS.threads)
            m2.clf = lgb.LGBMClassifier(**m2.p).fit(Xtr_np, (ytr == 0).astype(int))
            m2.reg = lgb.LGBMRegressor(**m2.p).fit(Xtr_np[ytr > 0], ytr[ytr > 0])
            rows.append(dict(syn_eval(sd, 'LightGBM two-part', *lgbm_fns(m2), pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2))
        Xtr, Mtr = sd.T['tr']
        basis = cs.make_basis(Xtr, Mtr, SYN_KINDS, sd.cms, seed=SEED).to(DEV)
        mk = lambda heads=1, **kw: cs.CHINS(basis, heads=heads, seed=SEED, **kw)
        if kind == 'v3':
            kinds = [('mse', 1)] + ([('zib', 2)] if two else [])
            for kd_, hd in kinds:
                best = None
                for ls in G([0.001, 0.01, 0.1, 1.0], [0.01]):          # λs : holdout 선택
                    m = mk(hd)
                    if hd == 2:
                        cs.init_zib_bias(m, sd.yt['tr'])
                    s = syn_train(sd, m, kd_, 'v3', {'s': 0.001, 'fs': ls, 'omega': 'linear'}, f'[{cname}] E{"02" if hd == 1 else "11"} λs={ls}')
                    if best is None or s > best[0]:
                        best = (s, m, ls)
                _, m, ls = best
                nm = 'CHIN E02 (v3 학습)' if hd == 1 else 'CHIN E11 (ZIB)'
                rows.append(dict(syn_eval(sd, nm, *chin_fns(m, kd_, sd), model=m, kind=kd_, pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2, λs=ls))
                if hd != 1:
                    continue
                # 규칙 : 행 순서 = 시간, 5 forward 블록 OOF 잔차 → 규칙 탐색 [V3-08~17]
                blk = np.minimum(np.arange(len(Xtr)) * 5 // len(Xtr), 4)
                oof = np.full(len(Xtr), np.nan)
                for k in range(1, 5):
                    trm = blk < k
                    sub = copy.copy(sd)
                    cut = int(trm.sum() * 0.9)
                    idx_tr, idx_es = np.where(trm)[0][:cut], np.where(trm)[0][cut:]
                    sub.T = dict(sd.T, tr=(Xtr[idx_tr], Mtr[idx_tr]), es=(Xtr[idx_es], Mtr[idx_es]))
                    sub.yt = dict(sd.yt, tr=sd.yt['tr'][idx_tr], es=sd.yt['tr'][idx_es])
                    mi = mk(1)
                    syn_train(sub, mi, 'mse', 'v3', {'s': 0.001, 'fs': ls, 'omega': 'linear'}, f'[{cname}] OOF{k}')
                    ev = np.where(blk == k)[0]
                    oof[ev] = cs.predict(mi, Xtr[ev], Mtr[ev], 'mse', sd.ym, sd.ys)['mean']
                blocks = np.where(blk >= 1, blk, -1)
                resid = np.nan_to_num(ytr - oof)
                cand, grid, info = cs.discover_rules_fwd(Xtr_np, resid, blocks, {8}, min_support=0.025, seed=SEED, threads=ARGS.threads,
                                                         n_trees=40 if SMOKE else 200, log=log)
                keys_all = cs.dedupe_keys([c_['rep'] for c_ in cand], Xtr_np, grid, {8})
                rule_rows.append({'조건': cname, **info, '후보': len(keys_all), '차수 분포': json.dumps(pd.Series([len(k_) for k_ in keys_all], dtype=int).value_counts().sort_index().to_dict())})
                if not keys_all:
                    log(f'[{cname}] 규칙 후보 없음 → E16 은 E02 와 같음 (기록)')
                    continue
                bestM = None
                for M_ in G([32, 64, 128, 256], [32]):
                    kk = keys_all[:M_]
                    rs = cs.Rules(cs.keys_to_rules_m(kk, grid, {8}, iA, sd.cms), Xtr, Mtr, circ_ms=sd.cms, tau=0.2, mode='soft')
                    mr = mk(1, rules=rs)
                    s = syn_train(sd, mr, 'mse', 'v3', {'s': 0.001, 'fs': ls, 'omega': 'linear'}, f'[{cname}] E16 M={M_}', init=m)
                    if bestM is None or s > bestM[0]:
                        bestM = (s, mr, kk)
                _, mr, kk = bestM
                rows.append(dict(syn_eval(sd, 'CHIN E16 (E02+규칙)', *chin_fns(mr, 'mse', sd), model=mr, pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2, 규칙수=len(kk)))
                for lab_, kk2, mode, pur in (('E16 무작위 규칙', cs.random_keys_m(kk, Xtr_np, grid, {8}, seed=SEED), 'soft', True), ('E16 hard', kk, 'hard', True),
                                             ('E16 4차 전용', kk, 'high', True), ('E16 정제 전', kk, 'soft', False)):
                    if not kk2:
                        continue
                    rs = cs.Rules(cs.keys_to_rules_m(kk2, grid, {8}, iA, sd.cms), Xtr, Mtr, circ_ms=sd.cms, tau=0.2, mode=mode)
                    mc = mk(1, rules=rs)
                    syn_train(sd, mc, 'mse', 'v3', {'s': 0.001, 'fs': ls, 'omega': 'linear'}, f'[{cname}] {lab_}', init=m, purify=pur)
                    rows.append(dict(syn_eval(sd, f'CHIN {lab_}', *chin_fns(mc, 'mse', sd), model=mc, pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2))
                # 잔차 트리 진단
                t = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.02, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
                                      colsample_bytree=0.8, random_state=SEED, n_jobs=ARGS.threads, verbose=-1)
                es_b = cs.predict(m, *sd.T['es'], 'mse', sd.ym, sd.ys)['mean']
                ok = blocks >= 0
                t.fit(Xtr_np[ok], resid[ok], eval_set=[(sd.np_nan('es'), sd.y['es'] - es_b)], callbacks=[lgb.early_stopping(100, verbose=False)])
                pr_t = lambda X: -(cs.predict(m, X, torch.zeros_like(X), 'mse', sd.ym, sd.ys)['mean'] + t.predict(X.double().numpy()))
                rows.append(dict(syn_eval(sd, 'E16t 진단 (E02+잔차 트리)', pr_t, None, pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2))
        else:
            # v2 : E01 · E02 (λ holdout) → E04a · E04b (게이트 λc holdout) → E05 (item+ref) [V2-18]
            Qproj = tuple(t_.to(DEV) for t_ in cs.q_sample(Xtr, Mtr, 4096 if SMOKE else 16384, seed=SEED + 1))
            fitted = {}
            for nm, kw in (('E01', dict(use_triple=False)), ('E02', dict())):
                best = None
                for l_ in G([1e-3, 1e-2, 1e-1], [1e-2]):
                    m = mk(1, **kw)
                    s = syn_train(sd, m, 'mse', 'v2', {'s': 1e-3, 'o2': l_, 'o3': 3 * l_ if nm == 'E02' else 0}, f'[{cname}] {nm} λ={l_}')
                    if best is None or s > best[0]:
                        best = (s, m, l_)
                fitted[nm] = best
                rows.append(dict(syn_eval(sd, f'CHIN {nm}', *chin_fns(best[1], 'mse', sd), model=best[1], pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2))
            for nm, basek, kw, order in (('E04a', 'E02', dict(), 3), ('E04b', 'E01', dict(use_triple=False), 2)):
                best = None
                _, b_m, l_ = fitted[basek]
                for lg_ in G([1e-3, 1e-2], [1e-3]):
                    m = mk(1, gate='item', h=32, **kw)
                    m.proj_res = cs.make_projection(basis.p, basis.d, order, (1, 1), basis.used, len(Qproj[0]))
                    s = syn_train(sd, m, 'mse', 'v2', {'s': 1e-3, 'o2': l_, 'o3': 3 * l_ if order == 3 else 0, 'c': lg_}, f'[{cname}] {nm} λc={lg_}',
                                  init=b_m, gate=True, Qproj=Qproj)
                    if best is None or s > best[0]:
                        best = (s, m, lg_)
                fitted[nm] = best
                rows.append(dict(syn_eval(sd, f'CHIN {nm}', *chin_fns(best[1], 'mse', sd), model=best[1], pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2,
                                 **dict(zip(('독립 표본 하위 차수 잔존', '투영 불안정도'), cs.lower_order_residual(best[1], *tuple(t_.to(DEV) for t_ in cs.q_sample(Xtr, Mtr, 4096, seed=SEED + 2)), stability=True)))))
            e04 = max(('E04a', 'E04b'), key=lambda k: fitted[k][0])
            _, b_m, lg_ = fitted[e04]
            g_ = np.random.default_rng(SEED)
            pr_ = np.sort(g_.choice(len(Xtr), 256, replace=False))
            ref = cs.Reference(Xtr[pr_], Mtr[pr_], pr_, torch.tensor(list(combinations(range(9), 2))), iA, sd.cms, K=64).to(DEV)
            kw = dict(use_triple=False) if e04 == 'E04b' else {}
            m = mk(1, gate='ref', h=32, ref=ref, **kw)
            m.proj_res = cs.make_projection(basis.p, basis.d, 3 if e04 == 'E04a' else 2, (1, 1), basis.used, len(Qproj[0]))
            l_ = fitted['E02' if e04 == 'E04a' else 'E01'][2]
            syn_train(sd, m, 'mse', 'v2', {'s': 1e-3, 'o2': l_, 'o3': 3 * l_ if e04 == 'E04a' else 0, 'c': lg_}, f'[{cname}] E05', init=b_m, gate=True, Qproj=Qproj)
            rows.append(dict(syn_eval(sd, f'CHIN E05 ({e04}+ref)', *chin_fns(m, 'mse', sd), model=m, pairs5=pairs5), 조건=cname, 실현R2=sd.realized_r2))
        log(f'[합성 {kind}] {cname} 끝 ({time.time() - t0:.0f}s)')
        save_tab(pd.DataFrame(rows), f'synth_{kind}.csv', index=False)
        if rule_rows:
            save_tab(pd.DataFrame(rule_rows), f'synth_{kind}_rules.csv', index=False)
    df = pd.DataFrame(rows)
    log(f'합성 {kind}\n' + df.round(4).to_string())


# ===========================================================================
# 10. 단위 점검 [V2-24 · V3-16 · V3-66 · V3-70]
# ===========================================================================
def part_unit():
    import chin_v3 as c3
    import lightgbm as lgb
    U = {}
    rng = np.random.default_rng(SEED)
    sd = SynData(dict(r2=0.5), rng, (4000, 1000, 1000))
    X, M = sd.T['tr']
    M = M.clone(); M[:80, 3] = 1; M[80:120, 8] = 1
    # 1. 기저 : n_spline 7 · K 2 = chin_v2.BasisBank
    b1, b2 = cv.BasisBank(X, M, SYN_KINDS, circ_ms=sd.cms), cs.Basis(X, M, SYN_KINDS, circ_ms=sd.cms)
    U['기저 = BasisBank max|차이|'] = float((b1(X, M) - b2(X, M)).abs().max())
    assert U['기저 = BasisBank max|차이|'] < 1e-5
    for ns, K in ((6, 1), (12, 3)):
        assert torch.isfinite(cs.Basis(X, M, SYN_KINDS, circ_ms=sd.cms, n_spline=ns, fourier_k=K)(X, M)).all()
    # 2. 정확 정제 (fp64) : Σ_T 성분 + Π μ = 규칙 곱, 차수별 합 = 곱, 4차 전용 = |T|≥4 성분 합 [V3-16 · V3-17]
    Xnp = X.numpy().astype('float64'); Xnp[M.numpy() > 0.5] = np.nan
    grid = c3.quantile_grid(Xnp)
    base_keys = [((0, 3, None, 0), (1, None, 12, 0), (2, 4, 15, 0), (3, 5, None, 1), (4, None, 10, 0)), ((1, 6, None, 0), (3, None, 9, 1)),
                 ((0, 2, 14, 0), (2, None, 8, 0), (8, 'cat', 1, 1)), ((1, 5, None, 0), (3, 4, None, 0), (4, None, 12, 0), (5, 3, 16, 0))]
    errs = {}
    for mode in ('soft', 'hard', 'high'):
        rs = cs.Rules(cs.keys_to_rules_m(base_keys, grid, {8}, iA, sd.cms), X.double(), M.double(), circ_ms=sd.cms, tau=0.2, mode=mode).double()
        a = rs.factors(X.double(), M.double())
        comp, rr, subs = cs.rule_components(rs, a)
        mu = torch.where(rs.valid > 0, rs.fac_mean, torch.ones_like(rs.fac_mean)).prod(-1)
        recon = torch.zeros(len(X), rs.R, dtype=torch.float64).index_add_(1, rr, comp)
        if mode == 'high':
            target = rs(X.double(), M.double()) + rs.psi_mean
            errs[mode] = float((recon - target).abs().max())
        else:
            errs[mode] = float((recon + mu - a.prod(-1)).abs().max())
            errs[mode + ' 차수합'] = float((rs.order_terms(a).sum(-1) - a.prod(-1)).abs().max())
        if hasattr(rs, '_comp_idx'):
            del rs._comp_idx
    U['정제 합 오차 (fp64)'] = errs
    assert max(errs.values()) < 1e-10, errs
    # 3. 결측 분기 · 트리 경로 : 잎 영역 key 의 hard 지시 = LightGBM 잎 배정 (결측 방향 포함) [V3-11]
    Xm = Xnp.copy(); Xm[rng.uniform(size=len(Xm)) < 0.15, 1] = np.nan
    yb = np.nan_to_num(Xm[:, 1], nan=2.0) * (Xm[:, 3] > 0) + rng.standard_normal(len(Xm)) * 0.1
    bst = lgb.LGBMRegressor(n_estimators=3, num_leaves=8, min_child_samples=20, verbose=-1, random_state=SEED).fit(Xm, yb).booster_
    thr_grid = [np.unique(np.concatenate([grid[j], [float(nd['threshold']) for t in bst.dump_model()['tree_info'] for nd in _nodes(t['tree_structure'])
                                                     if nd.get('split_feature') == j]])) for j in range(Xm.shape[1])]
    leaf_pred = bst.predict(Xm, pred_leaf=True)
    mism = 0
    for ti, li, key in cs.tree_regions_m(bst, thr_grid, {8}, leaves=True):
        mism += int((cs.key_mask_m(key, Xm, thr_grid, {8}) != (leaf_pred[:, ti] == li)).sum())
    U['잎 영역 지시 불일치 행 (결측 포함)'] = mism
    assert mism == 0
    # 4. 회전축 연속 (359.99° ↔ 0.01°) : 기저 · 평활 규칙
    za = lambda deg: (deg - sd.cms[iA][0]) / sd.cms[iA][1]
    Xa, Xb = X[:5].clone(), X[:5].clone()
    Xa[:, iA], Xb[:, iA] = za(359.99), za(0.01)
    U['회전축 기저 연속 max|차이|'] = float((b2(Xa, M[:5]) - b2(Xb, M[:5])).abs().max())
    rc = cs.Rules([[(iA, cs.CIRK, 300.0, 30.0 + 360.0, 0)], [(iA, cs.CIRK, 0.0, 40.0, 0)]], X, M, circ_ms=sd.cms, tau=0.2)
    U['회전축 규칙 연속 max|차이|'] = float((rc.factors(Xa, M[:5]) - rc.factors(Xb, M[:5])).abs().max())
    assert U['회전축 기저 연속 max|차이|'] < 1e-2 and U['회전축 규칙 연속 max|차이|'] < 1e-2
    # 5. ZIB 극단 배치 (모두 0 / 모두 양수) 유한
    mz = cs.init_zib_bias(cs.CHINS(b2, heads=2, seed=SEED), torch.tensor(np.r_[np.zeros(50), rng.uniform(0.01, 0.9, 50)]))
    for nm_, yy in (('모두 0', torch.zeros(64)), ('모두 양수', torch.full((64,), 0.3))):
        l_ = cs.member_loss(mz, mz(X[:64], M[:64]), yy, 'zib', 0.1, 0.2)
        l_.backward()
        U[f'ZIB {nm_} 손실'] = float(l_)
        assert torch.isfinite(l_) and all(torch.isfinite(q.grad).all() for q in mz.parameters() if q.grad is not None)
        mz.zero_grad()
    # 6. 투영 기계 점검 : 표본 수 ≫ 차원인 작은 문제 (변수 4개, ≤3차 2,465 열 · Q 16,384) [V2-09]
    #    (실데이터 14 변수의 ≤3차 텐서 공간은 186,000 열 이상이라 Q 16,384 에서 정확 투영이 식별되지 않는다 — 보고서 참조)
    X4, M4 = X[:, [0, 1, 3, 4]], M[:, [0, 1, 3, 4]]
    b4 = cs.Basis(X4, M4, [cv.SPLINE] * 4)
    XQ, MQ = cs.q_sample(X4, M4, 16384, seed=SEED + 1)
    XQ2, MQ2 = cs.q_sample(X4, M4, 16384, seed=SEED + 2)
    bq, bq2 = b4(XQ, MQ), b4(XQ2, MQ2)
    fp = cs.FixedProjection(4, b4.d, 2, (1, 1), b4.used)
    h_low = (bq[:, 0, 1] * bq[:, 2, 2] + 0.5 * bq[:, 1, 0])[:, None]
    U['투영 (≤2차 함수) 비율'] = fp.fit(bq, h_low)['proj_share']
    f4 = lambda bb: (bb[:, 0, 1] * bb[:, 1, 1] * bb[:, 2, 1] * bb[:, 3, 1])[:, None]
    fp3 = cs.FixedProjection(4, b4.d, 3, (1, 1), b4.used)
    U['투영 수렴 (4차 곱)'] = fp3.fit(bq, f4(bq))
    r_ = f4(bq) - fp3(bq).view(-1, 1)
    U['잔차화 후 같은 표본 하위 차수 비율'] = cs.FixedProjection(4, b4.d, 3, (1, 1), b4.used).fit(bq, r_)['proj_share']
    U['잔차화 후 독립 표본 하위 차수 비율'] = cs.FixedProjection(4, b4.d, 3, (1, 1), b4.used).fit(bq2, f4(bq2) - fp3(bq2).view(-1, 1))['proj_share']
    # 백피팅 경로(대차원용)도 같은 문제에서 직접해와 비교
    fpb = cs.FixedProjection(4, b4.d, 2, (1, 1), b4.used)
    U['backfit 경로 (≤2차 함수)'] = fpb.fit(bq, h_low, direct_max=0, max_sweeps=200)
    # 6b. 커널 ridge 투영 (E04a, 사용자 결정 12/12) : 커널 = 명시 특성 내적, λ→0 이면 정확 투영과 같음, GCV λ 로 독립 표본 일반화
    kp = cs.KernelRidgeProjection(4, b4.d, 3, (1, 1), b4.used, 300)
    b_a, b_b = bq[:300].double(), bq[300:600].double()
    feat = lambda bb: torch.cat([torch.ones(len(bb), 1, dtype=bb.dtype)] + [fp3._phi(bb, k_, i_) for k_, i_ in fp3._blocks()], 1)
    U['커널 = 명시 특성 내적 max 상대 차이'] = float(((kp.kernel(b_a, b_b) - feat(b_a) @ feat(b_b).T).abs().max() / (feat(b_a) @ feat(b_b).T).abs().max()))
    bs4 = bq[:4096]
    g2 = lambda bb: (bb[:, 0, 1] * bb[:, 1, 2] + bb[:, 2, 3] * bb[:, 3, 1] + bb[:, 0, 1] * bb[:, 1, 1] * bb[:, 2, 1])[:, None]   # 2차 + 3차 성분
    fps = cs.FixedProjection(4, b4.d, 2, (1, 1), b4.used); fps.fit(bs4, g2(bs4))
    kp0 = cs.KernelRidgeProjection(4, b4.d, 2, (1, 1), b4.used, len(bs4), lams=[1e-9])
    kp0.fit(bs4, g2(bs4))
    U['커널 ridge (≤2차, λ→0) vs 정확 투영 RMS 차이 / sd (독립 표본)'] = float((kp0(bq2) - fps(bq2)).pow(2).mean().sqrt() / g2(bq2).std())
    kpg = cs.KernelRidgeProjection(4, b4.d, 3, (1, 1), b4.used, len(bs4))
    U['커널 ridge (GCV) 정보'] = kpg.fit(bs4, f4(bs4))
    U['커널 ridge (GCV) 잔차화 후 독립 표본 하위 차수 비율'] = cs.FixedProjection(4, b4.d, 3, (1, 1), b4.used).fit(bq2, f4(bq2) - kpg(bq2).view(-1, 1))['proj_share']
    assert U['커널 = 명시 특성 내적 max 상대 차이'] < 1e-10 and U['커널 ridge (≤2차, λ→0) vs 정확 투영 RMS 차이 / sd (독립 표본)'] < 1e-2, U
    U['실데이터 ≤3차 텐서 차원 (참고)'] = 1 + 14 * 8 + 91 * 64 + 364 * 512
    U['실데이터 ≤2차 텐서 차원 (참고)'] = 1 + 14 * 8 + 91 * 64
    assert U['투영 (≤2차 함수) 비율'] > 0.999 and U['잔차화 후 같은 표본 하위 차수 비율'] < 1e-3, U
    mm = cs.CHINS(b2, heads=1, gate='item', h=16, seed=SEED)
    # 7. 쌍 게이트 불변 : 쌍 (j,k) 의 게이트는 x_j · x_k 를 바꿔도 같다 (item · ref)
    pr_ = np.sort(rng.choice(len(X), 128, replace=False))
    ref = cs.Reference(X[pr_], M[pr_], pr_, mm.pairs.cpu(), iA, sd.cms, K=32)
    for kind_g in ('item', 'ref'):
        mg = cs.CHINS(b2, heads=1, gate=kind_g, h=16, ref=ref if kind_g == 'ref' else None, seed=SEED)
        torch.nn.init.normal_(mg.gate_mlp[-1].weight, std=0.1)
        x0 = X[:32].clone(); x1 = x0.clone(); x1[:, 0] += 1.0; x1[:, 3] -= 0.7
        g0, g1 = mg.gate(b2(x0, M[:32]), x0, M[:32]), mg.gate(b2(x1, M[:32]), x1, M[:32])
        pi_ = [i for i, (j, k) in enumerate(mg.pairs.tolist()) if (j, k) == (0, 3)][0]
        U[f'쌍 게이트 불변 ({kind_g}) max|차이|'] = float((g0[:, :, :, pi_] - g1[:, :, :, pi_]).abs().max())
        oth = [i for i, (j, k) in enumerate(mg.pairs.tolist()) if 0 not in (j, k) and 3 not in (j, k)][0]
        U[f'다른 쌍 게이트 변화 ({kind_g})'] = float((g0[:, :, :, oth] - g1[:, :, :, oth]).abs().max())
        assert U[f'쌍 게이트 불변 ({kind_g}) max|차이|'] < 1e-5 and U[f'다른 쌍 게이트 변화 ({kind_g})'] > 1e-6
    # 8. 참조 자기 제외
    s0, _ = ref.summary(X[pr_[:16]], M[pr_[:16]])
    s1, _ = ref.summary(X[pr_[:16]], M[pr_[:16]], row_id=torch.as_tensor(pr_[:16]))
    U['참조 자기 제외로 요약 변화'] = float((s0 - s1).abs().max())
    assert U['참조 자기 제외로 요약 변화'] > 0
    # 9. 단건·배치 추론 일치 · 장치 parity · autodiff vs 유한 차분
    rs = cs.Rules(cs.keys_to_rules_m(base_keys, grid, {8}, iA, sd.cms), X, M, circ_ms=sd.cms, tau=0.2)
    mf = cs.CHINS(b2, heads=2, rules=rs, members=4, seed=SEED)
    with torch.no_grad():
        for q in mf.parameters():
            q.add_(0.05 * torch.randn_like(q))
    p_all = cs.predict(mf, X[:256], M[:256], 'zib', 0, 1, size=256)['mean']
    p_one = np.concatenate([cs.predict(mf, X[i:i + 1], M[i:i + 1], 'zib', 0, 1, size=1)['mean'] for i in range(64)])
    U['단건 vs 배치 max|차이|'] = float(np.abs(p_all[:64] - p_one).max())
    assert U['단건 vs 배치 max|차이|'] < 1e-5
    if DEV.type != 'cpu':
        mf_d = copy.deepcopy(mf).to(DEV)
        p_dev = cs.predict(mf_d, X[:256], M[:256], 'zib', 0, 1)['mean']
        U[f'CPU vs {DEV.type} max|차이|'] = float(np.abs(p_all - p_dev).max())
        assert U[f'CPU vs {DEV.type} max|차이|'] < 1e-4
    md = copy.deepcopy(mf).double()
    md.basis = md.basis.double() if hasattr(md.basis, 'double') else md.basis
    xg = X[:8].double().clone().requires_grad_(True)
    qd = lambda x: -(torch.sigmoid(-md(x, M[:8].double())[..., 0]) * torch.sigmoid(md(x, M[:8].double())[..., 1])).mean(1)
    gA = torch.autograd.grad(qd(xg).sum(), xg)[0]
    h_ = 1e-5
    gF = torch.zeros_like(gA)
    for j in (0, 1, 3, 4):
        e = torch.zeros_like(xg); e[:, j] = h_
        gF[:, j] = (qd(xg.detach() + e) - qd(xg.detach() - e)) / (2 * h_)
    U['autodiff vs 유한 차분 max|차이|'] = float((gA[:, [0, 1, 3, 4]] - gF[:, [0, 1, 3, 4]]).abs().max())
    assert U['autodiff vs 유한 차분 max|차이|'] < 1e-5
    # 10. Stage B 풀이 정확도 : (a) λ1=0 → 닫힌형 ridge 해와 같음, (b) λ1>0 → KKT 조건 [V3-35]
    ms = cs.CHINS(b2, heads=1, seed=SEED)
    yv = torch.as_tensor(sd.y['tr'], dtype=torch.float32)
    ys_ = (yv - yv.mean()) / yv.std()
    ib = cs.stage_b_sgr(ms, X, M, ys_, lam1=0.0, lam2=1e-4, log=lambda *a: None)
    Phi = torch.cat(cs.design_blocks(ms, X, M), 0)
    Pm = Phi - Phi.mean(0)
    sol = torch.linalg.solve(Pm.T @ Pm / len(Pm) + 1e-4 * torch.eye(Pm.shape[1], dtype=torch.float64), Pm.T @ (ys_.double() - ys_.double().mean()) / len(Pm))
    fit_rr = ys_.double().mean() + Pm @ sol
    fit_sb = torch.as_tensor(cs.predict(ms, X, M, 'mse', 0.0, 1.0)['mean']).double()
    U['Stage B (λ1=0, λ2=1e-4) vs 닫힌형 ridge 적합값 max|차이|'] = float((fit_sb - fit_rr).abs().max())
    U['Stage B (λ1=0) 정보'] = ib
    ib2 = cs.stage_b_sgr(ms, X, M, ys_, lam1=0.01, lam2=1e-4, log=lambda *a: None)
    U['Stage B (λ1=0.01) 정보'] = ib2
    assert U['Stage B (λ1=0, λ2=1e-4) vs 닫힌형 ridge 적합값 max|차이|'] < 1e-3 and ib2['kkt'] < 1e-4, U
    # 11. 두 경로 혼합 편미분 (vmap Hessian) 동작
    hp = fx.hessian_paths(mf, X[200:], M[200:], 'zib', [(0, 1), (1, 3)], n=16)
    U['Hessian 두 경로'] = hp
    # 12. 실데이터 : y3 재현 · 시간 cutoff · 순위 라벨 · 교사 [V3-03 · V3-70]
    data()
    fw = W('final')
    d25 = FR[2025]
    c = d25.loc[fw.eval['key'].to_numpy() - 2025 * 10_000_000, 'y3'].to_numpy()
    U['final 창 y3 vs 캐시 상관 (va)'] = float(np.corrcoef(fw.eval['y'], c)[0, 1])
    assert U['final 창 y3 vs 캐시 상관 (va)'] > 0.999
    iw = W('final_in1')
    U['내부 창 1 cutoff < 블록 1 시작'] = bool(iw.cutoff < fw.fit['game_date'][fw.inner == 1].min())
    rg = D.rank_groups(fw, 'fit', min_n=100, min_sw=20)
    U['순위 그룹 (final)'] = {'groups': rg['n_groups'], 'rows': rg['n_rows']}
    U['순위 라벨 최대 날짜 ≤ cutoff'] = bool(fw.all_fit['game_date'].max() <= fw.cutoff)
    MANIFEST['unit'] = U
    write_manifest()
    log('단위 점검 통과\n' + json.dumps(U, ensure_ascii=False, indent=1, default=str))


def _nodes(n):
    yield n
    for k in ('left_child', 'right_child'):
        if k in n:
            yield from _nodes(n[k])


# ===========================================================================
# 11. E10 = 기존 E02 재현 (캐시 특성 · 기존 분할 · chin_v2.fit, 배치 1024) [V3-45]
# ===========================================================================
def part_repro():
    import hof_net as hn
    import stuff_pipeline as sp
    v4 = D.v4()
    FEATS, NUM, CAT = D.FEATS, D.NUM, D.CAT
    cols = sorted(set(v4.input_features) | {'pitcher', 'game_date', 'description', 'type', 'estimated_woba_using_speedangle', 'waste'})
    fr = {}
    for y in (2024, 2025, 2026):
        fr[y] = pd.read_parquet(os.path.join(D.CACHE, f'frame_{y}.parquet'), columns=cols + (['y3', 'split'] if y == 2025 else []))
        fr[y]['vaa_aa'] = v4.model_frame(fr[y][v4.input_features])['vaa_aa'].to_numpy()
    d25 = fr[2025]
    samp = d25[d25['y3'].notna()]
    tr_rows, es_rows = samp[samp['split'] == 'tr'], samp[samp['split'] == 'es']
    prep = hn.Prep(tr_rows, NUM, CAT)
    XM = lambda df: cv.to_xm(*prep(df[FEATS]))
    y_tr, y_es = tr_rows['y3'].to_numpy(), es_rows['y3'].to_numpy()
    ym, ys = float(y_tr.mean()), float(y_tr.std())
    (Xtr, Mtr), (Xes, Mes) = XM(tr_rows), XM(es_rows)
    kinds = [cv.CIRC if f == 'spin_axis' else cv.SPLINE for f in NUM] + [cv.CAT] * len(CAT)
    cms = {NUM.index('spin_axis'): (float(prep.mean['spin_axis']), float(prep.std['spin_axis']))}
    basis = cv.BasisBank(Xtr, Mtr, kinds, circ_ms=cms)
    tt = lambda a: torch.tensor((np.asarray(a) - ym) / ys, dtype=torch.float32)
    tr, es = (Xtr.to(DEV), Mtr.to(DEV), tt(y_tr).to(DEV)), (Xes.to(DEV), Mes.to(DEV), tt(y_es).to(DEV))
    best = (np.inf, None, None)
    for l_ in G([1e-3, 1e-2, 1e-1], [1e-2]):
        m = cv.CHIN(basis, use_pair=True, use_triple=True, use_gate=False, seed=SEED)
        e_, _ = cv.fit(m, tr, es, {'s': 1e-3, 'o2': l_, 'o3': 3 * l_}, DEV, epochs=EPOCHS, batch=1024, seed=SEED, log=log, tag=f'E10 λ={l_}')
        if e_ < best[0]:
            best = (e_, m, l_)
    _, m, l_ = best
    preds = {y: cv.predict(m, *XM(fr[y])) * ys + ym for y in fr}
    lg = {y: v4.predict(fr[y][v4.input_features]) for y in fr}
    # 지표 정의는 기존 chin_v2_experiment.py 4절 (hofnet_experiment.validity) 그대로 : 날짜 기준 검증 기간 전체 투구,
    # 점수는 waste 투구만 NaN, 그룹 n · 스윙 · 헛스윙은 전체 투구로 센다
    import export_web_data as ew
    valid_start = pd.Timestamp(pd.read_json(os.path.join(D.CACHE, 'meta.json'), typ='series')['valid_start'])
    is_tr = (d25['game_date'] < valid_start).to_numpy()
    nw = ~d25['waste'].fillna(False).to_numpy()
    sc = sp.StuffScaler().fit(preds[2025][is_tr & nw])
    s_all = pd.Series(sc.transform(preds[2025]).astype('float32'), index=d25.index).where(nw)
    dv = d25[~is_tr].assign(s=s_all[~is_tr], swing=lambda d: d['description'].isin(ew.SWING_DESC), whiff=lambda d: d['description'].isin(sp.WHIFF_DESC))
    pp = dv.groupby(['pitcher', 'pitch_type'], observed=True).agg(n=('swing', 'size'), s=('s', 'mean'), sw=('swing', 'sum'), wh=('whiff', 'sum')).query('n >= 100')
    rho = float(stats.spearmanr(pp['s'], pp['wh'] / pp['sw']).statistic)
    old = float(pd.read_csv(os.path.join('outputs', 'chin_v2', 'stuff_metrics.csv'), index_col=0, encoding='utf-8-sig').loc['CHIN E02', '검증 투수×구종 ρ(구위, whiff%)'])
    rep = {'E10 ρ whiff (20–80)': rho, '기존 E02': old, '차이': rho - old, 'λ': l_}
    np.savez(os.path.join(OUT, 'repro_preds.npz'), **{f'e10_{y}': preds[y] for y in fr}, **{f'lgbm_v4_{y}': lg[y] for y in fr},
             **{f'index_{y}': fr[y].index.to_numpy() for y in fr})
    MANIFEST['E10_repro'] = rep
    write_manifest()
    REG['E10_repro'] = rep
    save_reg()
    log('E10 재현', rep)
    if not SMOKE and abs(rho - old) > 0.002:
        log('E10 재현 실패 (|차이| > 0.002) → 중단')
        raise SystemExit(2)


# ===========================================================================
# 실행
# ===========================================================================
if __name__ == '__main__':
    {'unit': part_unit, 'repro': part_repro, 'v3': part_v3, 'v2': part_v2, 'e19': part_e19, 'e13': part_e13,
     'synth_v3': lambda: part_synth('v3'), 'synth_v2': lambda: part_synth('v2'), 'final': part_final}[ARGS.part]()
    write_manifest()
    log('끝')
