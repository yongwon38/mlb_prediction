"""
CHIN E20-F 구위 모델 웹 어댑터 (운영 추론 + CHIN-XAI 고유 분해). 실험 코드(experiments/)에 의존하지 않는다

모델 : CHIN v3.1-Lite E20-F (명시적 ANOVA 항 : 주효과 14 · 쌍 91 · 3차 364, TabM 식 4 member, rank 16, ZIB 헤드)
       f_{m,t}(x) = b_{m,t} + Σ_S F_{S,m,t}(x_S)   (t = W : 0 이 될 확률 로짓 π, C : 타구 기대값 로짓 μ)
       E[y]_m = (1 − π_m)·μ_m,  예측 = member 평균.  κ 헤드는 평균에 들어가지 않으므로 계산하지 않는다
       가중치는 build_chin_web_model.py 가 실험 체크포인트 (final 창) 에서 숫자 배열로 옮겨 담는다

설명 (docs/proposals/CHIN-XAI_개발및실험명세.md 2.3절 · A.4 explain_terms, 기준 train_background_v1)
  원점수 q = −E[y]. 기준 투구 r 마다 할선 계수로 두 확률의 곱을 대칭 분해한다
      D_{S,W} = (μ+μ0)/2 · A_W · (F_{S,W}(x) − F_{S,W}(r)),  D_{S,C} = −(1 − (π+π0)/2) · A_C · (F_{S,C}(x) − F_{S,C}(r))
  -> Σ_S D_S = q(x) − q(r) (정리 1). member 마다 분해하고 R 개 기준 투구 · member 를 평균한다
  -> 기준값 base = 배경 평균 예측, Σ 기여 = 예측 − base 가 정확히 성립 (fp64)
  LFC_j = Σ_{S∋j} D_S / |S|  (입력 변수별),  그룹 집합 LIC = 같은 요인 그룹 집합에 속한 항들의 D_S 합
  반환은 모두 예측 (타구질, 낮을수록 좋음) 단위 = −q 단위. 점수 단위 변환은 export (같은 비례 계수 k)

인터페이스 (stuff_model.load_model) : predict · explain(X, exact) · categories · method · add_derived
  explain 은 변수별 LFC 를 해당 입력 열 (vaa_aa -> vaa) 에 넣어 돌려준다 (export 가 요인 그룹으로 합산)
  explain_native 는 그룹별 LFC · 주효과 몫 · 헛스윙 경로 몫 · 상호작용 집합별 LIC 를 함께 돌려준다
"""
from itertools import combinations

import numpy as np
import torch

LIN_TO_INPUT = {'vaa_aa': 'vaa', 'haa_aa': 'haa'}


def bspline3(x, t):
    """3차 B-spline (Cox–de Boor). x [B,q], t [q,m] (양 끝 4중 매듭) -> [B,q,m-4]. 경계 밖은 경계값으로 자른다 (실험 chin_v2.bspline3 과 같은 식)"""
    lo, hi = t[:, 3], t[:, -4]
    x = torch.minimum(torch.maximum(x, lo), hi - 1e-6 * (hi - lo))
    xe = x[..., None]
    B = ((xe >= t[:, :-1]) & (xe < t[:, 1:])).to(x.dtype)
    for k in range(1, 4):
        d1 = t[:, k:-1] - t[:, :-(k + 1)]
        d2 = t[:, k + 1:] - t[:, 1:-k]
        left = torch.where(d1 > 0, (xe - t[:, :-(k + 1)]) / d1.clamp_min(1e-12), torch.zeros_like(d1))
        right = torch.where(d2 > 0, (t[:, k + 1:] - xe) / d2.clamp_min(1e-12), torch.zeros_like(d2))
        B = left * B[..., :-1] + right * B[..., 1:]
    return B


def sigmoid_secant(base, delta):
    """σ 의 할선 기울기 (σ(base+delta) − σ(base)) / delta. 작은 차이는 중점 도함수, 양의 포화 영역은 여확률로 안정화 (명세 A.4)"""
    end = base + delta
    diff = torch.where((base > 0) & (end > 0), torch.sigmoid(-base) - torch.sigmoid(-end), torch.sigmoid(end) - torch.sigmoid(base))
    mid = base + delta / 2
    deriv = torch.sigmoid(mid) * torch.sigmoid(-mid)
    small = delta.abs() <= 1e-6
    return torch.where(small, deriv, diff / torch.where(small, torch.ones_like(delta), delta))


class ChinStuffModel:
    """E20-F 웹 어댑터. 입력 X 는 v4 와 같은 input_features (원값 vaa · plate_z · pitch_type 포함)

    w        : 가중치 · 기저 상수 (numpy 배열 dict, 실험 CHINS state 이름 그대로)
    kinds    : 모델 입력 순서별 기저 종류 ('spline' · 'circ' · 'cat')
    prep     : hof_net.Prep (학습 창 표준화 상수 · 범주), angle : stuff_model.AngleAdjustedStuffModel (학습 창 HAVAA 계수)
    groups   : [(그룹 이름, [입력 열 이름])] (export_web_data.EXPLAIN_GROUPS)
    refs     : 배경 기준 투구 (모델 입력 프레임, features 열) — R 개 전부 사용
    """

    def __init__(self, w, kinds, prep, angle, groups, refs, n_spline=7, fourier_k=2, info=None):
        self.w = {k: np.asarray(v) for k, v in w.items()}
        self.kinds = list(kinds)
        self.prep, self.angle = prep, angle
        self.features = prep.num_cols + prep.cat_cols               # 모델 입력 순서 (수치 다음 범주)
        self.input_features = angle.input_features
        self.n_spline, self.K = n_spline, fourier_k
        self.info = dict(info or {})
        p = len(self.features)
        assert len(self.kinds) == p and self.w['main'].shape[2] == p, '입력 수 불일치'
        g_of = {}
        groups_m = []
        for name, fs in groups:
            fs_m = [f for f in self.features if LIN_TO_INPUT.get(f, f) in fs]
            if fs_m:
                groups_m.append((name, fs_m))
                for f in fs_m:
                    g_of[f] = len(groups_m) - 1
        assert set(g_of) == set(self.features), '그룹에 없는 피처'
        self.groups = groups_m
        self.g_idx = np.array([g_of[f] for f in self.features])
        self._build_alloc()
        self.set_refs(refs)

    # ------------------------------------------------------------------ 구조
    def _build_alloc(self):
        """항 (주효과 · 쌍 · 3차) -> 출력 열 배분 행렬 A [K, C]
        열 : 변수별 LFC (p) | 그룹 주효과 (G) | 상호작용 집합 (그룹 내부 G · 그룹 쌍 · 그룹 3개)"""
        p, G = len(self.features), len(self.groups)
        pairs, triples = self.w['pairs'], self.w['triples']
        self.term_sets = [(j,) for j in range(p)] + [tuple(int(v) for v in r) for r in pairs] + [tuple(int(v) for v in r) for r in triples]
        names = [n for n, _ in self.groups]
        inter = [(g,) for g in range(G)] + list(combinations(range(G), 2)) + list(combinations(range(G), 3))
        self.inter_sets = inter
        self.inter_names = [('·'.join(names[g] for g in s) + (' 내부' if len(s) == 1 else '')) for s in inter]
        col_of = {s: i for i, s in enumerate(inter)}
        C = p + G + len(inter)
        A = np.zeros((len(self.term_sets), C))
        for k, S in enumerate(self.term_sets):
            for j in S:
                A[k, j] += 1.0 / len(S)
            gs = tuple(sorted(set(int(self.g_idx[j]) for j in S)))
            if len(S) == 1:
                A[k, p + gs[0]] = 1.0
            else:
                A[k, p + G + col_of[gs]] = 1.0
        self.alloc = A
        self.n_cols = (p, G, len(inter))

    def _xm(self, F):
        """FEATS 프레임 -> (X, M) float32 텐서 (실험 chin_v2.to_xm : 범주 코드 2 -> 1, 코드 0 = 미관측 -> 결측)"""
        xn, miss, xc = self.prep(F)
        if xc.shape[1] == 0:
            return xn.float(), miss.float()
        return torch.cat([xn.float(), (xc == 2).float()], 1), torch.cat([miss.float(), (xc == 0).float()], 1)

    def _basis(self, X, M):
        w = self.w
        B = X.shape[0]
        p, d = w['basis.mu'].shape
        out = X.new_zeros(B, p, d)
        sp = [j for j, k in enumerate(self.kinds) if k == 'spline']
        ci = [j for j, k in enumerate(self.kinds) if k == 'circ']
        ca = [j for j, k in enumerate(self.kinds) if k == 'cat']
        if sp:
            ms = M[:, sp]
            bs = bspline3(X[:, sp], torch.from_numpy(w['basis.knots'])) * (1 - ms)[..., None]
            nb = bs.shape[-1]
            out[:, sp, :nb] = bs
            out[:, sp, nb] = ms
        if ci:
            a = (X[:, ci] * torch.from_numpy(w['basis.circ_std']) + torch.from_numpy(w['basis.circ_mean'])) * (np.pi / 180)
            m = M[:, ci]
            f = torch.stack([g(k * a) for k in range(1, self.K + 1) for g in (torch.sin, torch.cos)], -1) * (1 - m)[..., None]
            out[:, ci, :2 * self.K] = f
            out[:, ci, 2 * self.K] = m
        if ca:
            out[:, ca, 0] = X[:, ca] * (1 - M[:, ca])
            out[:, ca, 1] = M[:, ca]
        return (out - torch.from_numpy(w['basis.mu'])) / torch.from_numpy(w['basis.sd']) * torch.from_numpy(w['basis.used'])

    @torch.no_grad()
    def _terms(self, X, M):
        """항 값 T [B, member, 2 (W·C), K] (float64, 계산은 float32). 항 순서 = term_sets"""
        w = self.w
        b = self._basis(X, M)
        pairs, triples = torch.from_numpy(w['pairs']), torch.from_numpy(w['triples'])
        m2, m3 = torch.from_numpy(w['mask2']), torch.from_numpy(w['mask3'])
        out = []
        for m in range(w['main'].shape[0]):
            main = torch.einsum('bpd,hpd->bhp', b, torch.from_numpy(w['main'][m, :2]))
            Wm = torch.from_numpy(w['mod_r'][m])[:, :, None] * torch.from_numpy(w['proj']) * torch.from_numpy(w['mod_s'][m])[:, None, :]
            u = torch.einsum('bpd,pdr->bpr', b, Wm)
            p2 = u[:, pairs[:, 0]] * u[:, pairs[:, 1]] * m2
            pair = torch.einsum('bkr,hkr->bhk', p2, torch.from_numpy(w['a2'][m, :2]))
            p3 = u[:, triples[:, 0]] * u[:, triples[:, 1]] * u[:, triples[:, 2]] * m3
            tri = torch.einsum('bkr,hkr->bhk', p3, torch.from_numpy(w['a3'][m, :2]))
            out.append(torch.cat([main, pair, tri], -1).double())
        return torch.stack(out, 1)

    def _bias(self):
        return torch.from_numpy(self.w['bias'][:, :2]).double()          # [member, 2]

    def _frame(self, X):
        return self.angle.model_frame(X)

    def _iter_terms(self, F, size=4096):
        for i in range(0, len(F), size):
            yield self._terms(*self._xm(F.iloc[i:i + size]))

    # ------------------------------------------------------------------ 배경 기준
    def set_refs(self, refs):
        """배경 기준 투구 (모델 입력 프레임). 항 · 로짓 · 배분 열 값을 미리 계산"""
        self.refs = refs[self.features].reset_index(drop=True)
        T = torch.cat(list(self._iter_terms(self.refs)))                  # [R, member, 2, K]
        self._ref_eta = self._bias()[None] + T.sum(-1)                    # [R, member, 2]
        self._ref_P = T @ torch.from_numpy(self.alloc)                    # [R, member, 2, C]
        ey = torch.sigmoid(-self._ref_eta[..., 0]) * torch.sigmoid(self._ref_eta[..., 1])
        self.base = float(ey.mean())

    # ------------------------------------------------------------------ 예측 · 분해
    def predict_frame(self, F, size=4096):
        """FEATS 프레임 (vaa_aa 계산된 모델 입력) -> E[y] member 평균 (float64)"""
        b = self._bias()
        out = []
        for T in self._iter_terms(F, size):
            eta = b[None] + T.sum(-1)
            out.append((torch.sigmoid(-eta[..., 0]) * torch.sigmoid(eta[..., 1])).mean(1))
        return torch.cat(out).numpy() if out else np.zeros(0)

    def predict(self, X):
        return self.predict_frame(self._frame(X))

    def explain_frame(self, F, size=2048):
        """고유 분해 (예측 단위). 반환 dict :
        pred [n], base (float), lfc [n,p] 변수별, lfc_w [n,p] 헛스윙 경로 (π 변화) 몫,
        main_g [n,G] 그룹 주효과, lic [n, 상호작용 집합 수] 집합별 LIC, set_names"""
        p, G, NI = self.n_cols
        b, A = self._bias(), torch.from_numpy(self.alloc)
        R = len(self.refs)
        e_w, e_c = self._ref_eta[..., 0].T, self._ref_eta[..., 1].T          # [member, R]
        P_w, P_c = self._ref_P[..., 0, :], self._ref_P[..., 1, :]             # [R, member, C]
        res = {k: [] for k in ('pred', 'lfc', 'lfc_w', 'main_g', 'lic')}
        for T in self._iter_terms(F, size):
            eta = b[None] + T.sum(-1)                                          # [n, member, 2]
            P = T @ A                                                          # [n, member, 2, C]
            xw, xc = eta[..., 0][..., None], eta[..., 1][..., None]            # [n, member, 1]
            pi, mu, comp = torch.sigmoid(xw), torch.sigmoid(xc), torch.sigmoid(-xw)
            pi0, mu0, comp0 = torch.sigmoid(e_w)[None], torch.sigmoid(e_c)[None], torch.sigmoid(-e_w)[None]
            cw = (mu + mu0) / 2 * sigmoid_secant(e_w[None].expand_as(pi0 * pi), (xw - e_w[None]))      # [n, member, R]
            cc = -(comp + comp0) / 2 * sigmoid_secant(e_c[None].expand_as(mu0 * mu), (xc - e_c[None]))
            # Σ_r c_r (P(x) − P(r)) / R  -> q 단위 기여 [n, member, C]
            Dw = (cw.sum(-1, keepdim=True) * P[..., 0, :] - torch.einsum('nmr,rmc->nmc', cw, P_w)) / R
            Dc = (cc.sum(-1, keepdim=True) * P[..., 1, :] - torch.einsum('nmr,rmc->nmc', cc, P_c)) / R
            Dw, Dc = -Dw.mean(1), -Dc.mean(1)                                  # member 평균, 예측 (= −q) 단위
            D = Dw + Dc
            res['pred'].append((comp * mu)[..., 0].mean(1))
            res['lfc'].append(D[:, :p]); res['lfc_w'].append(Dw[:, :p])
            res['main_g'].append(D[:, p:p + G]); res['lic'].append(D[:, p + G:])
        out = {k: torch.cat(v).numpy() for k, v in res.items()}
        out['base'] = self.base
        out['set_names'] = list(self.inter_names)
        return out

    def explain_native(self, X, size=2048):
        """입력 X (input_features) -> explain_frame + 그룹 합 (lfc_g · lfc_w_g)"""
        out = self.explain_frame(self._frame(X), size)
        G = len(self.groups)
        gsum = lambda a: np.column_stack([a[:, self.g_idx == g].sum(1) for g in range(G)])
        out['lfc_g'], out['lfc_w_g'] = gsum(out['lfc']), gsum(out['lfc_w'])
        return out

    # ------------------------------------------------------------------ 인터페이스
    def explain(self, X, exact=True):
        """(n, X 열 수) 변수별 LFC (vaa_aa -> vaa 열), base. 위치 · 구종 열은 0"""
        e = self.explain_frame(self._frame(X))
        cols = list(X.columns)
        out = np.zeros((len(X), len(cols)))
        for j, f in enumerate(self.features):
            out[:, cols.index(LIN_TO_INPUT.get(f, f))] += e['lfc'][:, j]
        return out, e['base']

    def method(self, exact=True):
        return 'lfc'

    @property
    def categories(self):
        return self.angle.categories

    def add_derived(self, d):
        return self.angle.add_derived(d)
