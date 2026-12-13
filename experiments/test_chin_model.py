"""chin_model (E20-F 웹 어댑터 + CHIN-XAI 고유 분해) 검증 G2. 실행 : python -m pytest experiments/test_chin_model.py -q

명세 (docs/proposals/CHIN-XAI_개발및실험명세.md) A.4 참조 구현 · A.10 체크리스트 중 이 범위 (LFC · 경로 · 주효과/상호작용 · 집합 LIC) 해당 항목 :
  완전성 (fp64), 점수 단위 가법성, 주효과+상호작용 = LFC, 경로 합, 참조 구현 (numpy explain_terms) 과 일치, 기준 행 = 0,
  포화 · 상쇄 · 작은 차이 (할선), member · 기준 투구 순서 불변
models/chin (build_chin_web_model.py) 과 outputs/vaa_exp/cache/frame_2025.parquet 가 있어야 한다 (없으면 skip)"""
import copy
import os

import _root  # noqa: F401
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import expit

MD = os.path.join('models', 'chin')
FR = os.path.join('outputs', 'vaa_exp', 'cache', 'frame_2025.parquet')
pytestmark = pytest.mark.skipif(not (os.path.exists(os.path.join(MD, 'stage3_stuff_lgbm.joblib')) and os.path.exists(FR)),
                                reason='models/chin 또는 frame_2025 없음')


# ---- 명세 A.4 참조 구현 (그대로 옮김, 행렬 배분만 dense)
def ref_secant(base, delta):
    base, delta = np.broadcast_arrays(np.asarray(base, dtype=np.float64), np.asarray(delta, dtype=np.float64))
    end = base + delta
    diff = np.where((base > 0) & (end > 0), expit(-base) - expit(-end), expit(end) - expit(base))
    mid = base + delta / 2
    deriv = expit(mid) * expit(-mid)
    return np.divide(diff, delta, out=deriv.copy(), where=np.abs(delta) > 1e-6)


def ref_explain_terms(w, c, base_w, base_c, sets, p, ref_w=0.0, ref_c=0.0):
    dw, dc = w - ref_w, c - ref_c
    bw = np.broadcast_to(np.asarray(base_w, dtype=np.float64), (len(w),))
    bc = np.broadcast_to(np.asarray(base_c, dtype=np.float64), (len(w),))
    sw, sc = dw.sum(1), dc.sum(1)
    mu0, mu = expit(bc), expit(bc + sc)
    comp0, comp = expit(-bw), expit(-(bw + sw))
    d_w = ((mu + mu0) / 2 * ref_secant(bw, sw))[:, None] * dw
    d_c = (-(comp + comp0) / 2 * ref_secant(bc, sc))[:, None] * dc
    A = np.zeros((len(sets), p))
    for k, s in enumerate(sets):
        A[k, list(s)] = 1.0 / len(s)
    q, q0 = -comp * mu, -comp0 * mu0
    np.testing.assert_allclose(q0 + (d_w + d_c).sum(1), q, atol=1e-8, rtol=1e-7)
    return dict(q=q, q0=q0, lfc=(d_w + d_c) @ A, lfc_w=d_w @ A, lic=d_w + d_c)


@pytest.fixture(scope='module')
def env():
    import joblib
    import stuff_model as sm
    model = sm.load_model(MD)
    scaler = joblib.load(os.path.join(MD, 'stage4_stuff_scaler.joblib'))
    d = pd.read_parquet(FR, columns=model.input_features + ['waste'])
    d = d[~d['waste']].sample(1500, random_state=42)
    for col, cats in zip(['pitch_type', 'p_throws'], model.categories):
        d[col] = pd.Categorical(d[col].astype(str), categories=cats)
    return model, scaler, d[model.input_features]


def test_completeness_and_parts(env):
    model, _, X = env
    pred = model.predict(X)
    e = model.explain_native(X)
    np.testing.assert_allclose(e['base'] + e['lfc'].sum(1), pred, atol=1e-8)            # base + ΣLFC = 예측
    np.testing.assert_allclose(e['pred'], pred, atol=1e-8)
    np.testing.assert_allclose(e['lfc_g'].sum(1), e['lfc'].sum(1), atol=1e-12)
    np.testing.assert_allclose(e['main_g'].sum(1) + e['lic'].sum(1), e['lfc'].sum(1), atol=1e-12)   # 주효과 + 상호작용 = LFC
    assert e['lic'].shape[1] == len(e['set_names']) == 8 + 28 + 56
    c, base = model.explain(X, exact=False)
    np.testing.assert_allclose(base + c.sum(1), pred, atol=1e-8)
    assert np.all(c[:, list(X.columns).index('plate_z')] == 0) and np.all(c[:, list(X.columns).index('pitch_type')] == 0)


def _member_terms(model, X):
    Xt, Mt = model._xm(model._frame(X))
    T = model._terms(Xt, Mt).numpy()                    # [n, member, 2, K]
    Tr = model._terms(*model._xm(model.refs)).numpy()   # [R, member, 2, K]
    return T, Tr, model.w['bias'][:, :2].astype('float64')


def test_matches_reference_implementation(env):
    """member 별 · 기준 투구 별로 명세 A.4 explain_terms 를 돌려 평균한 값 = 운영 분해"""
    model, _, X = env
    Xs = X.iloc[:200]
    T, Tr, b = _member_terms(model, Xs)
    p = len(model.features)
    lfc, lfc_w = np.zeros((len(Xs), p)), np.zeros((len(Xs), p))
    for m in range(T.shape[1]):
        for r in range(len(Tr)):
            o = ref_explain_terms(T[:, m, 0], T[:, m, 1], b[m, 0] + Tr[r, m, 0].sum(), b[m, 1] + Tr[r, m, 1].sum(), model.term_sets, p,
                                  Tr[r, m, 0], Tr[r, m, 1])
            lfc += o['lfc']; lfc_w += o['lfc_w']
    n = T.shape[1] * len(Tr)
    e = model.explain_native(Xs)
    np.testing.assert_allclose(e['lfc'], -lfc / n, atol=1e-10)          # 운영 반환은 예측 (= −q) 단위
    np.testing.assert_allclose(e['lfc_w'], -lfc_w / n, atol=1e-10)


def test_path_totals(env):
    """Σ 헛스윙 경로 = −평균 (μ+μ0)/2 (π−π0) (두 확률 곱의 대칭 분해)"""
    model, _, X = env
    Xs = X.iloc[:300]
    T, Tr, b = _member_terms(model, Xs)
    ex, er = b[None] + T.sum(-1), b[None] + Tr.sum(-1)                  # [n, member, 2], [R, member, 2]
    pi, mu = expit(ex[..., 0])[..., None], expit(ex[..., 1])[..., None]
    pi0, mu0 = expit(er[..., 0]).T[None], expit(er[..., 1]).T[None]
    whiff = ((mu + mu0) / 2 * (pi - pi0)).mean((1, 2))
    contact = (-(1 - (pi + pi0) / 2) * (mu - mu0)).mean((1, 2))
    e = model.explain_native(Xs)
    np.testing.assert_allclose(e['lfc_w'].sum(1), -whiff, atol=1e-10)
    np.testing.assert_allclose((e['lfc'] - e['lfc_w']).sum(1), -contact, atol=1e-10)


def test_reference_row_is_zero(env):
    model, _, X = env
    m1 = copy.copy(model)
    m1.set_refs(m1._frame(X.iloc[:1]))
    e = m1.explain_native(X.iloc[:1])
    np.testing.assert_allclose(e['lfc'], 0, atol=1e-12)
    np.testing.assert_allclose(e['lic'], 0, atol=1e-12)
    assert abs(e['base'] - e['pred'][0]) < 1e-12


def test_score_unit_additivity(env):
    import export_web_data as ew
    model, scaler, X = env
    pred = model.predict(X)
    score = scaler.transform(pred)
    c, S0, method = ew.explain_contrib(model, scaler, X, pred, score, 2025, None, ver='chin')     # 내부에서 S0 + Σc = s (1e-6) 확인
    assert method == 'lfc' and c.shape[1] == len(ew.EXPLAIN_GROUPS)
    far = np.abs(pred - model.explain(X)[1]) >= 1e-4          # export 와 같이 기준값 근처 (|Δ| < 1e-4) 는 스케일러 수치 미분 -> 가법성 검사 제외
    assert far.mean() > 0.99
    np.testing.assert_allclose((S0 + c.sum(1))[far], score[far], atol=1e-6)


def test_secant_saturation_and_cancellation():
    import chin_model as cm
    for b in (-50., 0., 50.):
        for d in (-100., -1e-10, 0., 1e-10, 100.):
            v = cm.sigmoid_secant(torch.tensor([b], dtype=torch.float64), torch.tensor([d], dtype=torch.float64)).numpy()
            assert np.isfinite(v).all()
            np.testing.assert_allclose(v, ref_secant(np.array([b]), np.array([d])), rtol=1e-9, atol=1e-15)
    g = np.random.default_rng(42)
    b, d = g.normal(0, 3, 2000), g.normal(0, 2, 2000)
    np.testing.assert_allclose(cm.sigmoid_secant(torch.from_numpy(b), torch.from_numpy(d)).numpy(), ref_secant(b, d), rtol=1e-9, atol=1e-15)
    # 총 로짓 변화 0 (상쇄) : 개별 항은 0 이 아니다 (명세 A.4 _test)
    o = ref_explain_terms(np.array([[1., -1.]]), np.zeros((1, 2)), 0., 0., [(0,), (1,)], 2)
    np.testing.assert_allclose(o['lic'], [[.125, -.125]])


def test_member_and_reference_order_invariance(env):
    model, _, X = env
    Xs = X.iloc[:300]
    e0 = model.explain_native(Xs)
    m1 = copy.copy(model)
    perm = np.array([2, 0, 3, 1])
    m1.w = {k: (v[perm] if k in ('bias', 'main', 'a2', 'a3', 'mod_r', 'mod_s') else v) for k, v in model.w.items()}
    m1.set_refs(model.refs.iloc[::-1])
    e1 = m1.explain_native(Xs)
    np.testing.assert_allclose(m1.predict(Xs), model.predict(Xs), atol=1e-12)
    for k in ('lfc', 'lfc_w', 'main_g', 'lic'):
        np.testing.assert_allclose(e1[k], e0[k], atol=1e-12)
    assert abs(e1['base'] - e0['base']) < 1e-12
