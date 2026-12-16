"""SABR v2 원고 수치 대조 : web/lib/research.ts (JSON 덤프) 의 모든 수치를 outputs/sabr_v2 산출물과 비교한다.

사용 (프로젝트 루트) :
  1) cd web && npx tsc lib/research.ts --outDir <tmp> --module commonjs --resolveJsonModule --esModuleInterop --target es2019 --skipLibCheck
     (경로 별칭 타입 오류는 무시해도 JS 는 생성된다)
  2) node -e "require('fs').writeFileSync('<tmp>/research_dump.json', JSON.stringify(require('<tmp>/research.js').RESEARCH))"
  3) python experiments/sabr_check_numbers.py <tmp>/research_dump.json
각 값은 화면에 표시하는 자릿수(dec)로 반올림해 같은지 본다. 틀린 줄이 하나라도 있으면 종료 코드 1.
"""
import json
import sys

import pandas as pd

OUT = 'outputs/sabr_v2'
R = json.load(open(sys.argv[1], encoding='utf-8'))
S = json.load(open(f'{OUT}/summary.json', encoding='utf-8'))
rd = lambda f: pd.read_csv(f'{OUT}/{f}')
bad, n_ok = [], 0


def chk(name, val, truth, dec):
    """val 을 dec 자리로 표시했을 때 truth 를 dec 자리로 반올림한 값과 같아야 한다"""
    global n_ok
    t = float(truth)
    ok = abs(round(float(val), dec) - round(t + 1e-12 * (1 if t >= 0 else -1), dec)) < 10 ** -(dec + 3)
    if ok:
        n_ok += 1
    else:
        bad.append(f'{name}: research={val} truth={t:.6f} (dec {dec})')


def chk_ci(name, val, truth3, dec):
    for i, s in enumerate(('', '_lo', '_hi')):
        chk(name + s, val[i], truth3[i], dec)


# ---------------------------------------------------------------- 기본
for y in ('2024', '2025', '2026'):
    chk(f'pitches {y}', R['pitches'][f'y{y}'], S['n_pitches_eligible'][y], 0)
chk('baseGrade', R['baseGrade'], S['S0'], 1)
chk('g100', R['groups2026']['g100'], S['groups_2026_100'], 0)
chk('g300', R['groups2026']['g300'], S['groups_2026_300'], 0)

# ---------------------------------------------------------------- V1
mv = rd('metrics_validity.csv')
MOD = {'chin': 'CHIN E20-F', 'lgbm': 'LGBM v4'}  # 자체 모델 비교는 LightGBM 만 (HOF-Net 제외)
row = lambda smp, k: mv[mv['sample'].str.startswith(smp) & (mv['model'] == MOD[k])].iloc[0]
for k in MOD:
    chk(f'v2026 {k} whiff', R['validity']['y2026'][k]['whiff'], row('2026', k)['rho_whiff'], 3)
    chk(f'v2026 {k} xc', R['validity']['y2026'][k]['xwobacon'], row('2026', k)['rho_xwobacon'], 3)
    chk(f'v2024 {k}', R['validity']['y2024'][k], row('2024', k)['rho_whiff'], 3)
    chk(f'valid25 {k}', R['validity']['valid25'][k], row('2025 검증', k)['rho_whiff'], 3)
chk('groups 2026', R['validity']['groups']['y2026'], row('2026', 'chin')['groups'], 0)
chk('groups 2024', R['validity']['groups']['y2024'], row('2024', 'chin')['groups'], 0)
chk('groups valid25', R['validity']['groups']['valid25'], row('2025 검증', 'chin')['groups'], 0)
md = rd('metrics_validity_delta_2026.csv')
for k, lab in (('lgbm', 'LGBM v4'),):
    r_ = md[md['pair'].str.contains(lab, regex=False)].iloc[0]
    chk_ci(f'delta {k}', R['delta'][k], (r_['delta'], r_['ci_lo'], r_['ci_hi']), 3)

# ---------------------------------------------------------------- V2 · V3
ms = rd('metrics_stability_predictive.csv')
for key, pair in (('forward', '2025→2026'), ('retro', '2024→2025')):
    r_ = ms[ms['pair'] == pair].iloc[0]
    chk(f'stab {key} groups', R['stability'][key]['groups'], r_['groups'], 0)
    chk(f'stab {key} whiff', R['stability'][key]['whiff'], r_['r_whiff_self'], 3)
    chk(f'pred {key} whiff', R['predictive'][key]['whiff'], r_['rho_whiff_next_from_whiff'], 3)
    for k, lab in MOD.items():
        chk(f'stab {key} {k}', R['stability'][key][k], r_[f'r_stuff_self | {lab}'], 3)
        chk(f'pred {key} {k}', R['predictive'][key][k], r_[f'rho_whiff_next_from_stuff | {lab}'], 3)

# ---------------------------------------------------------------- V4 · R
sh = rd('metrics_split_half_2026.csv')
c_ = sh[(sh['metric'] == 'CHIN E20-F') & sh['within_pitch_type']].iloc[0]
w_ = sh[(sh['metric'] == 'whiff%') & sh['within_pitch_type']].iloc[0]
chk('split groups', R['splitHalf']['groups'], c_['groups'], 0)
chk('split stuffR', R['splitHalf']['stuffR'], c_['split_half_r'], 2)
chk('split stuffK', R['splitHalf']['stuffK'], c_['K_model_n_for_reliability_0.5'], 0)
chk('split whiffR', R['splitHalf']['whiffR'], w_['split_half_r'], 2)
chk('split whiffK', R['splitHalf']['whiffK'], w_['K_model_n_for_reliability_0.5'], 0)
chk('split halfPitches', R['splitHalf']['halfPitches'], c_['avg_half_size'], 0)
chk('split halfSwings', R['splitHalf']['halfSwings'], w_['avg_half_size'], 0)
cv = rd('stability_curve_2026.csv')
for key, pre in (('stuff', 'stuff'), ('whiff', 'whiff')):
    t = cv[cv['metric'].str.startswith(pre)].sort_values('n')
    chk(f'curve {key} groups', R['curve'][key]['groups'], t['groups'].iloc[0], 0)
    for i, (_, r_) in enumerate(t.iterrows()):
        chk(f'curve n', R['curve']['ns'][i], r_['n'], 0)
        for a, b in (('r', 'r_mean'), ('lo', 'r_lo'), ('hi', 'r_hi'), ('model', 'r_model')):
            chk(f'curve {key} {a} n={r_["n"]}', R['curve'][key][a][i], r_[b], 2)

# ---------------------------------------------------------------- H
h, H = S['heads'], R['heads']
for a, b in (('piTarget', 'league_pi_hat_on_target'), ('wOverWB', 'league_W_over_WB'), ('piSwings', 'league_pi_hat_on_swings'),
             ('wOverSwing', 'league_W_over_swing'), ('muBip', 'league_mu_hat_on_bip'), ('hitBip', 'league_hit_score_on_bip'),
             ('rhoPiWWB', 'groups300_rho_pi_W_WB'), ('rhoPiWhiff', 'groups300_rho_pi_whiff%')):
    chk(f'heads {a}', H[a], h[b], 3 if a not in ('rhoPiWhiff',) else 2)
hc = rd('head_calibration_2026.csv')
chk('dec lo pi', H['deciles']['lo'][0], hc['pi_hat'].iloc[0], 3)
chk('dec lo real', H['deciles']['lo'][1], hc['whiff_among_wb'].iloc[0], 3)
chk('dec hi pi', H['deciles']['hi'][0], hc['pi_hat'].iloc[-1], 3)
chk('dec hi real', H['deciles']['hi'][1], hc['whiff_among_wb'].iloc[-1], 3)
chk('dec maxGap', H['deciles']['maxGap'], (hc['pi_hat'] - hc['whiff_among_wb']).abs().max(), 3)

# ---------------------------------------------------------------- A
pv = rd('path_validity_within_type_2026.csv')
KEY = {'wWhiff': ('whiff_path', 'whiff%'), 'piWhiff': ('pi', 'whiff%'), 'cXc': ('contact_path', 'xc'), 'muXc': ('mu', 'xc'),
       'cBarrel': ('contact_path', 'barrel'), 'cGb': ('contact_path', 'gb'), 'cWhiff': ('contact_path', 'whiff%')}
for x in R['pathValidity']['rows']:
    p, o = KEY[x['key']]
    for kind, col in (('pooled', 'pooled'), ('within_pitch_type', 'within')):
        r_ = pv[(pv['kind'] == kind) & (pv['predictor'] == p) & (pv['outcome'] == o)].iloc[0]
        chk_ci(f'pv {x["key"]} {col}', x[col], (r_['rho'], r_['ci_lo'], r_['ci_hi']), 3)
bt = rd('path_validity_by_type_2026.csv').set_index('pitch_type')
for x in R['pathValidity']['byType']:
    chk(f'byType {x["pt"]} rho', x['rho'], bt.loc[x['pt'], 'contact_path~xc'], 2)
    chk(f'byType {x["pt"]} groups', x['groups'], bt.loc[x['pt'], 'groups'], 0)
ps = S['path_size']
for a, b, d in (('pitchSdW', 'pitch_sd_whiff_path', 1), ('pitchSdC', 'pitch_sd_contact_path', 1), ('pitchCorr', 'pitch_corr_paths', 2),
                ('groupSdW', 'group300_sd_whiff_path', 1), ('groupSdC', 'group300_sd_contact_path', 1), ('groupCorr', 'group300_corr_paths', 2),
                ('groupSdStuff', 'group300_sd_stuff', 1)):
    chk(f'pathSize {a}', R['pathSize'][a], ps[b], d)

# ---------------------------------------------------------------- 다음 시즌
nx = rd('path_next_season_2025_2026.csv').set_index('stat')
N = R['nextSeason']
chk('next groups', N['groups'], nx['groups'].iloc[0], 0)
yy = S['year_over_year_2025_2026']
for a, b in (('w', 'r_whiff_path'), ('c', 'r_contact_path'), ('stuff', 'r_stuff'), ('whiff', 'r_whiff%'), ('xc', 'r_xc')):
    chk(f'yoy {a}', N['yoy'][a], yy[b], 3)
MAPW = {'w': 'whiff_path_a->whiff%_b', 'stuff': 'stuff_a->whiff%_b', 'self': 'whiff%_a->whiff%_b'}
MAPC = {'c': 'contact_path_a->xc_b', 'stuff': 'stuff_a->xc_b', 'self': 'xc_a->xc_b'}
for kind in ('pooled', 'within'):
    for a, s in MAPW.items():
        r_ = nx.loc[f'{kind} {s}']
        chk_ci(f'next whiff {kind} {a}', N['whiff'][kind][a], (r_['value'], r_['ci_lo'], r_['ci_hi']), 3)
    for a, s in MAPC.items():
        r_ = nx.loc[f'{kind} {s}']
        chk_ci(f'next contact {kind} {a}', N['contact'][kind][a], (r_['value'], r_['ci_lo'], r_['ci_hi']), 3)
    r_ = nx.loc[f'Δ {kind} whiff_path−whiff%']
    chk_ci(f'next whiff {kind} delta', N['whiff'][kind]['delta'], (r_['value'], r_['ci_lo'], r_['ci_hi']), 3)
    r_ = nx.loc[f'Δ {kind} (−contact_path)−xc']
    chk_ci(f'next contact {kind} delta', N['contact'][kind]['delta'], (r_['value'], r_['ci_lo'], r_['ci_hi']), 3)

# ---------------------------------------------------------------- B
rg = rd('same_grade_regression.csv').set_index('outcome')
for key, o in (('whiff', 'whiff%'), ('xc', 'xc')):
    r_, G = rg.loc[o], R['sameGrade'][key]
    chk(f'B {key} nTrain', G['nTrain'], r_['n_train'], 0)
    chk(f'B {key} nTest', G['nTest'], r_['n_test'], 0)
    chk(f'B {key} r2m0', G['r2m0'], r_['R2_M0'], 4)
    chk(f'B {key} r2m1', G['r2m1'], r_['R2_M1'], 4)
    chk_ci(f'B {key} dR2', G['dR2'], (r_['dR2'], r_['dR2_lo'], r_['dR2_hi']), 4)
    chk(f'B {key} coef25', G['coef25'], r_['coef_R_per10_2025fit'], 4)
    chk_ci(f'B {key} coef26', G['coef26'], (r_['coef_R_per10_2026'], r_['coef_lo'], r_['coef_hi']), 4)
tc = rd('same_grade_terciles_2026.csv')
TER = ['contact-leaning', 'middle', 'whiff-leaning']
for i, t in enumerate(TER):
    q = tc[tc['tercile'] == t].set_index('metric')
    chk(f'ter {t} groups', R['sameGrade']['terciles']['groups'][i], q['groups'].iloc[0], 0)
    for m in ('whiff', 'xc', 'gb'):
        mm = 'whiff%' if m == 'whiff' else m
        chk_ci(f'ter {t} {m}', R['sameGrade']['terciles'][m][i], (q.loc[mm, 'dev'], q.loc[mm, 'ci_lo'], q.loc[mm, 'ci_hi']), 4)
    chk(f'ter {t} stuff', R['sameGrade']['terciles']['stuff'][i], q.loc['stuff', 'dev'], 2)
pp = S['pairs']
P = R['sameGrade']['pairs']
chk('pairs n', P['n'], pp['pairs'], 0)
chk_ci('pairs whiff', P['whiff'], (pp['whiff_leaning_higher_whiff%'], pp['w_lo'], pp['w_hi']), 3)
chk_ci('pairs xc', P['xc'], (pp['contact_leaning_lower_xwobacon'], pp['c_lo'], pp['c_hi']), 3)
chk_ci('pairs gb', P['gb'], (pp['contact_leaning_higher_gb%'], pp['g_lo'], pp['g_hi']), 3)

# ---------------------------------------------------------------- C1
cp = rd('case_pairs_2026.csv')
cpk = cp.drop_duplicates(['pitcher', 'pitch_type']).set_index(['pitcher', 'pitch_type'])
for key in ('meyer', 'bassitt'):
    c = R['cases'][key]
    r_ = cpk.loc[(c['id'], c['pt'])]
    for a, b, d in (('n', 'n', 0), ('stuff', 'stuff', 2), ('w', 'whiff_path', 2), ('c', 'contact_path', 2), ('pi', 'pi', 3), ('mu', 'mu', 3),
                    ('whiff', 'whiff%', 3), ('csw', 'csw', 3), ('xc', 'xc', 3), ('barrel', 'barrel', 3), ('gb', 'gb', 3), ('ev', 'ev', 1),
                    ('la', 'la', 1), ('bip', 'nxc', 0)):
        chk(f'case {key} {a}', c[a], r_[b], d)
    for j in range(8):
        chk(f'factor {key} w{j}', R['cases']['factors'][key][j][0], r_[f'w_{j}'], 2)
        chk(f'factor {key} c{j}', R['cases']['factors'][key][j][1], r_[f'c_{j}'], 2)
    ph = R['cases']['physics'][key]
    for a, b, d in (('velo', 'ph_release_speed', 1), ('ivb', 'ph_pfx_z', 1), ('hb', 'ph_pfx_x', 1), ('vaa', 'ph_vaa_adj', 1), ('spin', 'ph_release_spin_rate', 0),
                    ('arm', 'ph_arm_angle', 1), ('ext', 'ph_release_extension', 1), ('dv', 'ph_velo_diff', 1), ('divb', 'ph_ivb_diff', 1), ('dhb', 'ph_hb_diff', 1)):
        chk(f'phys {key} {a}', ph[a], r_[b], d)
    top = json.loads(r_['top_sets'])
    for i, x in enumerate(R['cases']['topSets'][key]):
        if x['set'] != top[i]['groups']:
            bad.append(f'topSets {key} {i}: {x["set"]} vs {top[i]["groups"]}')
        chk(f'topSets {key} {i}', x['pts'], top[i]['pts'], 2)
for pair in R['cases']['sweeperPairs']:
    for x in pair:
        r_ = cpk.loc[(x['id'], x['pt'])]
        for a, b, d in (('stuff', 'stuff', 2), ('w', 'whiff_path', 2), ('c', 'contact_path', 2), ('whiff', 'whiff%', 3), ('xc', 'xc', 3), ('bip', 'nxc', 0)):
            chk(f'sweeper {x["name"]} {a}', x[a], r_[b], d)

# ---------------------------------------------------------------- 리더보드 · 상호작용
for key, f in (('leadersWhiff', 'leaders_whiff_path_2026.csv'), ('leadersContact', 'leaders_contact_path_2026.csv')):
    lb = rd(f).head(10)
    for x, (_, r_) in zip(R[key], lb.iterrows()):
        if (x['id'], x['pt']) != (r_['pitcher'], r_['pitch_type']):
            bad.append(f'{key} order {x["name"]} vs {r_["name"]}')
        for a, b, d in (('n', 'n', 0), ('stuff', 'stuff', 1), ('w', 'whiff_path', 1), ('c', 'contact_path', 1), ('whiff', 'whiff%', 3),
                        ('xwobacon', 'xc', 3), ('bip', 'nxc', 0)):
            chk(f'{key} {x["name"]} {a}', x[a], r_[b], d)
it = rd('interactions.csv').head(8)
for x, (_, r_) in zip(R['interactions'], it.iterrows()):
    if x['set'] != json.loads(r_['groups']):
        bad.append(f'interaction set {x["set"]} vs {r_["groups"]}')
    chk(f'interaction {x["set"]}', x['abs'], r_['mean_abs_pts'], 3)

# ---------------------------------------------------------------- C2
bp = rd('by_pitch_type.csv').set_index('pitch_type')
for x in R['pitchTypes']:
    r_ = bp.loc[x['pt']]
    for a, b, d in (('n', 'n', 0), ('stuff', 'stuff', 1), ('lgbm', 'lgbm', 1), ('w', 'whiff_path', 1), ('c', 'contact_path', 1), ('whiff', 'whiff%', 3),
                    ('foul', 'foul_sw', 3), ('xc', 'xc', 3), ('gb', 'gb', 3), ('rvSw', 'rv_sw', 2), ('bias', 'bias_in_grade_pts', 2)):
        chk(f'pt {x["pt"]} {a}', x[a], r_[b], d)
for p, v in R['targetCheck'].items():
    chk(f'target {p} pred', v['pred'], bp.loc[p, 'pred_t'], 4)
    chk(f'target {p} real', v['real'], bp.loc[p, 'y_real'], 4)
sr = rd('swing_rv_decomposition_2026.csv').set_index(['pitch_type', 'cls'])
for p, v in R['swingRV'].items():
    for c in ('whiff', 'foul', 'bip'):
        chk(f'swingRV {p} {c}', v[c], sr.loc[(p, c), 'rv_per100sw'], 2)
        chk(f'swingRV {p} share {c}', v['share'][c], sr.loc[(p, c), 'share'], 3)
sw = S['sinker_within']
W = R['sinkerWithin']
chk('sinker groups', W['groups'], sw['groups'], 0)
chk_ci('sinker cXc', W['cXc'], (sw['contact_path~xc'], *sw['ci_contact_path~xc']), 3)
chk_ci('sinker muXc', W['muXc'], (sw['mu~xc'], *sw['ci_mu~xc']), 3)
chk_ci('sinker cGb', W['cGb'], (sw['contact_path~gb'], *sw['ci_contact_path~gb']), 3)
chk('sinker stuffXc', W['stuffXc'], sw['stuff~xc'], 3)
sb = rd('sinkers_best_contact_2026.csv')
for x, (_, r_) in zip(R['sinkersBest'], sb.iterrows()):
    if x['id'] != r_['pitcher']:
        bad.append(f'sinker order {x["name"]} vs {r_["name"]}')
    for a, b, d in (('n', 'n', 0), ('stuff', 'stuff', 1), ('stuffPct', 'stuff_pct', 2), ('c', 'contact_path', 2), ('muPct', 'mu_pct', 2),
                    ('whiff', 'whiff%', 3), ('xc', 'xc', 3), ('gb', 'gb', 3), ('bip', 'nxc', 0)):
        chk(f'sinker {x["name"]} {a}', x[a], r_[b], d)

# ---------------------------------------------------------------- C3
cs = S['counterexample_summary']
C = R['counter']
chk('counter groups', C['groups'], cs['groups'], 0)
chk('counter noise', C['noiseShare'], cs['noise_share_of_resid_var'], 2)
chk('counter locR2', C['locationR2'], cs['location_R2_of_resid'], 3)
chk('counter shareZ', C['shareZ'], cs['share_|z|>1.96'], 3)
chk('counter rhoHitXc', C['rhoHitXc'], cs['within_rho_hit_value_bip~xc'], 3)
ce = rd('counterexamples_2026.csv').set_index(['pitcher', 'pitch_type'])
for x in C['rows']:
    r_ = ce.loc[(x['id'], x['pt'])]
    for a, b, d in (('c', 'contact_path', 2), ('bip', 'nxc', 0), ('xc', 'xc', 3), ('lo', 'xc_lo', 3), ('hi', 'xc_hi', 3), ('exp', 'xc_exp', 3),
                    ('z', 'z', 2), ('xc25', 'xc_2025', 3), ('bip25', 'nxc_2025', 0)):
        chk(f'counter {x["name"]} {a}', x[a], r_[b], d)
bb = ce.loc[(676440, 'SI')]
chk('bibee ev', C['bibee']['ev'], bb['ev'], 1)
chk('bibee la', C['bibee']['la'], bb['la'], 1)
chk('within mu~contact_path (text −.99)', -0.99, cs['within_rho_mu_b~contact_path'], 2)

# ---------------------------------------------------------------- T
se = S['sensitivity']
T = R['sensitivity']
for a, b, d in (('meanDelta', 'mean_delta_grade', 2), ('sdDelta', 'sd_delta_grade', 2), ('r', 'r_grade', 3), ('rhoGroup300', 'rho_group_grade_orig_vs_conv_300', 4),
                ('maxGroupDelta', 'max_abs_group_delta_300', 2), ('wasteChanged', 'waste_changed', 0)):
    chk(f'sens {a}', T[a], se[b], d)
chk('sens rhoWhiff orig', T['rhoWhiff'][0], se['rho_whiff_orig'], 3)
chk('sens rhoWhiff conv', T['rhoWhiff'][1], se['rho_whiff_conv'], 3)
chk('sens rhoXc orig', T['rhoXc'][0], se['rho_xwobacon_orig'], 3)
chk('sens rhoXc conv', T['rhoXc'][1], se['rho_xwobacon_conv'], 3)
for p, v in T['byType'].items():
    chk(f'sens type {p}', v, se['by_pitch_type_mean_delta'][p], 2)
chk('model ckpt', 1, 1 if R['model']['ckpt'] == S['chin_model'] else 0, 0)

# ---------------------------------------------------------------- 외부 기준 (experiments/sabr_benchmark_fg.py)
BS = json.load(open(f'{OUT}/benchmark_fg_summary.json', encoding='utf-8'))
BM = R['benchmark']
chk('bench groups', BM['groups'], BS['groups_matched'], 0)
chk('bench pitchers', BM['pitchers'], BS['pitchers_matched'], 0)
chk('bench match', BM['matchShare'], BS['match_share'], 3)
chk('bench ipR', BM['ipR'], BS['r_fg_ip_vs_our_pitches'], 3)
bt_ = rd('benchmark_fg_2026.csv')
SCN = {'stuffPlus': 'Stuff+ (FanGraphs)', 'bot': 'PitchingBot Stuff (FanGraphs)', 'lgbm': 'LightGBM (ours)', 'chin': 'CHIN grade',
       'w': 'CHIN whiff path', 'c': 'CHIN contact path'}
OCN = ['whiff%', 'xwOBAcon', 'RV/100']
g_ = lambda kind, scope, score, oc: bt_[(bt_['kind'] == kind) & (bt_['scope'] == scope) & (bt_['score'] == score) & (bt_['outcome'].fillna('') == oc)].iloc[0]
for k, lab in SCN.items():
    for j, oc in enumerate(OCN):
        r_ = g_('rho', 'within_pitch_type', lab, oc)
        chk_ci(f'bench within {k} {oc}', BM['within'][k][j], (r_['value'], r_['lo'], r_['hi']), 3)
for k in ('stuffPlus', 'bot', 'lgbm', 'chin'):
    chk(f'bench pooled whiff {k}', BM['pooledWhiff'][k], g_('rho', 'pooled', SCN[k], 'whiff%')['value'], 3)
for k, lab in (('stuffPlus', 'Stuff+'), ('bot', 'PitchingBot Stuff')):
    for j, oc in enumerate(OCN):
        r_ = g_('delta', 'within_pitch_type', f'CHIN grade − {lab}', oc)
        chk_ci(f'bench delta {k} {oc}', BM['deltaWithin'][k][j], (r_['value'], r_['lo'], r_['hi']), 3)
for k, a in (('chinStuffPlus', 'CHIN grade ~ Stuff+'), ('chinBot', 'CHIN grade ~ PitchingBot Stuff'), ('stuffPlusBot', 'Stuff+ ~ PitchingBot Stuff')):
    chk(f'bench agree {k}', BM['agree'][k], g_('agreement', 'within_pitch_type', a, '')['value'], 3)
bp_ = rd('benchmark_fg_partial_2026.csv')
bb_ = rd('benchmark_fg_bins_2026.csv')
for k, z in (('stuffPlus', 'stuff_plus'), ('bot', 'botstf')):
    for kk, x, y in (('wWhiff', 'whiff_path', 'whiff%'), ('cXc', 'contact_path', 'xc')):
        r_ = bp_[(bp_['fixed'] == z) & (bp_['path'] == x) & (bp_['outcome'] == y)].iloc[0]
        chk_ci(f'bench partial {k} {kk}', BM['partial'][k][kk], (r_['partial_rho_within'], r_['lo'], r_['hi']), 3)
    for kk, x, y in (('whiff', 'whiff_path', 'whiff%'), ('xc', 'contact_path', 'xc')):
        r_ = bb_[(bb_['fixed'] == z) & (bb_['split_by'] == x) & (bb_['outcome'] == y)].iloc[0]
        chk_ci(f'bench bins {k} {kk}', BM['bins'][k][kk], (r_['diff_top_minus_bottom_half'], r_['lo'], r_['hi']), 4)
# v2.1 : 헤드 행
for k, lab in (('pi', 'CHIN whiff head (pi)'), ('mu', 'CHIN contact head (mu)')):
    for j, oc in enumerate(OCN):
        r_ = g_('rho', 'within_pitch_type', lab, oc)
        chk_ci(f'bench within {k} {oc}', BM['within'][k][j], (r_['value'], r_['lo'], r_['hi']), 3)
# v2.1 : 구종 간 위치 (benchmark_fg_by_type_2026.csv)
by_ = rd('benchmark_fg_by_type_2026.csv')
BK = {'chin': 'stuff', 'lgbm': 'lgbm', 'sp': 'stuff_plus', 'bot': 'botstf', 'whiff': 'whiff%', 'xc': 'xc', 'rv': 'rv'}
chk('byType n', len(BM['byType']), by_['pt'].nunique(), 0)
for row in BM['byType']:
    t_ = by_[by_['pt'] == row['pt']].set_index('score')
    chk(f"byType {row['pt']} groups", row['groups'], t_['groups'].iloc[0], 0)
    for k, c in BK.items():
        chk_ci(f"byType {row['pt']} {k}", row[k], (t_.loc[c, 'mean_pct'], t_.loc[c, 'lo'], t_.loc[c, 'hi']), 4)
# v2.1 : Stuff+ 가 같은 쌍 (summary.json pairs, benchmark_fg_pairs_2026.csv)
PS, PP = BS['pairs'], BM['pairs']
chk('pairs n', PP['n'], PS['pairs'], 0)
chk('pairs pitches', PP['pitches'], PS['pitches_in_pairs'], 0)
chk('pairs whiff', PP['whiff'], PS['whiff_leaning_higher_whiff'], 3)
chk('pairs xc', PP['xc'], PS['contact_leaning_lower_xc'], 3)
chk('pairs big n', PP['big']['n'], PS['big_dR10']['pairs'], 0)
chk('pairs big whiff', PP['big']['whiff'], PS['big_dR10']['whiff'] * PS['big_dR10']['pairs'], 0)
chk('pairs big xc', PP['big']['xc'], PS['big_dR10']['xc'] * PS['big_dR10']['pairs'], 0)
po_ = rd('benchmark_fg_pairs_2026.csv')
for i, row in enumerate(PP['rows'], 1):
    for side, key_ in (('whiff-leaning', 'w'), ('contact-leaning', 'c')):
        t_ = po_[(po_['pair'] == i) & (po_['side'] == side)].iloc[0]
        x_ = row[key_]
        if x_['name'] != t_['name'] or row['pt'] != t_['pt']:
            bad.append(f'pairs {i} {side} name/pt: {x_["name"]} {row["pt"]} vs {t_["name"]} {t_["pt"]}')
        chk(f'pairs {i} dR', row['dR'], t_['dR'], 1)
        for k, c, d in (('sp', 'stuff_plus', 0), ('bot', 'botstf', 0), ('stuff', 'stuff', 1), ('w', 'whiff_path', 1), ('c', 'contact_path', 1),
                        ('whiff', 'whiff%', 4), ('xc', 'xc', 3), ('bip', 'nxc', 0)):
            chk(f'pairs {i} {side} {k}', x_[k], t_[c], d)
# 글의 서술이 수치와 맞는지 : 세 쌍 모두 whiff 쪽 whiff% 가 높음, xc 예외는 정확히 하나 = 커브 Arrighetti/Cameron
if not all(r_['w']['whiff'] > r_['c']['whiff'] for r_ in PP['rows']):
    bad.append('pairs text: not all whiff-leaning higher whiff%')
ex_ = [r_ for r_ in PP['rows'] if r_['c']['xc'] >= r_['w']['xc']]
if len(ex_) != 1 or ex_[0]['pt'] != 'CU' or ex_[0]['w']['name'] != 'Spencer Arrighetti' or ex_[0]['c']['name'] != 'Noah Cameron':
    bad.append(f'pairs text: xc exception mismatch {ex_}')
n_ok += 2
# v2.1 : 사례의 외부 점수 (summary.json cases)
for k, nm in (('meyer', 'Max Meyer SL'), ('bassitt', 'Chris Bassitt CU'), ('liberatore', 'Matthew Liberatore CU'), ('bibee', 'Tanner Bibee SI')):
    t_, x_ = BS['cases'][nm], BM['cases'][k]
    chk(f'case {k} sp', x_['sp'], t_['stuff_plus'], 0)
    chk(f'case {k} bot', x_['bot'], t_['botstf'], 0)
    chk(f'case {k} chin', x_['chin'], t_['chin'], 1)
    for a, b in (('spPct', 'stuff_plus_pct_in_type'), ('botPct', 'botstf_pct_in_type'), ('chinPct', 'chin_pct_in_type')):
        chk(f'case {k} {a}', x_[a], t_[b], 4)
    if x_['merged'] != (t_['parts'] > 1):
        bad.append(f'case {k} merged flag')
C_ = BM['cases']
if not (C_['bassitt']['spPct'] > C_['meyer']['spPct'] and C_['meyer']['botPct'] > C_['bassitt']['botPct']):
    bad.append('case text: Stuff+ / PitchingBot order is not reversed')
n_ok += 1

# ---------------------------------------------------------------- 산점도
cpaths = json.load(open(f'{OUT}/chart_paths.json', encoding='utf-8'))
chk('paths n', len(R['paths']), len(cpaths), 0)
chk('paths n = g300', len(R['paths']), S['groups_2026_300'], 0)

print(f'OK {n_ok} / 틀림 {len(bad)}')
for b in bad:
    print('  ✗', b)
sys.exit(1 if bad else 0)
