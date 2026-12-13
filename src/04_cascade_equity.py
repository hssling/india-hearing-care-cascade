"""Need-adjusted hearing-care cascade, wealth-related horizontal inequity, and decomposition of state differences.
LASI Wave 1 (2017-19), adults aged 45+, linked to GBD 2023 (2019) state x age-specific hearing-loss prevalence.

Need (expected moderate-or-worse hearing loss) for each respondent = GBD rate for their state and 5-year age group.
Cascade steps (all survey-weighted, state weights within states, India weights nationally):
  need -> ever diagnosed (ht021) -> treated (ht023 among diagnosed) -> hearing aid (ht415; asked of supportive-aid users, others = non-user).
Horizontal inequity (Wagstaff/van Doorslaer indirect standardisation): HI = CI(actual) - CI(need-expected), ranked by per-capita
consumption (mpce_amount); Erreygers-corrected index E = 4 * mean * CI for binary outcomes. Need variables: age group x sex, GBD need.
Non-need controls: log MPCE, schooling, caste, rural, insurance, state.
Decomposition: share of between-state variance in diagnosis explained by population composition (direct standardisation).
Usage: python 04_cascade_equity.py [B]   (cluster bootstrap replicates for HI; default 0)
"""
import os
import sys, re, json, warnings
import numpy as np, pandas as pd, pyreadstat
import statsmodels.api as sm
warnings.filterwarnings("ignore")
P = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
IND = os.environ.get("LASI_SAV", "data_raw/3_LASI_W1_Individual_v4.sav")
B = int(sys.argv[1]) if len(sys.argv) > 1 else 0
RNG = np.random.default_rng(20261213)

# ---------- GBD need by state x age group ----------
g = pd.read_csv(P + "data_gbd/IHME-GBD_2023_DATA-60935b67-1.csv")
g = g[(g.measure_name == "Prevalence") & (g.metric_name == "Rate") & (g.year == 2019)]
MOD = ['Moderate hearing loss', 'Moderately severe hearing loss', 'Severe hearing loss', 'Profound hearing loss', 'Complete hearing loss']
SEV = ['Severe hearing loss', 'Profound hearing loss', 'Complete hearing loss']
gm = g[g.rei_name.isin(MOD)].groupby(['location_name', 'age_name']).val.sum() / 1e5
gs = g[g.rei_name.isin(SEV)].groupby(['location_name', 'age_name']).val.sum() / 1e5
norm = lambda s: re.sub(r"[^a-z]", "", str(s).lower().replace("&", "and"))
UT = {'chandigarh', 'puducherry', 'andamanandnicobar', 'damananddiu', 'dadraandnagarhaveli', 'lakshadweep'}
gkey = {norm(k): k for k in g.location_name.unique()}


def gbd_loc(lasi_state):
    k = norm(lasi_state)
    if k in UT: return gkey['otherunionterritories']
    k = {'chhatisgarh': 'chhattisgarh', 'jammuandkashmir': 'jammuandkashmirandladakh'}.get(k, k)
    return gkey[k]


def age_group(a):
    if a >= 95: return "95+ years"
    lo = int(a // 5 * 5); return f"{lo}-{lo + 4} years"


# ---------- LASI ----------
c = ['dm005', 'dm003', 'dm006', 'dm008', 'dm013', 'stateid', 'residence', 'mpce_amount', 'stateindividualweight', 'indiaindividualweight',
     'ssuid', 'hc102', 'ht021', 'ht023', 'ht414', 'ht415']
d, _ = pyreadstat.read_sav(IND, usecols=c)
_, mm = pyreadstat.read_sav(IND, metadataonly=True)
slab = mm.value_labels.get(mm.variable_to_label.get('stateid'), {})
n0 = len(d)
d = d[(d.dm005 >= 45) & d.ht021.isin([1, 2])].copy()
print(f"LASI rows {n0}; aged 45+ with a hearing-diagnosis answer {len(d)}")
d['state'] = d.stateid.map(lambda s: str(slab.get(s, s)).split(' ', 1)[-1])
d['gloc'] = d.state.map(gbd_loc)
d['ag'] = d.dm005.map(age_group)
d['need'] = [gm.get((l, a), np.nan) for l, a in zip(d.gloc, d.ag)]
d['need_sev'] = [gs.get((l, a), np.nan) for l, a in zip(d.gloc, d.ag)]
assert d.need.notna().all(), "unmatched GBD need"
d['dx'] = (d.ht021 == 1).astype(float)
d['treat'] = np.where(d.ht023 == 1, 1.0, 0.0)            # treated AND diagnosed (ht023 asked only of diagnosed)
d['aid'] = (d.ht415 == 1).astype(float)                  # hearing-aid user (asked of supportive-aid users)
d['fem'] = (d.dm003 == 2).astype(float); d['rural'] = (d.residence == 1).astype(float)
d['school'] = (d.dm006 == 1).astype(float)
d['edu'] = d.dm008.fillna(0).where(d.dm006 != 2, 0)
d['lmpce'] = np.log(d.mpce_amount.clip(lower=100))
d['ins'] = (d.hc102 == 1).astype(float)
d['caste'] = d.dm013.fillna(9)
missing_mpce = d.mpce_amount.isna().sum()
d['lmpce'] = d.lmpce.fillna(d.lmpce.median())
print(f"missing MPCE imputed with median: {missing_mpce}")

# ---------- 1. state cascade ----------
def cascade(s, w):
    W = s[w]
    need = np.average(s.need, weights=W); dx = np.average(s.dx, weights=W)
    tr = np.average(s.treat, weights=W); aid = np.average(s.aid, weights=W)
    return dict(n=len(s), need_mod_pct=100 * need, need_sev_pct=100 * np.average(s.need_sev, weights=W), dx_pct=100 * dx,
                treat_pct=100 * tr, aid_pct=100 * aid, dx_over_need=dx / need, treat_over_dx=tr / dx if dx else np.nan,
                aid_over_dx=aid / dx if dx else np.nan, aid_over_need=aid / need, n_dx=int(s.dx.sum()), n_aid=int(s.aid.sum()))


rows = [dict(state=st, **cascade(s, 'stateindividualweight')) for st, s in d.groupby('state')]
rows.append(dict(state='India', **cascade(d, 'indiaindividualweight')))
C = pd.DataFrame(rows)
nf = pd.read_csv(P + "outputs/nfhs5_hearing_state.csv"); nf = nf[nf.age == '45+']
nf['key'] = nf.state.map(lambda s: norm(s).replace('nctof', '').replace('islands', ''))
C['key'] = C.state.map(lambda s: {'jammuandkashmir': 'jammuandkashmir', 'chhatisgarh': 'chhattisgarh'}.get(norm(s), norm(s)))
nf.loc[nf.key == 'dadraandnagarhavelianddamananddiu', 'key'] = 'damananddiu'
C = C.merge(nf[['key', 'pct']].rename(columns={'pct': 'nfhs5_disab_pct'}), on='key', how='left').drop(columns='key')
C.to_csv(P + "outputs/cascade_state.csv", index=False)
pd.set_option('display.width', 250)
print(C.sort_values('dx_over_need')[['state', 'n', 'need_mod_pct', 'need_sev_pct', 'dx_pct', 'dx_over_need', 'treat_over_dx', 'aid_over_dx', 'aid_over_need', 'nfhs5_disab_pct', 'n_aid']].round(3).to_string(index=False))

# ---------- 2. horizontal inequity by consumption ----------
NEED = ['need'] + [f'ag_{a}' for a in range(50, 100, 5)] + ['fem']
for a in range(50, 100, 5): d[f'ag_{a}'] = (d.dm005 >= a).astype(float)   # cumulative age steps
CTRL = ['lmpce', 'school', 'rural', 'ins'] + [f'c{int(k)}' for k in sorted(d.caste.unique())[1:]] + [f's{int(k)}' for k in sorted(d.stateid.unique())[1:]]
for k in sorted(d.caste.unique())[1:]: d[f'c{int(k)}'] = (d.caste == k).astype(float)
for k in sorted(d.stateid.unique())[1:]: d[f's{int(k)}'] = (d.stateid == k).astype(float)


def wrank(x, w):
    o = np.argsort(x, kind='mergesort'); cw = np.cumsum(w[o]) / w.sum(); r = np.empty_like(cw); r[o] = cw - w[o] / (2 * w.sum()); return r


def conc(y, r, w):
    mu = np.average(y, weights=w); return 2 * np.average((y - mu) * (r - np.average(r, weights=w)), weights=w) / mu, mu


def hi(df):
    w = df.indiaindividualweight.values; r = wrank(df.mpce_amount.fillna(df.mpce_amount.median()).values, w)
    X = sm.add_constant(df[NEED + CTRL].values); out = {}
    for y in ['dx', 'aid']:
        m = sm.WLS(df[y].values, X, weights=w).fit()
        Xbar = X.copy(); k0 = 1 + len(NEED)
        Xbar[:, k0:] = np.average(X[:, k0:], axis=0, weights=w)          # non-need set to their means
        yhat = Xbar @ m.params
        ci_a, mu = conc(df[y].values, r, w); ci_n, _ = conc(yhat, r, w)
        out[y] = dict(mean=mu, CI_actual=ci_a, CI_need=ci_n, HI=ci_a - ci_n, E_actual=4 * mu * ci_a, E_HI=4 * mu * (ci_a - ci_n),
                      quintile_actual=[float(np.average(df[y].values[(r > q / 5) & (r <= (q + 1) / 5)], weights=w[(r > q / 5) & (r <= (q + 1) / 5)])) for q in range(5)],
                      quintile_need=[float(np.average(yhat[(r > q / 5) & (r <= (q + 1) / 5)], weights=w[(r > q / 5) & (r <= (q + 1) / 5)])) for q in range(5)])
    return out


H = hi(d)
for y, v in H.items():
    print(f"{y}: mean {100*v['mean']:.2f}%  CI actual {v['CI_actual']:+.3f}  CI need-expected {v['CI_need']:+.3f}  HI {v['HI']:+.3f}  Erreygers HI {v['E_HI']:+.4f}")
    print("   by consumption quintile, actual %:", [round(100 * x, 2) for x in v['quintile_actual']], " need-expected %:", [round(100 * x, 2) for x in v['quintile_need']])
res = dict(hi=H)
if B:
    grp = {}
    for i, (s, c_) in enumerate(zip(d.stateid.values, d.ssuid.values)): grp.setdefault(s, {}).setdefault(c_, []).append(i)
    grp = {s: [np.array(v) for v in cl.values()] for s, cl in grp.items()}
    bs = []
    for b in range(B):
        idx = np.concatenate([lst[k] for s, lst in grp.items() for k in RNG.integers(0, len(lst), len(lst))])
        bs.append(hi(d.iloc[idx].reset_index(drop=True)))
    res['hi_ci'] = {y: {k: [float(np.percentile([b[y][k] for b in bs], 2.5)), float(np.percentile([b[y][k] for b in bs], 97.5))] for k in ['CI_actual', 'CI_need', 'HI', 'E_HI']} for y in ['dx', 'aid']}
    print("bootstrap 95% intervals:", json.dumps(res['hi_ci'], indent=None))

# ---------- 3. decomposition of state differences in diagnosis ----------
X = sm.add_constant(d[NEED + CTRL]).astype(float)
lg = sm.GLM(d.dx, X, family=sm.families.Binomial(), var_weights=d.indiaindividualweight / d.indiaindividualweight.mean()).fit()
sv = [c for c in CTRL if c.startswith('s')]
# composition-only prediction: own individuals, state effects zeroed -> what diagnosis would be with the national-average state effect
X0 = X.copy(); X0[sv] = 0
d['p_comp'] = lg.predict(X0)
# system-only: national composition, own state effect
rows = []
for st, s in d.groupby('state'):
    Xs = X.copy(); Xs[sv] = 0
    for col in sv:
        if s[col].iloc[0] == 1: Xs[col] = 1
    rows.append(dict(state=st, obs=np.average(s.dx, weights=s.stateindividualweight), comp=np.average(s.p_comp, weights=s.stateindividualweight),
                     system=np.average(lg.predict(Xs), weights=d.indiaindividualweight)))
D = pd.DataFrame(rows); D[['obs','comp','system']] = D[['obs','comp','system']].astype(float)
v_obs, v_comp, v_sys = D.obs.var(), D.comp.var(), D.system.var()
print(f"between-state variance of diagnosis: observed {v_obs:.5f}; composition-only {v_comp:.5f} ({100*v_comp/v_obs:.0f}%); state-system-only {v_sys:.5f} ({100*v_sys/v_obs:.0f}%)")
i0, i1 = D.system.values.argmin(), D.system.values.argmax()
print(f"state-system effect (diagnosis at national composition): min {100*D.system.iloc[i0]:.1f}% ({D.state.iloc[i0]}) max {100*D.system.iloc[i1]:.1f}% ({D.state.iloc[i1]})")
for k in ['lmpce', 'school', 'rural', 'ins', 'need', 'fem']:
    print(f"   logit coef {k:6s} {lg.params[k]:+.3f} (se {lg.bse[k]:.3f})  OR {np.exp(lg.params[k]):.2f}")
D.to_csv(P + "outputs/decomposition_state.csv", index=False)
res.update(dict(var_share_composition=float(v_comp / v_obs), var_share_system=float(v_sys / v_obs), n=int(len(d)),
                coefs={k: [float(lg.params[k]), float(lg.bse[k])] for k in ['lmpce', 'school', 'rural', 'ins', 'need', 'fem']}))
json.dump(res, open(P + f"outputs/cascade_equity_B{B}.json", "w"), indent=1, default=float)
