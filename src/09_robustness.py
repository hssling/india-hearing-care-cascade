"""Robustness checks requested by the independent review (2026-12-13).
A nested cascade (aid among diagnosed); B within-state wealth ranking HI; C state Spearman (need vs dx);
D GBD-bound sensitivity (age-weighted; sum of severity bounds = perfectly correlated uncertainty, i.e. conservative);
E sampling-noise share of between-state variance; F dx vs treated/dx across states.  Usage: python 09_robustness.py [B]"""
import os
import runpy, io, contextlib, sys, json, numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import spearmanr
P = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
B = int(sys.argv[1]) if len(sys.argv) > 1 else 0
sys.argv = ["x", "0"]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(P + "src/04_cascade_equity.py")
d, NEED, CTRL, wrank, conc = ns["d"], ns["NEED"], ns["CTRL"], ns["wrank"], ns["conc"]
g, MOD = ns["g"], ns["MOD"]
out = {}
w = d.indiaindividualweight.values
# A nested cascade
d["aid_dx"] = d.aid * d.dx
u = pd.crosstab(d.aid, d.dx); out["aid_users_unweighted"] = dict(total=int(d.aid.sum()), diagnosed=int(d.aid_dx.sum()), undiagnosed=int((d.aid * (1 - d.dx)).sum()))
out["aid_users_share_undiagnosed_weighted"] = float(1 - np.average(d.aid_dx, weights=w) / np.average(d.aid, weights=w))
need = np.average(d.need, weights=w)
def nat(s):
    ww = s.indiaindividualweight.values; nd = np.average(s.need, weights=ww)
    return dict(aid_need=np.average(s.aid, weights=ww) / nd, aiddx_need=np.average(s.aid_dx, weights=ww) / nd,
                aid_among_dx=np.average(s.aid_dx, weights=ww) / np.average(s.dx, weights=ww), aiddx_pct=np.average(s.aid_dx, weights=ww))
out["nested_point"] = nat(d)
# B within-state ranking
def hi_within(df):
    ww = df.indiaindividualweight.values; mp = df.mpce_amount.fillna(df.mpce_amount.median()).values
    r = np.empty(len(df))
    for s in np.unique(df.stateid.values):
        m = df.stateid.values == s; r[m] = wrank(mp[m], ww[m])
    X = sm.add_constant(df[NEED + CTRL].values); res = {}
    for y in ["dx", "aid", "aid_dx"]:
        mdl = sm.WLS(df[y].values, X, weights=ww).fit(); Xb = X.copy(); k0 = 1 + len(NEED)
        Xb[:, k0:] = np.average(X[:, k0:], axis=0, weights=ww); yh = Xb @ mdl.params
        ca, mu = conc(df[y].values, r, ww); cn, _ = conc(yh, r, ww); res[y] = dict(CI=ca, CI_need=cn, HI=ca - cn)
    return res
def hi_national(df):
    ww = df.indiaindividualweight.values; r = wrank(df.mpce_amount.fillna(df.mpce_amount.median()).values, ww)
    X = sm.add_constant(df[NEED + CTRL].values); mdl = sm.WLS(df.aid_dx.values, X, weights=ww).fit(); Xb = X.copy(); k0 = 1 + len(NEED)
    Xb[:, k0:] = np.average(X[:, k0:], axis=0, weights=ww); yh = Xb @ mdl.params
    ca, mu = conc(df.aid_dx.values, r, ww); cn, _ = conc(yh, r, ww); return dict(CI=ca, CI_need=cn, HI=ca - cn)
out["hi_within_state"] = hi_within(d); out["hi_national_aid_dx"] = hi_national(d)
# C state Spearman with Table-1 need
C = pd.read_csv(P + "outputs/cascade_state.csv"); C = C[C.state != "India"]
rho, p = spearmanr(C.need_mod_pct, C.dx_pct); out["spearman_need_dx_states"] = dict(rho=float(rho), p=float(p), n=int(len(C)))
rho2, p2 = spearmanr(C.dx_pct, C.treat_over_dx); out["spearman_dx_vs_treat_over_dx"] = dict(rho=float(rho2), p=float(p2), n=int(len(C)))
# D GBD bounds, age-weighted per respondent
for b in ["lower", "upper"]:
    gb = g[g.rei_name.isin(MOD)].groupby(["location_name", "age_name"])[b].sum() / 1e5
    nb = np.array([gb.get((l, a), np.nan) for l, a in zip(d.gloc, d.ag)])
    nbw = np.average(nb, weights=w); out[f"need_{b}"] = float(nbw); out[f"aid_need_at_{b}"] = float(np.average(d.aid, weights=w) / nbw)
    out[f"aiddx_need_at_{b}"] = float(np.average(d.aid_dx, weights=w) / nbw)
# E sampling-noise share (Kish effective n) of between-state variance in dx
rows = []
for s, x in d.groupby("state"):
    ws = x.stateindividualweight.values; p_ = np.average(x.dx, weights=ws); neff = ws.sum() ** 2 / (ws ** 2).sum()
    rows.append((p_, p_ * (1 - p_) / neff))
R = np.array(rows); out["sampling_var_share_dx"] = float(R[:, 1].mean() / R[:, 0].var(ddof=1))
# bootstrap for nested cascade + within-state HI
if B:
    grp = {}
    for i, (s, c_) in enumerate(zip(d.stateid.values, d.ssuid.values)): grp.setdefault(s, {}).setdefault(c_, []).append(i)
    grp = {s: [np.array(v) for v in cl.values()] for s, cl in grp.items()}
    rng = np.random.default_rng(99); bs = []
    for _ in range(B):
        idx = np.concatenate([lst[k] for s, lst in grp.items() for k in rng.integers(0, len(lst), len(lst))])
        x = d.iloc[idx].reset_index(drop=True); h = hi_within(x); hn = hi_national(x); n_ = nat(x)
        bs.append({**{f"{k}": v for k, v in n_.items()}, **{f"HIw_{y}": h[y]["HI"] for y in h}, "HIn_aid_dx": hn["HI"]})
    out["bootstrap_ci"] = {k: [float(np.percentile([b[k] for b in bs], 2.5)), float(np.percentile([b[k] for b in bs], 97.5))] for k in bs[0]}
json.dump(out, open(P + f"outputs/robustness_B{B}.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
