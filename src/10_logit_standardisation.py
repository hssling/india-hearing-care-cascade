"""Sensitivity: indirect standardisation with a weighted logistic model (instead of WLS), national ranking."""
import os
import runpy, io, contextlib, sys, json, numpy as np, statsmodels.api as sm
P = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
sys.argv = ["x", "0"]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(P + "src/04_cascade_equity.py")
d, NEED, CTRL, wrank, conc = ns["d"], ns["NEED"], ns["CTRL"], ns["wrank"], ns["conc"]
w = d.indiaindividualweight.values; r = wrank(d.mpce_amount.fillna(d.mpce_amount.median()).values, w)
X = sm.add_constant(d[NEED + CTRL].astype(float)); out = {}
for y in ["dx", "aid"]:
    m = sm.GLM(d[y].values, X, family=sm.families.Binomial(), var_weights=w / w.mean()).fit()
    Xb = X.copy(); k0 = 1 + len(NEED); cols = X.columns[k0:]
    Xb[cols] = np.average(X[cols].values, axis=0, weights=w)
    yh = m.predict(Xb).values; yh = yh * np.average(d[y], weights=w) / np.average(yh, weights=w)   # rescale to observed mean
    ca, mu = conc(d[y].values, r, w); cn, _ = conc(yh, r, w); out[y] = dict(CI=ca, CI_need=cn, HI=ca - cn)
json.dump(out, open(P + "outputs/logit_standardisation.json", "w"), indent=1); print(json.dumps(out, indent=1))
