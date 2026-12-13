"""Cluster-bootstrap (strata = state, clusters = ssuid, B = 500) 95% intervals for the national cascade, age 45+.
Reuses the sample and definitions of 04_cascade_equity.py (imports its data step)."""
import os
import numpy as np, pandas as pd, json, runpy, sys, io, contextlib
P = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
sys.argv = ["x", "0"]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(P + "src/04_cascade_equity.py")
d = ns["d"]; RNG = np.random.default_rng(7)
POP45 = 395.091e6
def stats(s):
    w = s.indiaindividualweight.values
    need = np.average(s.need, weights=w); dx = np.average(s.dx, weights=w); aid = np.average(s.aid, weights=w); tr = np.average(s.treat, weights=w)
    return dict(need=need, dx=dx, treat=tr, aid=aid, dx_need=dx / need, aid_need=aid / need, aid_dx_any=aid / dx, need_n=need * POP45, aid_n=aid * POP45)
grp = {}
for i, (st, c) in enumerate(zip(d.stateid.values, d.ssuid.values)): grp.setdefault(st, {}).setdefault(c, []).append(i)
grp = {s: [np.array(v) for v in cl.values()] for s, cl in grp.items()}
pt = stats(d); bs = []
for b in range(500):
    idx = np.concatenate([lst[k] for s, lst in grp.items() for k in RNG.integers(0, len(lst), len(lst))])
    bs.append(stats(d.iloc[idx]))
out = {k: [pt[k], float(np.percentile([b[k] for b in bs], 2.5)), float(np.percentile([b[k] for b in bs], 97.5))] for k in pt}
for k, v in out.items(): print(f"{k:10s} {v[0]:.4f} ({v[1]:.4f}-{v[2]:.4f})")
json.dump(out, open(P + "outputs/national_cascade_ci.json", "w"), indent=1)
