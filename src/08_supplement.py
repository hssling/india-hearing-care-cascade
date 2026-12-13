"""Supplementary Tables S1 (state cascade) and S2 (logit ORs + composition/state components)."""
import os
import json, numpy as np, pandas as pd
P = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
T = open(P + "results/TABLES_v0.1_2026-12-13.md", encoding="utf-8").read()
s1 = T.split("**Table 2.")[0].replace("**Table 1.", "**Table S1.")
J = json.load(open(P + "outputs/cascade_equity_B200.json"))
D = pd.read_csv(P + "outputs/decomposition_state.csv").sort_values("obs")
lab = dict(lmpce="Log monthly per-capita consumption (per log unit)", school="Ever attended school", rural="Rural residence",
           ins="Covered by health insurance", fem="Female")
L = [s1.rstrip(), "", "**Table S2. Weighted logistic model of ever-diagnosed hearing or ear problem, adults aged ≥ 45 years (n = %s), and state components**" % f"{J['n']:,}", "",
     "| Variable | Odds ratio (95% CI) |", "|---|---|"]
for k, t in lab.items():
    b, se = J["coefs"][k]; L.append(f"| {t} | {np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}–{np.exp(b+1.96*se):.2f}) |")
L += ["", "Model also includes GBD need, five-year age group, caste and state indicators. The GBD need coefficient is not interpreted: need varies almost entirely with age and state, which are in the model. CIs are model-based (survey weights, not design-based).", "",
      "| State | Observed diagnosis (%) | Composition component (%) | State component (%) |", "|---|---|---|---|"]
for _, r in D.iterrows(): L.append(f"| {r.state} | {100*r.obs:.1f} | {100*r.comp:.1f} | {100*r.system:.1f} |")
L += ["", f"Composition component = mean predicted probability for the state's own respondents with the state effect set to the national reference. State component = mean predicted probability for the national sample with that state's effect. Share of between-state variance in observed diagnosis reproduced by composition: {100*J['var_share_composition']:.0f}%; by the state component: {100*J['var_share_system']:.0f}% (not additive)."]
open(P + "results/SUPPLEMENT_v0.2_IJA_2026-12-13.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("ok")
