import os
import json, pandas as pd
P = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
C = pd.read_csv(P + "outputs/cascade_state.csv")
C = pd.concat([C[C.state == "India"], C[C.state != "India"].sort_values("dx_over_need")])
L = ["**Table 1. Hearing-care cascade by state, adults aged ≥ 45 years (LASI wave 1, 2017–2019; GBD 2023 estimates for 2019; NFHS-5 2019–2021)**", "",
     "| State | n | Need, moderate+ (%) | Need, severe+ (%) | Diagnosed (%) | Diagnosed / need | Treated / diagnosed | Hearing aid (%) | Hearing aid / need (%) | Aid users (n) | NFHS-5 hearing disability (%) |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for _, r in C.iterrows():
    r = r.copy(); r["state"] = {"Chhatisgarh": "Chhattisgarh"}.get(r.state, r.state)
    nf = "–" if pd.isna(r.nfhs5_disab_pct) else f"{r.nfhs5_disab_pct:.2f}"
    L.append(f"| {r.state} | {int(r.n):,} | {r.need_mod_pct:.1f} | {r.need_sev_pct:.1f} | {r.dx_pct:.1f} | {r.dx_over_need:.2f} | {r.treat_over_dx:.2f} | {r.aid_pct:.2f} | {100*r.aid_over_need:.1f} | {int(r.n_aid)} | {nf} |")
L += ["", "Need = GBD moderate-or-worse (severe-or-worse) prevalence for each respondent's state and 5-year age group, survey-weighted. LASI union territories other than Delhi use GBD 'Other Union Territories'. Diagnosed = ever diagnosed with a hearing or ear-related problem. Treated/diagnosed = treated among the diagnosed. NFHS-5 Dadra and Nagar Haveli is merged with Daman and Diu in NFHS-5 (shown against Daman and Diu).", ""]
J = json.load(open(P + "outputs/cascade_equity_B200.json"))
L += ["**Table 2. Wealth-related inequality and horizontal inequity in hearing diagnosis and hearing-aid use, adults aged ≥ 45 years**", "",
      "| Outcome | Mean (%) | Poorest → richest quintile, actual (%) | Poorest → richest, need-expected (%) | CI actual (95% CI) | CI need-expected (95% CI) | HI (95% CI) | Erreygers HI (95% CI) |", "|---|---|---|---|---|---|---|---|"]
for k, lab in (("dx", "Ever diagnosed"), ("aid", "Hearing aid")):
    h, c = J["hi"][k], J["hi_ci"][k]
    f = lambda v, ci, n=3: f"{v:.{n}f} ({ci[0]:.{n}f} to {ci[1]:.{n}f})"
    L.append(f"| {lab} | {100*h['mean']:.2f} | {' / '.join(f'{100*x:.2f}' for x in h['quintile_actual'])} | {' / '.join(f'{100*x:.2f}' for x in h['quintile_need'])} | {f(h['CI_actual'], c['CI_actual'])} | {f(h['CI_need'], c['CI_need'])} | {f(h['HI'], c['HI'])} | {f(h['E_HI'], c['E_HI'], 4)} |")
L += ["", "CI = concentration index by monthly per-capita consumption; HI = horizontal-inequity index (CI actual minus CI need-expected); positive = pro-rich. Need variables: GBD need, age, sex; non-need: log consumption, schooling, rural residence, health insurance, caste, state. 95% CIs from 200 cluster-bootstrap replicates."]
open(P + "results/TABLES_v0.1_2026-12-13.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("tables written")
