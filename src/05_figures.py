import os
import json, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
C = pd.read_csv(P + "outputs/cascade_state.csv"); I = C[C.state == "India"].iloc[0]
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
# Figure 1: national cascade (nested steps + any reported hearing-aid use)
R = json.load(open(P + "outputs/robustness_B0.json"))
fig, ax = plt.subplots(figsize=(6.6, 3.5), dpi=300)
lab = ["Need:\nmoderate-or-worse\nhearing loss (GBD)", "Diagnosed\nhearing or ear\nproblem", "Treated for\near problem", "Hearing aid,\namong the\ndiagnosed", "Any reported\nhearing-aid use"]
val = [I.need_mod_pct, I.dx_pct, I.treat_pct, 100 * R["nested_point"]["aiddx_pct"], I.aid_pct]
b = ax.bar(lab, val, color=["#7a7a7a", "#3b6ea5", "#3b6ea5", "#c0504d", "white"], edgecolor=["#7a7a7a", "#3b6ea5", "#3b6ea5", "#c0504d", "#c0504d"], hatch=[None, None, None, None, "///"], width=0.62)
for r, v in zip(b, val): ax.text(r.get_x() + r.get_width() / 2, v + 0.4, f"{v:.2f}%" if v < 1 else f"{v:.1f}%", ha="center")
ax.axvline(3.5, color="k", lw=0.6, ls=":")
ax.set_ylabel("% of adults aged 45+ (weighted)"); ax.set_ylim(0, 23)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.set_title("Hearing-care cascade, India, adults aged 45+ (LASI 2017-19; GBD 2019)", fontsize=9)
fig.text(0.01, 0.01, "Hatched bar is not a cascade step: 49% (weighted) of hearing-aid users reported no diagnosis.", fontsize=7)
plt.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(P + "figures/Figure1_cascade.png"); plt.close()
# Figure 2: state diagnosis/need and aid/need
S = C[C.state != "India"].sort_values("dx_over_need").replace({"state": {"Chhatisgarh": "Chhattisgarh"}})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 7.4), dpi=300, sharey=True)
y = np.arange(len(S))
ax[0].barh(y, 100 * S.dx_over_need, color="#3b6ea5"); ax[0].axvline(100 * I.dx_over_need, color="k", lw=0.8, ls="--")
ax[0].set_yticks(y); ax[0].set_yticklabels(S.state, fontsize=7); ax[0].set_xlabel("Reported diagnosis as % of modelled need")
ax[1].barh(y, 100 * S.aid_over_need, color="#c0504d"); ax[1].axvline(100 * I.aid_over_need, color="k", lw=0.8, ls="--")
ax[1].set_xlabel("Hearing-aid use (all reported) as % of need")
for a in ax:
    for s in ("top", "right"): a.spines[s].set_visible(False)
fig.suptitle("Reported diagnosis and hearing-aid use relative to modelled need, by state, adults 45+ (dashed = India)", fontsize=8)
plt.tight_layout(); fig.savefig(P + "figures/Figure2_states.png"); plt.close()
# Figure 3: quintile gradient actual vs need-expected
J = json.load(open(P + "outputs/cascade_equity_B0.json"))["hi"]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=300)
q = np.arange(1, 6)
for a, k, t in ((ax[0], "dx", "Ever diagnosed"), (ax[1], "aid", "Uses a hearing aid")):
    a.plot(q, 100 * np.array(J[k]["quintile_actual"]), "o-", color="#3b6ea5", label="Actual")
    a.plot(q, 100 * np.array(J[k]["quintile_need"]), "s--", color="#7a7a7a", label="Expected from need")
    a.set_xticks(q); a.set_xticklabels(["Poorest", "2", "3", "4", "Richest"]); a.set_title(t, fontsize=9); a.set_ylabel("% of adults 45+")
    a.set_ylim(0, None)
    for s in ("top", "right"): a.spines[s].set_visible(False)
ax[0].legend(frameon=False, fontsize=8); fig.supxlabel("Per-capita consumption quintile", fontsize=8)
plt.tight_layout(); fig.savefig(P + "figures/Figure3_inequity.png"); plt.close()
print("figures written")
