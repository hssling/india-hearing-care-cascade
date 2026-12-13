"""Independent check of the reported numbers against the pipeline outputs.

Recomputes each reported number from the output tables and checks that the expected string appears in the
manuscript (matched on number boundaries, so "4.8" cannot match "14.89"). In the public repository, where the
manuscript is not shipped, the strings are compared with results/expected_key_results.json instead.
Usage: python verify.py            (manuscript if present, else frozen expected results)
       python verify.py --freeze   (write results/expected_key_results.json from the current outputs)
       python verify.py --selftest (alters one number in a copy and requires a failure)
Exit code 1 on any failure.
"""
import json, pathlib, re, sys
import pandas as pd

P = pathlib.Path(__file__).resolve().parent
O = P / "outputs"
MS = P / "manuscript" / "MANUSCRIPT_v0.3_IJA_2026-12-13.md"
SUP = P / "manuscript" / "SUPPLEMENT_v0.3_IJA_2026-12-13.md"
FROZEN = P / "results" / "expected_key_results.json"


def j(name):
    return json.load(open(O / name, encoding="utf-8"))


def p1(x):  # proportion -> one-decimal percent
    return f"{100 * x:.1f}"


def expected():
    N, E0, E, R, RB, L = j("national_cascade_ci.json"), j("cascade_equity_B0.json"), j("cascade_equity_B200.json"), j("robustness_B0.json"), j("robustness_B200.json"), j("logit_standardisation.json")
    C = pd.read_csv(O / "cascade_state.csv"); S = C[C.state != "India"]
    ci = lambda k: f"{p1(N[k][0])}% (95% CI {p1(N[k][1])}–{p1(N[k][2])})"
    out = [
        ("need", ci("need")),
        ("diagnosed", f"{p1(N['dx'][0])}% ({p1(N['dx'][1])}–{p1(N['dx'][2])})"),
        ("dx/need", f"{p1(N['dx_need'][0])}% ({p1(N['dx_need'][1])}–{p1(N['dx_need'][2])})"),
        ("treated", f"{p1(N['treat'][0])}% ({p1(N['treat'][1])}–{p1(N['treat'][2])})"),
        ("any aid use % adults", f"{100 * N['aid'][0]:.2f}% of adults; {100 * N['aid'][1]:.2f}–{100 * N['aid'][2]:.2f}"),
        ("aid/need all use", f"{p1(N['aid_need'][0])}% ({p1(N['aid_need'][1])}–{p1(N['aid_need'][2])})"),
        ("aid/need nested", f"{p1(R['nested_point']['aiddx_need'])}% ({p1(RB['bootstrap_ci']['aiddx_need'][0])}–{p1(RB['bootstrap_ci']['aiddx_need'][1])})"),
        ("aid among dx", f"{p1(R['nested_point']['aid_among_dx'])}% ({p1(RB['bootstrap_ci']['aid_among_dx'][0])}–{p1(RB['bootstrap_ci']['aid_among_dx'][1])})"),
        ("need count 2026", f"{N['need_n'][0] / 1e6:.1f} million"),
        ("users undiagnosed", f"{R['aid_users_unweighted']['total']} hearing-aid users, {R['aid_users_unweighted']['undiagnosed']} ({100 * R['aid_users_share_undiagnosed_weighted']:.0f}% weighted)"),
        ("GBD bounds need", f"({p1(R['need_lower'])}% to {p1(R['need_upper'])}%)"),
        ("GBD bounds nested", f"{p1(R['aiddx_need_at_upper'])}% to {p1(R['aiddx_need_at_lower'])}% (nested)"),
        ("GBD bounds all", f"{p1(R['aid_need_at_upper'])}% to {p1(R['aid_need_at_lower'])}% (all reported use)"),
        ("HI dx", f"{E['hi']['dx']['HI']:.3f} ({E['hi_ci']['dx']['HI'][0]:.3f}–{E['hi_ci']['dx']['HI'][1]:.3f}"),
        ("Erreygers dx", f"Erreygers {E['hi']['dx']['E_HI']:.3f}, {E['hi_ci']['dx']['E_HI'][0]:.3f}–{E['hi_ci']['dx']['E_HI'][1]:.3f}"),
        ("HI aid", f"{E['hi']['aid']['HI']:.3f} ({E['hi_ci']['aid']['HI'][0]:.3f}–{E['hi_ci']['aid']['HI'][1]:.3f})"),
        ("HI dx within", f"{R['hi_within_state']['dx']['HI']:.3f} ({RB['bootstrap_ci']['HIw_dx'][0]:.3f}–{RB['bootstrap_ci']['HIw_dx'][1]:.3f})"),
        ("HI aid within", f"{R['hi_within_state']['aid']['HI']:.3f}; {RB['bootstrap_ci']['HIw_aid'][0]:.3f}–{RB['bootstrap_ci']['HIw_aid'][1]:.3f}"),
        ("HI aid nested", f"{R['hi_national_aid_dx']['HI']:.3f}; {RB['bootstrap_ci']['HIn_aid_dx'][0]:.3f}–{RB['bootstrap_ci']['HIn_aid_dx'][1]:.3f}"),
        ("logit HI", f"diagnosis {L['dx']['HI']:.3f}; hearing aid {L['aid']['HI']:.3f}"),
        ("quintile dx", f"{100 * E0['hi']['dx']['quintile_actual'][0]:.2f}% in the poorest to {100 * E0['hi']['dx']['quintile_actual'][4]:.2f}% in the richest"),
        ("quintile aid", f"from {100 * E0['hi']['aid']['quintile_actual'][0]:.2f}% in the poorest to {100 * E0['hi']['aid']['quintile_actual'][4]:.2f}% in the richest"),
        ("state need range", f"({S.need_mod_pct.min():.1f}–{S.need_mod_pct.max():.1f}%)"),
        ("state dx range", f"from {S.dx_pct.min():.1f}% in {S.loc[S.dx_pct.idxmin(), 'state']} to {S.dx_pct.max():.1f}% in {S.loc[S.dx_pct.idxmax(), 'state']}"),
        ("spearman need-dx", f"ρ = {R['spearman_need_dx_states']['rho']:.2f}; {R['spearman_need_dx_states']['n']} states"),
        ("spearman dx-treat", f"ρ = {R['spearman_dx_vs_treat_over_dx']['rho']:.2f}, p = {R['spearman_dx_vs_treat_over_dx']['p']:.2f}".replace("-", "−")),
        ("composition share", f"reproduced {100 * E['var_share_composition']:.0f}% of the between-state variance"),
        ("sampling share", f"sampling error alone ({100 * R['sampling_var_share_dx']:.0f}%)"),
        ("n", f"n = {E['n']:,}"),
    ]
    return out


def present(s, text):
    return re.search(r"(?<![\d.])" + re.escape(s) + r"(?![\d])", text) is not None


def main(argv):
    E = expected()
    if "--freeze" in argv:
        FROZEN.parent.mkdir(exist_ok=True); json.dump(dict(E), open(FROZEN, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"froze {len(E)} strings to {FROZEN}"); return 0
    if MS.exists():
        text = MS.read_text(encoding="utf-8") + (SUP.read_text(encoding="utf-8") if SUP.exists() else "")
        if "--selftest" in argv:
            text = text.replace("19.9%", "19.8%")
        bad = [(k, s) for k, s in E if not present(s, text)]; src = "manuscript"
    else:
        F = json.load(open(FROZEN, encoding="utf-8"))
        if "--selftest" in argv:
            F["need"] = F["need"].replace("19.9", "19.8")
        bad = [(k, s) for k, s in E if F.get(k) != s]; src = "frozen expected results"
    for k, s in bad:
        print(f"FAIL {k}: expected '{s}' not found in {src}")
    print(f"{len(E) - len(bad)}/{len(E)} checks passed against {src}")
    if "--selftest" in argv:
        ok = len(bad) > 0; print("selftest", "PASSED (mutation detected)" if ok else "FAILED (mutation not detected)"); return 0 if ok else 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
