"""Kill check: GBD 2023 hearing-loss prevalence (age 45+, 2019) vs LASI W1 self-reported diagnosis, by state.
GBD 45+ prevalence = sum of 5-year age-group counts / implied 45+ population (count / rate * 1e5)."""
import os
import pandas as pd, numpy as np, re
P = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"
g = pd.read_csv(P + "data_gbd/IHME-GBD_2023_DATA-60935b67-1.csv")
L = pd.read_csv(P + "outputs/lasi_state_hearing.csv")
ages = [a for a in g.age_name.unique() if re.match(r"^\d", a) and a != "60+ years"]
x = g[(g.measure_name == "Prevalence") & g.age_name.isin(ages)]
num = x[x.metric_name == "Number"].set_index(['location_name', 'year', 'rei_name', 'age_name'])['val']
rate = x[x.metric_name == "Rate"].set_index(['location_name', 'year', 'rei_name', 'age_name'])['val']
pop = (num / rate * 1e5).groupby(level=['location_name', 'year', 'age_name']).first()
cnt = num.groupby(level=['location_name', 'year', 'rei_name']).sum()
pop45 = pop.groupby(level=['location_name', 'year']).sum()
prev = (cnt / pop45.reindex(cnt.index.droplevel('rei_name')).values * 100).unstack('rei_name')
prev['moderate_plus'] = prev[['Moderate hearing loss', 'Moderately severe hearing loss', 'Severe hearing loss', 'Profound hearing loss', 'Complete hearing loss']].sum(1)
prev['modsev_plus'] = prev[['Moderately severe hearing loss', 'Severe hearing loss', 'Profound hearing loss', 'Complete hearing loss']].sum(1)
G = prev.xs(2019, level='year')[['Hearing loss', 'moderate_plus', 'modsev_plus']].rename(columns={'Hearing loss': 'any'})
G.to_csv(P + "outputs/gbd_hearing_45plus_2019.csv")
norm = lambda s: re.sub(r"[^a-z]", "", s.lower().replace("&", "and"))
alias = {'chhatisgarh': 'chhattisgarh', 'jammuandkashmir': 'jammuandkashmirandladakh', 'andamanandnicobar': None, 'chandigarh': None, 'damananddiu': None,
         'dadraandnagarhaveli': None, 'lakshadweep': None, 'puducherry': None}
L['key'] = L.state.map(lambda s: alias.get(norm(s), norm(s)))
G['key'] = [norm(s) for s in G.index]
M = L.merge(G.reset_index(), on='key', how='inner')
print("GBD locations not matched:", sorted(set(G.key) - set(M.key)))
print("LASI units not matched:", sorted(set(L.key.dropna()) - set(M.key)))
M = M[M.state != 'India']
print(f"n states {len(M)}")
nat = G.loc['India']
print(f"INDIA 45+ (2019): GBD any {nat['any']:.1f}%  moderate+ {nat.moderate_plus:.1f}%  mod-severe+ {nat.modsev_plus:.1f}%  | LASI diagnosed {L.loc[L.state=='India','dx_pct'].item():.1f}%, hearing disability {L.loc[L.state=='India','disab_pct'].item():.1f}%, aid among diagnosed {L.loc[L.state=='India','aid_pct'].item():.1f}%")
from scipy.stats import spearmanr, pearsonr
for v in ['any', 'moderate_plus', 'modsev_plus']:
    for s in ['dx_pct', 'disab_pct', 'flag_pct']:
        r, p_ = spearmanr(M[v], M[s]); print(f"spearman {v:14s} vs {s:9s}: rho {r:+.2f} (p {p_:.3f})")
M['ratio_dx_to_mod'] = M.dx_pct / M.moderate_plus
print(M[['state', 'any', 'moderate_plus', 'dx_pct', 'ratio_dx_to_mod', 'aid_pct']].sort_values('ratio_dx_to_mod').round(2).to_string(index=False))
print("ratio diagnosed/moderate+ : min %.2f median %.2f max %.2f ; CV of GBD moderate+ across states %.2f ; CV of LASI dx %.2f" % (
    M.ratio_dx_to_mod.min(), M.ratio_dx_to_mod.median(), M.ratio_dx_to_mod.max(), M.moderate_plus.std() / M.moderate_plus.mean(), M.dx_pct.std() / M.dx_pct.mean()))
M.to_csv(P + "outputs/killcheck_gbd_lasi_states.csv", index=False)
