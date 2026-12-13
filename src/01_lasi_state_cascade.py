"""LASI Wave 1, age 45+: state-level hearing indicators (survey-weighted, state weights).
 dx      = ever diagnosed hearing or ear-related problem (ht021)
 both    = diagnosed in both ears (ht022 == 2) among dx
 treat   = treatment taken for ear-related problem (ht023) among dx
 aid     = uses a hearing aid (ht415; asked only of users of supportive aids, ht414 == 1; others counted as non-users) among dx
 disab   = hearing impairment as a form of disability (ht302s3; asked if any impairment, ht301 == 1; others = 0)
 flag    = interviewer-recorded hearing difficulty during word recall (mh014s1), non-proxy only
Outputs outputs/lasi_state_hearing.csv (weighted %, unweighted n)."""
import os
import pyreadstat, numpy as np, pandas as pd
IND = os.environ.get("LASI_SAV", "data_raw/3_LASI_W1_Individual_v4.sav")
OUT = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
c = ['dm005', 'state', 'stateid', 'stateindividualweight', 'indiaindividualweight', 'ht021', 'ht022', 'ht023', 'ht301', 'ht302s3', 'ht414', 'ht415', 'mh014s1', 'rproxy']
d, m = pyreadstat.read_sav(IND, usecols=c, apply_value_formats=False)
_, mm = pyreadstat.read_sav(IND, metadataonly=True)
lab = mm.value_labels.get(mm.variable_to_label.get('stateid'), {})
d = d[d.dm005 >= 45].copy()
d['dx'] = np.where(d.ht021 == 1, 1.0, np.where(d.ht021 == 2, 0.0, np.nan))
d['both'] = np.where(d.dx == 1, (d.ht022 == 2).astype(float), np.nan)
d['treat'] = np.where(d.dx == 1, np.where(d.ht023 == 1, 1.0, np.where(d.ht023 == 2, 0.0, np.nan)), np.nan)
d['aid'] = np.where(d.dx == 1, np.where(d.ht415 == 1, 1.0, np.where(d.ht414.isin([1, 2]), 0.0, np.nan)), np.nan)
d['aid_all'] = np.where(d.ht415 == 1, 1.0, np.where(d.ht414.isin([1, 2]), 0.0, np.nan))
d['disab'] = np.where(d.ht301 == 2, 0.0, np.where(d.ht301 == 1, (d.ht302s3 == 1).astype(float), np.nan))
d['flag'] = np.where(d.rproxy == 1, np.nan, d.mh014s1)
d['flag_undx'] = np.where((d.flag == 1) & (d.dx == 0), 1.0, np.where(d.flag.notna() & d.dx.notna(), 0.0, np.nan))
rows = []
def summ(g, name, w):
    r = {'state': name, 'n': len(g)}
    for v in ['dx', 'both', 'treat', 'aid', 'aid_all', 'disab', 'flag', 'flag_undx']:
        ok = g[v].notna(); r[v + '_pct'] = 100 * np.average(g[v][ok], weights=g[w][ok]) if ok.sum() else np.nan; r[v + '_n'] = int(ok.sum()); r[v + '_events'] = int((g[v][ok] == 1).sum())
    return r
for sid, g in d.groupby('stateid'):
    rows.append(summ(g, str(lab.get(sid, sid)).split(' ', 1)[-1], 'stateindividualweight'))
rows.append(summ(d, 'India', 'indiaindividualweight'))
T = pd.DataFrame(rows); T.to_csv(OUT + "lasi_state_hearing.csv", index=False)
pd.set_option('display.width', 250)
print(T[['state', 'n', 'dx_pct', 'both_pct', 'treat_pct', 'aid_pct', 'disab_pct', 'flag_pct', 'flag_undx_pct', 'dx_events', 'aid_events', 'flag_events']].round(1).to_string(index=False))
