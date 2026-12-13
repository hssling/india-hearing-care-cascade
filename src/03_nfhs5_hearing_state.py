"""NFHS-5 (2019-21) household roster: hearing disability reported for a household member, by state, age 45+ and 60+.
A member is coded hearing-disabled if their line number appears in sh33a-d and the matching hearing flag (sh33?1a) = 1.
Household-informant report of a 'disability' (severe end). Weighted by hv005."""
import pyreadstat, numpy as np, pandas as pd
import os, tempfile, zipfile
ZIP = os.environ.get("NFHS5_PR_ZIP", "data_raw/IAPR7EDT.zip")          # DHS PR file (durable source; never copied into the repo)
TMP = os.path.join(tempfile.gettempdir(), "nfhs5_pr")
F = os.path.join(TMP, "IAPR7EFL.DTA")
if not os.path.exists(F):                                          # extract once to the system temp folder
    os.makedirs(TMP, exist_ok=True); zipfile.ZipFile(ZIP).extract("IAPR7EFL.DTA", TMP)
OUT = os.environ.get("HC_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/" + "outputs/"
cols = ['hhid', 'hvidx', 'hv024', 'hv005', 'hv104', 'hv105', 'hv270', 'hv025', 'sh31'] + [f'sh33{k}' for k in 'abcd'] + [f'sh33{k}1a' for k in 'abcd']
d, m = pyreadstat.read_dta(F, usecols=cols, apply_value_formats=False)
lab = m.value_labels[m.variable_to_label['hv024']]
d['hear'] = 0
for k in 'abcd':
    d.loc[(d[f'sh33{k}'] == d.hvidx) & (d[f'sh33{k}1a'] == 1), 'hear'] = 1
d = d[d.hv105.notna() & (d.hv105 < 98)]
d['w'] = d.hv005 / 1e6
rows = []
for lo in (0, 45, 60):
    s = d[d.hv105 >= lo]
    for st, g in s.groupby('hv024'):
        rows.append(dict(age=f'{lo}+', state=lab.get(st, st), n=len(g), cases=int(g.hear.sum()), pct=100 * np.average(g.hear, weights=g.w)))
    rows.append(dict(age=f'{lo}+', state='India', n=len(s), cases=int(s.hear.sum()), pct=100 * np.average(s.hear, weights=s.w)))
T = pd.DataFrame(rows); T.to_csv(OUT + "nfhs5_hearing_state.csv", index=False)
print(T[T.state == 'India'].round(3).to_string(index=False))
t = T[T.age == '45+'].sort_values('pct'); print(t.round(2).to_string(index=False))
