# Hearing-care cascade and need-standardised inequity among adults aged 45+ in India

Code and aggregate results for: Siddalingaiah H S, Balakrishna S. *Who gets hearing care in India? A hearing-care
cascade anchored to modelled audiometric prevalence, with need-standardised inequity, among adults aged 45 years
and older* (manuscript under review).

## What the analysis does
- Assigns each LASI wave 1 respondent aged 45+ (n = 66,416) the GBD 2023 prevalence of moderate-or-worse hearing
  loss (better-ear pure-tone average > 35 dB) for their state and five-year age group ("need").
- Builds a cascade: need -> reported diagnosis of a hearing or ear problem -> treatment -> hearing-aid use, with
  hearing-aid coverage of need reported both nested (users who report a diagnosis) and for all reported use.
- Estimates wealth-related horizontal inequity (indirect standardisation; concentration and Erreygers indices;
  national and within-state ranking; cluster bootstrap).
- Decomposes between-state variation in reported diagnosis into composition and state components, and compares
  it with sampling error. Triangulates with NFHS-5 household-reported hearing disability.

## Key results (all from `outputs/`)
| Quantity | Estimate (95% CI) |
|---|---|
| Need: moderate-or-worse hearing loss, adults 45+ | 19.9% (19.7–20.2) |
| Reported diagnosis of a hearing or ear problem | 6.9% (6.5–7.4) |
| Hearing-aid coverage of need, nested / all reported use | 1.3% (1.0–1.6) / 2.6% (2.0–3.3) |
| Horizontal-inequity index, hearing aid (national / within-state ranking) | 0.319 (0.200–0.433) / 0.289 (0.186–0.360) |
| Horizontal-inequity index, diagnosis (national / within-state ranking) | 0.088 (0.048–0.133) / 0.047 (0.004–0.098) |

## Reproduce
```
pip install -r requirements.txt
python src/05_figures.py      # figures from shipped outputs
python src/07_tables.py       # Table 1 / state table -> results/
python src/08_supplement.py   # supplementary tables -> results/
python verify.py              # 29 reported numbers recomputed from outputs/ vs results/expected_key_results.json
python verify.py --selftest   # mutation test: must detect a planted change
```
Re-running the full pipeline (`src/01`–`04`, `06`, `09`, `10`) needs the unit-level data, which are not redistributed:
- **LASI wave 1** individual file (`3_LASI_W1_Individual_v4.sav`) from the International Institute for Population
  Sciences (on request). Set `LASI_SAV` to its path.
- **NFHS-5** household-member (PR) file `IAPR7EDT.zip` from the DHS Program (registration). Set `NFHS5_PR_ZIP`.
- **GBD 2023** estimates from the IHME GBD Results tool: see `data_gbd/README.md` for the exact query; place the CSV in `data_gbd/`.

Then run `python src/01_lasi_state_cascade.py`, `03`, `04` (argument = bootstrap replicates, e.g. 200), `06`, `09 200`, `10`, followed by the steps above.

## Notes
- No unit-level data are included; `outputs/` holds national and state aggregates only.
- Bootstrap intervals resample villages/urban wards within states (lowest cluster level in the public file).
- Licence: MIT (code). Data remain under their providers' terms. Cite GBD as: Global Burden of Disease
  Collaborative Network. Global Burden of Disease Study 2023 (GBD 2023) Results. Seattle: IHME, 2024.
