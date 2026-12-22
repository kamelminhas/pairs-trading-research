# Pairs trading | How often would a random filter do as well?

The five pairs cover 5,533 test sessions each from January 2, 2001 through December 28, 2022. Source data are the adjusted closing prices and index bundled with [skfolio](https://skfolio.org/user_guide/datasets.html). The first year supplies formation history.

PEP/KO returned +4.74% cumulatively with the formation filter before costs, +0.63% at 10 basis points per dollar traded and −3.32% at 20. The unfiltered result at 10 bps was −21.50%. The filter left capital idle for most of the test. At 10 bps JPM/BAC did best among the five at +22.20%, but 10.17% of random eight-window selections equalled or exceeded that result. Picking a winner after comparing five pairs increases the chance of a lucky result.

- Estimate log-price OLS and Engle–Granger on the previous 252 closes. Freeze beta for the next 63 sessions or the remaining partial block. Only the filtered simulation requires p below 0.05.
- Standardize the spread over 30 closes including the current close. Enter against deviations of at least 1.75 standard deviations. Exit at an absolute z of 0.35 or less, or at 4 or more. Orders execute at the following close. A position earns its first return one session later. Close at each block boundary.
- Gross exposure is one when invested. The two weights are proportional to (1, −beta) or their negatives. A negative beta puts both legs on the same side. This happened in 29 of 440 formation windows, all rejected by the filter. Positive beta also does not guarantee market neutrality.
- Charge proportional costs on both legs for entry, daily rebalancing after drift and exit. Ignore borrow availability, financing and cash yield. Annualize at 252 days. Daily data describe the all-window strategy. Use the eligible flag to zero inactive days for filtered results. Regimes use the index change across the prior 63 sessions, ending yesterday.
- The benchmark draws 10,000 subsets per pair without replacement within each draw, matching the active block count at 10 bps. It does not match exposure or volatility. The last block is shorter. Treat the frequency as a descriptive benchmark. Overlapping training samples, repeated testing and surviving companies limit inference. Historical research only.

## Run locally

Download and extract the repository, then open index.html in a browser for the interactive snapshot. To rebuild analysis outputs with Python 3.12, run the following from this directory.

```sh
python -m pip install numpy pandas statsmodels==0.15.0 pytest
python -m pip install --no-deps skfolio==1.17.11
python study.py
python placebo.py
python -m pytest -q
```

The dashboard embeds the published results. Rerunning the scripts regenerates the analysis files separately.
