# E-commerce Conversion Analysis

End-to-end analysis of why website sessions do or don't turn into purchases.

## What's inside
| File | Purpose |
|---|---|
| `generate_data.py` | Creates 60,000 synthetic sessions (Jan-Jun 2026) -> `data/sessions.csv` |
| `ecommerce_conversion_analysis.ipynb` | Full analysis (already executed, with charts) |
| `build_notebook.py` | Rebuilds the notebook from source |
| `outputs/` | Exported chart PNGs |

## Analysis steps
1. Data overview & KPIs (conversion, AOV, revenue per session)
2. Data quality checks (duplicates, funnel logic)
3. Funnel & drop-off by stage
4. Segments: channel, device, customer type, country (+ chi-square tests, heatmap)
5. Trends over time and day-of-week
6. Page speed vs. conversion
7. A/B test of new checkout: z-test, confidence interval, SRM check, per-device consistency, power calculation
8. Predictive models: logistic regression + gradient boosting (ROC-AUC, odds ratios, permutation importance, lift table), no target leakage
9. Revenue & opportunity sizing
10. Findings & recommendations

## Run it
```bash
pip install -r requirements.txt
python generate_data.py
jupyter notebook ecommerce_conversion_analysis.ipynb
```

## Use your own data
Replace `data/sessions.csv` with a file that has the same columns (see `generate_data.py`) and re-run the notebook.
