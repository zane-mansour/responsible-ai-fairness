# Responsible AI Fairness Auditing

A compact fairness-audit project for tabular risk scores, with group-level metrics and a threshold-based mitigation.

## What is included

- **Fairness metrics** — selection rate, demographic parity difference, equal-opportunity difference, equalized-odds difference, calibration gap, and accuracy.
- **Synthetic biased score generator** — models a scenario where one group receives systematically lower scores for similar qualification.
- **Threshold mitigation** — computes group-specific thresholds on qualification labels to reach a target true-positive rate.
- **Unit tests** — standard-library `unittest` checks for metric behavior and mitigation.

## Demo results

Using 8,000 synthetic records with a single 0.5 threshold versus group-specific thresholds targeting a TPR of 0.8:

| Metric | Single 0.5 threshold | Group-specific thresholds |
|---|---:|---:|
| Selection rate, group 0 | 0.249 | 0.402 |
| Selection rate, group 1 | 0.490 | 0.393 |
| Demographic parity difference | 0.241 | 0.009 |
| Equal-opportunity difference | 0.450 | 0.000 |
| Equalized-odds difference | 0.450 | 0.004 |
| Calibration gap | 0.164 | 0.164 |
| Accuracy | 0.850 | 0.899 |
| TPR, group 0 / group 1 | 0.499 / 0.949 | 0.800 / 0.800 |

The experiment shows how threshold adjustment can close selection and TPR gaps on this synthetic dataset; calibration remains a separate concern. It is a diagnostic demonstration, not a policy recommendation.

## Run it

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python demo.py
```

## Files

- `fairness/metrics.py` — fairness and performance metrics.
- `fairness/mitigation.py` — target-TPR thresholds by group.
- `fairness/simulation.py` — synthetic biased-score scenario.
- `tests/` — unit tests.
- `demo.py` — baseline versus mitigated comparison.


---
Part of [Zane Mansour's portfolio](https://zane-mansour.github.io).
