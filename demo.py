from fairness.metrics import (
    accuracy, calibration_gap, demographic_parity_difference,
    equal_opportunity_difference, equalized_odds_difference, tpr,
)
from fairness.mitigation import apply_group_thresholds, group_thresholds
from fairness.simulation import simulate_biased_scores


def report(label, data, predictions):
    rates = tpr(data['group'], data['qualified'], predictions)
    print(f'=== {label} ===')
    print('selection rates:', tuple(round(value, 3) for value in (
        predictions[data['group'] == 0].mean(), predictions[data['group'] == 1].mean()
    )))
    print(f"demographic parity diff={demographic_parity_difference(data['group'], predictions):.3f}")
    print(f"equal opportunity diff={equal_opportunity_difference(data['group'], data['qualified'], predictions):.3f}")
    print(f"equalized odds diff={equalized_odds_difference(data['group'], data['qualified'], predictions):.3f}")
    print(f"calibration gap={calibration_gap(data['group'], data['qualified'], data['score']):.3f}")
    print(f"accuracy={accuracy(data['qualified'], predictions):.3f}")
    print('TPR by group:', tuple(round(value, 3) for value in rates))


if __name__ == '__main__':
    data = simulate_biased_scores(n=8000, seed=42)
    baseline = (data['score'] >= 0.5).astype(int)
    thresholds = group_thresholds(data['qualified'], data['score'], data['group'], target_tpr=0.8)
    adjusted = apply_group_thresholds(data['score'], data['group'], thresholds)
    report('Baseline (single 0.5 threshold)', data, baseline)
    report('Group-specific thresholds (target TPR 0.8)', data, adjusted)
    print('thresholds:', {k: round(v, 3) for k, v in thresholds.items()})
