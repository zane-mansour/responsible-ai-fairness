import numpy as np


def threshold_for_target_tpr(y_true, scores, target_tpr=0.8):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    positives = scores[y_true == 1]
    if positives.size == 0:
        raise ValueError('no positive labels')
    return float(np.quantile(positives, 1.0 - target_tpr))


def group_thresholds(y_true, scores, group, target_tpr=0.8):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    group = np.asarray(group)
    thresholds = {}
    for value in [0, 1]:
        mask = group == value
        thresholds[value] = threshold_for_target_tpr(y_true[mask], scores[mask], target_tpr)
    return thresholds


def apply_group_thresholds(scores, group, thresholds):
    scores = np.asarray(scores)
    group = np.asarray(group)
    predictions = np.zeros(len(scores), dtype=int)
    for value, threshold in thresholds.items():
        predictions[group == value] = (scores[group == value] >= threshold).astype(int)
    return predictions
