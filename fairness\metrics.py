import numpy as np


def _rate(values):
    values = np.asarray(values)
    return float(values.mean()) if values.size else 0.0


def selection_rate(group, predictions):
    return _rate(np.asarray(predictions)[np.asarray(group) == 0]), _rate(np.asarray(predictions)[np.asarray(group) == 1])


def tpr(group, y_true, y_pred):
    group = np.asarray(group)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rates = []
    for value in [0, 1]:
        mask = (group == value) & (y_true == 1)
        rates.append(_rate(y_pred[mask]))
    return rates[0], rates[1]


def fpr(group, y_true, y_pred):
    group = np.asarray(group)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rates = []
    for value in [0, 1]:
        mask = (group == value) & (y_true == 0)
        rates.append(_rate(y_pred[mask]))
    return rates[0], rates[1]


def demographic_parity_difference(group, y_pred):
    rates = selection_rate(group, y_pred)
    return float(abs(rates[0] - rates[1]))


def equal_opportunity_difference(group, y_true, y_pred):
    rates = tpr(group, y_true, y_pred)
    return float(abs(rates[0] - rates[1]))


def equalized_odds_difference(group, y_true, y_pred):
    tpr_diff = equal_opportunity_difference(group, y_true, y_pred)
    fpr_diff = abs(fpr(group, y_true, y_pred)[0] - fpr(group, y_true, y_pred)[1])
    return float(max(tpr_diff, fpr_diff))


def calibration_gap(group, y_true, score):
    group = np.asarray(group)
    y_true = np.asarray(y_true)
    score = np.asarray(score)
    gaps = []
    for value in [0, 1]:
        mask = group == value
        gaps.append(abs(float(score[mask].mean()) - float(y_true[mask].mean())))
    return float(max(gaps))


def accuracy(y_true, y_pred):
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())
