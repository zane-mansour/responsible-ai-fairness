import numpy as np


def simulate_biased_scores(n=8000, seed=42):
    """Generate synthetic qualification labels and a biased risk score."""
    rng = np.random.default_rng(seed)
    group = np.repeat([0, 1], n // 2)
    latent_quality = rng.normal(0.0, 1.0, n)
    qualified = (latent_quality > 0.0).astype(int)
    logits = 1.4 * latent_quality - 0.9 * (group == 0) + rng.normal(0.0, 0.2, n)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
    return {
        'group': group,
        'qualified': qualified,
        'score': scores,
    }
