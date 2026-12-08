"""Pooled reconstruction metrics and paired intervals across participants."""
import numpy as np


def sufficient(truth, prediction, mask):
    mask = mask.astype(bool)
    if truth.shape != prediction.shape or mask.shape != truth.shape:
        raise ValueError('Inconsistent prediction/mask dimensions')
    if not np.isfinite(truth[mask]).all() or not np.isfinite(prediction[mask]).all():
        raise ValueError('Nonfinite scored measurements')
    truth, prediction = truth.astype(np.float64), prediction.astype(np.float64)
    y = np.where(mask, truth, 0)
    residual = np.where(mask, truth - prediction, 0)
    return np.column_stack((mask.sum(axis=1), y.sum(axis=1), (y*y).sum(axis=1),
                            (residual*residual).sum(axis=1), np.abs(residual).sum(axis=1)))


def pooled(stats):
    n, sy, sy2, sse, sae = np.moveaxis(stats, -1, 0)
    denominator = sy2 - sy*sy / np.maximum(n, 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.stack((np.where(denominator > 1e-12, 1-sse/denominator, np.nan),
                         np.sqrt(sse/n), sae/n), axis=-1)


def paired_bootstrap(a, b, repeats, seed):
    """Resample participant indices jointly across methods and across replicate masks."""
    if a.shape != b.shape or a.ndim != 3 or a.shape[-1] != 5:
        raise ValueError('Sufficient statistics must share replicate and participant axes')
    np.testing.assert_allclose(a[..., :3], b[..., :3], rtol=0, atol=0)
    point_a, point_b = pooled(a.sum(axis=1)), pooled(b.sum(axis=1))
    rng = np.random.default_rng(seed)
    draws = np.empty((repeats, 3))
    n = a.shape[1]
    for iteration in range(repeats):
        selected = rng.integers(n, size=n)
        draws[iteration] = (pooled(a[:, selected].sum(axis=1)) - pooled(b[:, selected].sum(axis=1))).mean(axis=0)
    return point_a, point_b, draws
