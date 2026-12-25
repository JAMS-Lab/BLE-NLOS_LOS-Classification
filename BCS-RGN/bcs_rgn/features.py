import numpy as np


def normalized_products(fused):
    h = np.asarray(fused, dtype=np.complex128)
    h = h / np.max(np.abs(h), axis=-1, keepdims=True)
    p = h[..., 2:] * h[..., :-2] * np.conj(h[..., 1:-1]) ** 2
    p /= np.max(np.abs(p), axis=-1, keepdims=True)
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def multiply_paths(q):
    """Geometric mean of the four magnitudes with summed phases."""
    a = np.abs(q)
    unit = np.divide(q, a, out=np.ones_like(q), where=a > 0)
    amp = np.exp(np.log(np.where(a > 0, a, 1.0)).mean(axis=-2))
    return np.where((a > 0).all(axis=-2), amp * np.prod(unit, axis=-2), 0j)
