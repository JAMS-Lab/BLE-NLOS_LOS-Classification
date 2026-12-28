import numpy as np
import torch

D = 15
S = 79 - D - 1


def cfr_windows(iq):
    """Convert one acquisition block of paired I/Q rows to five-frame CFR windows."""
    raw = np.asarray(iq, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 79 or raw.shape[0] % 16 or len(raw) < 5 * 16:
        raise ValueError("Expected at least five frames of 16 rows and 79 tones each")
    rows = raw.reshape(-1, 4, 4, 79)
    initiator = rows[:, :, 0] + 1j * rows[:, :, 1]
    reflector = rows[:, :, 2] + 1j * rows[:, :, 3]
    cfr = initiator * reflector
    windows = np.lib.stride_tricks.sliding_window_view(cfr, 5, axis=0)
    return windows.swapaxes(-1, -2).astype(np.complex64)


def normalized_products(cfr):
    """Normalize the adjacent-tone products separately for each path and frame."""
    h = np.asarray(cfr, dtype=np.complex128)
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


def build_input(windows):
    """Map complex CFR windows [B, 4, 5, 79] to frequency slices [B, 15, 63]."""
    windows = np.asarray(windows)
    if windows.shape[1:] != (4, 5, 79) or not np.iscomplexobj(windows):
        raise ValueError("Expected complex CFR windows of shape [B, 4, 5, 79]")
    products = normalized_products(windows)
    fused = multiply_paths(products.mean(axis=2))
    slices = np.lib.stride_tricks.sliding_window_view(fused, D, axis=-1)
    return torch.from_numpy(slices.swapaxes(-1, -2).astype(np.complex64, order="C"))
