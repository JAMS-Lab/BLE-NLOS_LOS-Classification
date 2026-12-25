from __future__ import annotations
import numpy as np
METHOD = 'RAW_CFR79'
RAW_F = 79
D = 15
RAW_S = RAW_F - D + 1


from experiments.fusion import hankel, multiply_paths

def normalize_raw_cfr(raw):
    h = np.asarray(raw, dtype=np.complex128)
    stable = h / np.max(np.abs(h), axis=-1, keepdims=True)
    return stable / np.linalg.norm(stable, axis=-1, keepdims=True)


def prepare(raw, cfg):
    v = np.empty((len(raw), cfg.D, RAW_S), np.complex64)
    for start in range(0, len(raw), 256):
        sl = slice(start, start + 256)
        q = normalize_raw_cfr(raw[sl]).mean(axis=2)
        v[sl] = hankel(multiply_paths(q), cfg.D)
    return v
