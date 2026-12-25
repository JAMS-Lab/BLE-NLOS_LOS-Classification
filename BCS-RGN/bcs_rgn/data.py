import hashlib
import json
from pathlib import Path
import numpy as np
from .iq_data import read_measurements
from .splits import build_splits
ROOT = Path(__file__).resolve().parents[1]
PAPER_SOURCE = '47dea9fc65e90a37ed23d4150293576027c3726426302f33b41cb89b4ac59ad0'
RAW_IQ = ROOT.parent / 'log' / 'outdoor_kw45_log'
BASE = ROOT / 'data'
MEASUREMENTS = BASE / 'cs_measurements.npz'
KEYS = ('H_windows', 'y', 'distances', 'block_names', 'conditions', 'timestamps')

def save_npz(path, **payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as handle:
        np.savez_compressed(handle, **payload)
    tmp.replace(path)

def split_fingerprint(payload):
    digest = hashlib.sha256()
    for values in (np.asarray(payload['y'], dtype=np.int64), np.asarray(payload['block_names']).astype(str), np.asarray(payload['distances']).astype(str)):
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()

def source_fingerprint(payload):
    digest = hashlib.sha256(split_fingerprint(payload).encode())
    # Ignore the sign of zero in the fingerprint without altering measurements.
    raw = np.array(payload['H_windows'], order='C', copy=True)
    parts = raw.view(raw.real.dtype)
    parts[parts == 0] = 0
    digest.update(str((raw.shape, raw.dtype.str)).encode())
    digest.update(memoryview(raw).cast('B'))
    return digest.hexdigest()

def load_measurements(measurements=MEASUREMENTS):
    with np.load(measurements, allow_pickle=False) as stored:
        payload = {key: stored[key] for key in KEYS}
    return payload

def save_splits(payload, directory):
    manifest, records = build_splits(payload)
    directory.mkdir(parents=True)
    for filename, record in records.items():
        save_npz(directory / filename, **record)
    (directory / 'split_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')


def load_splits(payload, directory):
    manifest = json.loads((directory / 'split_manifest.json').read_text(encoding='utf-8'))
    entries = manifest['folds']
    y, blocks, distances = (payload['y'], payload['block_names'].astype(str), payload['distances'].astype(str))
    folds = {}
    test_seen = []
    for entry in entries:
        fold = int(entry['fold'])
        held = str(entry['heldout_distance'])
        if fold != int(held):
            raise ValueError('Fold IDs must match distances in metres. Generate fresh inputs with Preprocess_data.py.')
        with np.load(directory / entry['file'], allow_pickle=False) as stored:
            split = {name: np.asarray(stored[name], dtype=np.int64) for name in ('train', 'val', 'test')}
        if not np.array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(len(y))):
            raise ValueError(f'Fold {fold}: incomplete or overlapping partitions')
        if np.intersect1d(blocks[split['train']], blocks[split['val']]).size:
            raise ValueError(f'Fold {fold}: training and validation share blocks')
        if not np.array_equal(np.sort(split['test']), np.flatnonzero(distances == held)):
            raise ValueError(f'Fold {fold}: test must contain the entire held-out distance')
        test_seen.extend(split['test'])
        folds[fold] = split
    if sorted(test_seen) != list(range(len(y))):
        raise ValueError('Ten test folds must cover each original sample exactly once')
    return folds

def folds_fingerprint(folds):
    digest = hashlib.sha256()
    for fold in sorted(folds):
        for name in ('train', 'val', 'test'):
            ids = np.ascontiguousarray(folds[fold][name], dtype=np.int64)
            digest.update(f'{fold}:{name}:{len(ids)}:'.encode())
            digest.update(ids.tobytes())
    return digest.hexdigest()
