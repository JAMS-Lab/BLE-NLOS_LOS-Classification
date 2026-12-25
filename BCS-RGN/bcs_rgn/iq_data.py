import re
import numpy as np
BLOCK_NAME = re.compile('^kw45_([^_]+)_([^_]+)_(nothing|person)_([^_]+)_([123])$')
WINDOW = 5
FREQUENCIES = 79
PATHS = 4

def cfr_windows(iq):
    raw = np.asarray(iq)
    if raw.ndim != 2 or raw.shape[1] != FREQUENCIES or raw.shape[0] % 16:
        raise ValueError('Expected 16 IQ rows per measurement and 79 tone columns')
    raw = raw.reshape(-1, 16, FREQUENCIES)
    paths = []
    for path in range(PATHS):
        offset = 4 * path
        initiator = raw[:, offset] + 1j * raw[:, offset + 1]
        reflector = raw[:, offset + 2] + 1j * raw[:, offset + 3]
        paths.append(initiator * reflector)
    cfr = np.stack(paths, axis=0)
    return np.stack([cfr[:, start:start + WINDOW] for start in range(cfr.shape[1] - WINDOW + 1)], axis=0).astype(np.complex64)

def iq_files(raw_root):
    for folder in sorted(raw_root.iterdir()):
        match = BLOCK_NAME.fullmatch(folder.name) if folder.is_dir() else None
        if match:
            yield folder / (match[1] + '_iq.txt'), match.groups()

def read_measurements(raw_root):
    windows, labels, distances = ([], [], [])
    blocks, conditions, timestamps = ([], [], [])
    for path, fields in iq_files(raw_root):
        folder = path.parent
        timestamp, distance, condition, _, _ = fields
        block = np.loadtxt(path)
        one = cfr_windows(block)
        count = len(one)
        block_id = '../log/outdoor_kw45_log::' + folder.name
        windows.append(one)
        labels.extend([int(condition == 'person')] * count)
        distances.extend([distance] * count)
        blocks.extend([block_id] * count)
        conditions.extend([condition] * count)
        timestamps.extend([timestamp] * count)
    if not windows:
        raise ValueError('No Bluetooth CS IQ blocks found in {}'.format(raw_root))
    return {'H_windows': np.concatenate(windows, axis=0), 'y': np.asarray(labels, dtype=np.int64), 'distances': np.asarray(distances), 'block_names': np.asarray(blocks), 'conditions': np.asarray(conditions), 'timestamps': np.asarray(timestamps)}
