import numpy as np
SEED = 42
VAL_RATIO = 0.1

def balanced_indices(labels, indices, seed):
    los = indices[labels[indices] == 0]
    nlos = indices[labels[indices] == 1]
    size = min(len(los), len(nlos))
    if not size:
        raise ValueError('Both classes are required in each training partition')
    rng = np.random.RandomState(seed)
    result = np.concatenate((rng.choice(los, size, replace=False), rng.choice(nlos, size, replace=False)))
    rng.shuffle(result)
    return result.astype(np.int64)

def train_val_blocks(labels, blocks, distances, pool, seed_offset):
    group_to_indices = {}
    for index in pool:
        group_to_indices.setdefault(blocks[index], []).append(int(index))
    cells = {}
    distance_values, label_values = (set(), set())
    for block, indices in group_to_indices.items():
        distance = str(distances[indices[0]])
        label = int(labels[indices[0]])
        cells.setdefault((distance, label), []).append(block)
        distance_values.add(distance)
        label_values.add(label)
    labels_sorted = sorted(label_values)
    distances_sorted = sorted(distance_values, key=lambda value: float(value))
    counts = {label: sum((len(names) for (_, item), names in cells.items() if item == label)) for label in labels_sorted}
    n_validation = {label: max(1, min(int(round(count * VAL_RATIO)), count - 1)) for label, count in counts.items()}
    eligible = [distance for distance in distances_sorted if all((len(cells.get((distance, label), ())) >= 2 for label in labels_sorted))]
    rng = np.random.RandomState(SEED + seed_offset)
    shuffled = np.asarray(eligible, dtype=object)
    rng.shuffle(shuffled)
    selected_distances = set(shuffled[:min(n_validation.values())].tolist())
    validation_blocks = set()
    for distance in sorted(selected_distances, key=lambda value: float(value)):
        for label in labels_sorted:
            names = np.asarray(sorted(cells[distance, label]), dtype=object)
            rng.shuffle(names)
            validation_blocks.add(names[0])
    train, val = ([], [])
    for block, indices in group_to_indices.items():
        (val if block in validation_blocks else train).extend(indices)
    return (np.asarray(sorted(train), dtype=np.int64), np.asarray(sorted(val), dtype=np.int64))

def build_splits(payload):
    labels = np.asarray(payload['y'], dtype=np.int64)
    blocks = np.asarray(payload['block_names']).astype(str)
    distances = np.asarray(payload['distances']).astype(str)
    entries, records = ([], {})
    # The paper assigns sampling seeds by the lexical rank of the distance.
    offsets = {d: i for i, d in enumerate(np.unique(distances), start=1)}
    for heldout in sorted(offsets, key=int):
        fold = int(heldout)
        seed_offset = offsets[heldout]
        pool = np.flatnonzero(distances != heldout).astype(np.int64)
        test_raw = np.flatnonzero(distances == heldout).astype(np.int64)
        train_raw, val_raw = train_val_blocks(labels, blocks, distances, pool, seed_offset)
        train_base = balanced_indices(labels, train_raw, SEED + seed_offset)
        val_base = balanced_indices(labels, val_raw, SEED + 1000 + seed_offset)
        train = balanced_indices(labels, train_base, SEED + 2000 + seed_offset)
        val = balanced_indices(labels, val_base, SEED + 3000 + seed_offset)
        tag = 'fold{}_distance_{}'.format(fold, heldout)
        record = dict(train=train, val=val, test=test_raw)
        filename = tag + '.npz'
        records[filename] = record
        entries.append({'fold': fold, 'heldout_distance': str(heldout), 'file': filename})
    manifest = {'fold_count': len(entries), 'folds': entries}
    return (manifest, records)
