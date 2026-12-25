"""Result paths and test-set comparisons shared by the experiment entry points."""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / 'results'


def fold_dir(root, method, fold):
    return root / method.lower() / f'fold_{fold:02d}'


def read_rows(folder):
    with (folder / 'by_distance.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def save_fold(folder, predictions, metrics):
    from collections import Counter
    counts = Counter(row['split'] for row in predictions)
    expected = {row['split']: int(row['n']) for row in metrics}
    if set(expected) != {'train', 'val', 'test'} or counts != expected:
        raise ValueError(f'Prediction coverage mismatch in {folder}')
    write_rows(folder / 'predictions.csv', predictions)
    data = {row['split']: row for row in metrics}
    (folder / 'metrics.json').write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')


def config(folder):
    return json.loads((folder / 'config.json').read_text(encoding='utf8'))


def protocol(c):
    return c['source'], c['splits'], c['input_identity']


def combine(root, jobs, main_dir=None, a_only_dir=None):
    """Merge only matching test folds. Keep each worker's original columns."""
    rows, sources = [], {}
    common = None
    for group, methods in jobs.items():
        folder = root / 'records' / group
        c = config(folder)
        if c['status'] != 'complete':
            raise ValueError(f'Incomplete results in {folder}')
        key = protocol(c), sorted(c['folds'])
        if common is not None and common != key:
            raise ValueError(f'Incompatible folds or source in {folder}')
        common = key
        data = read_rows(folder)
        if {r['method'] for r in data} != set(methods):
            raise ValueError(f'Method mismatch in {folder}')
        rows.extend(data)
        sources[group] = str(folder.relative_to(root))
    expected, folds = common
    distances = {int(r['fold']): float(r['heldout_distance']) for r in rows}
    if set(distances) != set(folds) or len(set(distances.values())) != len(folds):
        raise ValueError('Unexpected test fold coverage')
    if a_only_dir:
        folder = a_only_dir.resolve() / 'records' / 'hpd_only'
        c = config(folder)
        if (protocol(c) != expected or c['status'] != 'complete'
                or c['early_stopping'] != config(root / 'records' / 'ablations')['early_stopping']):
            raise ValueError(f'Incompatible HPD_ONLY results in {folder}')
        reused = [r for r in read_rows(folder) if r['method'] == 'HPD_ONLY'
                    and int(r['fold']) in folds and r['identity'] == c['identity']]
        if not reused:
            raise ValueError(f'Missing HPD_ONLY results in {folder}')
        rows.extend(reused)
        sources['hpd_only'] = str(folder)

    folder = Path(main_dir or ROOT / 'main')
    if (folder / 'config.json').exists():
        c = config(folder)
        if (c['status'] == 'complete' and c['alpha'] == 0.01 and
                c['primary_rule'] == 'S3' and protocol(c) == expected):
            ref = [r for r in read_rows(folder) if int(r['fold']) in folds
                   and r['method'] == 'BCS_RGN_S3' and r['identity'] == c['identity']]
            if len(ref) == len(folds) and {int(r['fold']) for r in ref} == set(folds):
                rows.extend(ref)
                sources['main'] = str(folder.resolve())
    if 'main' not in sources:
        if main_dir:
            raise ValueError(f'No compatible main results in {main_dir}')
        print('No compatible main result. Comparison excludes BCS-RGN.')

    summary, comparison = [], []
    rows.sort(key=lambda r: (r['method'], float(r['heldout_distance'])))
    for method in dict.fromkeys(r['method'] for r in rows):
        rr = [r for r in rows if r['method'] == method]
        if sorted(int(r['fold']) for r in rr) != folds or any(
                r['split'] != 'test' or float(r['heldout_distance']) != distances[int(r['fold'])]
                for r in rr):
            raise ValueError(f'Inconsistent test rows for {method}')
        stats = dict(method=method, folds=len(rr))
        for key in ('ba', 'auc', 'accuracy', 'los_recall', 'nlos_recall', 'nlos_f1',
                    'bce', 'ce_logits', 'brier', 'geometry_ba', 'geometry_auc'):
            if all(r.get(key) for r in rr):
                values = [float(r[key]) for r in rr]
                stats[key + '_mean'] = mean(values)
                stats[key + '_sd'] = stdev(values) if len(values) > 1 else None
        summary.append(stats)
        table = {'method': method}
        for r in rr:
            table[f"{float(r['heldout_distance']):g}m"] = 100 * float(r['ba'])
        table['mean'] = 100 * stats['ba_mean']
        comparison.append(table)
    write_rows(root / 'by_distance.csv', rows)
    write_rows(root / 'summary.csv', summary)
    write_rows(root / 'comparison.csv', comparison)
    record = dict(status='complete', folds=folds, methods=jobs, sources=sources,
                  comparison_units='BA (%)', summary_units='original scale')
    (root / 'config.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf8')
