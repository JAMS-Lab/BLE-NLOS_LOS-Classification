"""Build all paper inputs from the published Outdoor IQ logs."""
import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from bcs_rgn import data
from experiments import inputs
from bcs_rgn.data import BASE
from bcs_rgn.iq_data import iq_files


def sha256(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()


def raw_hashes(root):
    return {path.relative_to(root).as_posix(): sha256(path) for path, _ in iq_files(root)}


def prepare(raw_root, out):
    raw_root, out = Path(raw_root).resolve(), Path(out).resolve()
    record = out / 'checksums.json'
    raw = raw_hashes(raw_root)
    if record.is_file():
        try:
            saved = json.loads(record.read_text(encoding='utf-8'))
        except ValueError:
            saved = {}
        files = saved.get('prepared')
        if saved.get('raw') == raw and files and all(
                (out / name).is_file() and sha256(out / name) == value for name, value in files.items()):
            print(f'IQ files and prepared data unchanged. Reusing {out}', flush=True)
            return
    print(f'Reading IQ files from {raw_root}', flush=True)
    payload = data.read_measurements(raw_root)
    source = data.source_fingerprint(payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / 'data'
        measurements = root / 'cs_measurements.npz'
        data.save_npz(measurements, **payload)
        data.save_splits(payload, root / 'splits')
        folds = data.load_splits(payload, root / 'splits')
        cfg = inputs.ModelConfig()
        config = dict(raw_digest=inputs.digest(raw), model=asdict(cfg), train=asdict(inputs.TrainConfig(alpha=0.01)),
                      source=source, splits=data.folds_fingerprint(folds),
                      total_inputs=len(payload['y']),
                      per_cfr_l2=True, final_l2=False)
        config['identity'] = inputs.digest(config)
        (root / 'config').mkdir()
        (root / 'config' / 'experiment_config.json').write_text(
            json.dumps(config, indent=2), encoding='utf-8')
        if raw_hashes(raw_root) != raw:
            raise RuntimeError('IQ files changed during preprocessing. Run again.')
        prepared = {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob('*') if p.is_file()}
        (root / record.name).write_text(json.dumps(dict(raw=raw, prepared=prepared), indent=2), encoding='utf-8')
        if not out.exists():
            root.rename(out)
        else:
            for name in prepared:
                target = out / name
                target.parent.mkdir(parents=True, exist_ok=True)
                (root / name).replace(target)
            for path in (out / 'splits').glob('fold[0-9]*_distance_*.npz'):
                if re.fullmatch(r'fold[0-9]+_distance_[0-9]+\.npz', path.name) and path.relative_to(out).as_posix() not in prepared:
                    path.unlink()
            (root / record.name).replace(record)
    print(f"Prepared {len(payload['y'])} samples in {out}", flush=True)


def ensure_inputs(args):
    if any(getattr(args, key, None) for key in ('run_dir', 'split_dir', 'measurements')):
        return
    prepare(getattr(args, 'raw_root', None) or data.RAW_IQ, BASE)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=data.RAW_IQ)
    parser.add_argument('--out', type=Path, default=BASE)
    args = parser.parse_args()
    prepare(args.raw_root, args.out)
