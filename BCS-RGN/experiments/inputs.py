import hashlib
import json
from bcs_rgn import data
from bcs_rgn.data import MEASUREMENTS
from bcs_rgn.model import ModelConfig, raw_hpd, HermitianVectorize
from bcs_rgn.experiment import TrainConfig
from bcs_rgn.data import BASE
from experiments.hpd import log_hpd
from experiments.deep_rm import build_pair
from experiments.io_utils import read_json

def digest(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()

def load_inputs(args):
    from Preprocess_data import ensure_inputs
    ensure_inputs(args)
    config = read_json((args.run_dir or BASE / 'config') / 'experiment_config.json')
    payload = data.load_measurements(args.measurements or MEASUREMENTS)
    folds = data.load_splits(payload, args.split_dir or BASE / 'splits')
    if not (data.source_fingerprint(payload) == config['source']
            and data.folds_fingerprint(folds) == config['splits']):
        raise ValueError('Measurements and folds must match the input configuration.')
    held = {f: str(payload['distances'][split['test'][0]]) for f, split in folds.items()}
    return config, payload, folds, held
