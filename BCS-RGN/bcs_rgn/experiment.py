import random
from dataclasses import dataclass
import numpy as np
import torch

@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    seed: int = 42
    lr: float = 0.001
    weight_decay: float = 0.0001
    alpha: float = 0.001
    grad_clip: float = 5.0
    precision: str = 'float32'


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def checkpoint_record(epoch, validation):
    return {'epoch': epoch, 'val_balanced_acc_fixed_0.5': validation['ba'], 'val_auc': validation['auc'], 'val_f1_fixed_0.5': validation['nlos_f1'], 'val_acc_fixed_0.5': validation['accuracy'], 'val_ce': validation['bce']}

def better_checkpoint(candidate, best):
    if best is None:
        return True
    for name in ('val_balanced_acc_fixed_0.5', 'val_auc', 'val_f1_fixed_0.5', 'val_acc_fixed_0.5'):
        difference = candidate[name] - best[name]
        if difference > 1e-12:
            return True
        if difference < -1e-12:
            return False
    difference = candidate['val_ce'] - best['val_ce']
    if abs(difference) > 1e-12:
        return difference < 0
    return candidate['epoch'] < best['epoch']
