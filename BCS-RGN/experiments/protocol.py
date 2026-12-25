import math
from pathlib import Path
from experiments.io_utils import require


def training_args(parser, minimum=30):
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--min-epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--min-delta', type=float, default=0.0001)
    parser.add_argument('--fold', nargs='+', type=int, choices=range(1, 11))
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--cpu-threads', type=int, default=2)
    for key in ('run-dir', 'measurements', 'split-dir', 'out'):
        parser.add_argument('--' + key, type=Path)
    args = parser.parse_args()
    if not (minimum <= args.min_epochs <= args.epochs and args.patience > 0
            and args.cpu_threads > 0 and 0 <= args.min_delta < math.inf):
        parser.error(f'Check training options. Expected {minimum} <= min-epochs <= epochs.')
    return args


class EarlyStopper:

    def __init__(self, epochs=200, minimum=30, patience=10, delta=0.0001):
        self.cap = epochs
        self.minimum = minimum
        self.patience = patience
        self.delta = delta
        self.reference = None
        self.reference_epoch = 0
        self.wait = 0
        self.best = float('inf')
        self.best_epoch = 0

    def update(self, epoch, ce):
        require(math.isfinite(ce), 'Nonfinite validation CE')
        if ce < self.best:
            self.best = ce
            self.best_epoch = epoch
        good = self.reference is None or (ce < self.reference and self.reference - ce >= self.delta)
        if good:
            self.reference = ce
            self.reference_epoch = epoch
            self.wait = 0
        else:
            self.wait += 1
        if epoch >= self.minimum and self.wait >= self.patience:
            return (good, 'early_stopping')
        if epoch >= self.cap:
            return (good, 'max_epochs')
        return (good, None)

