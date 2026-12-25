from __future__ import annotations
import numpy as np
from experiments import inputs as d
from experiments.matrix_log import matrix_log
from experiments.metrics import probability_metrics, softmax_positive
from bcs_rgn.experiment import checkpoint_record, better_checkpoint


def geometry_metrics(y, le, fr, means):
    i = np.arange(len(y))
    ml = le[i, y]
    ul = le[i, 1 - y]
    mf = fr[i, y]
    uf = fr[i, 1 - y]
    s = le[:, 0] - le[:, 1]
    gf = fr[:, 0] - fr[:, 1]
    gm = probability_metrics(y, (s >= 0).astype(float), s)
    fm = probability_metrics(y, (gf >= 0).astype(float), gf)
    norms = np.linalg.norm(means.numpy(), axis=(-2, -1))
    return dict(matched_le=float(ml.mean()), unmatched_le=float(ul.mean()), le_margin=float((ul - ml).mean()), matched_fro=float(mf.mean()), unmatched_fro=float(uf.mean()), relative_fro=float((mf / norms[y]).mean()), geometry_ba=gm['ba'], geometry_auc=gm['auc'], geometry_los_recall=gm['los_recall'], geometry_nlos_recall=gm['nlos_recall'], geometry_fro_ba=fm['ba'], geometry_fro_auc=fm['auc'], los_matched_le=float(ml[y == 0].mean()), nlos_matched_le=float(ml[y == 1].mean()))
