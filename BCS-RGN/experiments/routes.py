from __future__ import annotations
from experiments.io_utils import require
import numpy as np
import torch
from torch import nn
from experiments import classifier_init as classifier
from experiments import fusion as base
METHODS = {'HPD_ONLY': 452, 'DUAL_RM_ONLY': 32718}
A, B = METHODS

class SingleRoute(nn.Module):

    def __init__(self, full, method, cfg, device):
        super().__init__()
        self.method = method
        self.D = cfg.D
        self.pair = full.pair if method == B else None
        self.vec = full.vec if method == B else None
        self.matrix_log = full.matrix_log if method == B else None
        d = cfg.D ** 2
        sl = slice(0, d) if method == A else slice(d, 3 * d)
        with torch.random.fork_rng(devices=[]):
            self.classifier = nn.Linear(d if method == A else 2 * d, 2, dtype=full.classifier.weight.dtype).to(device)
        with torch.no_grad():
            self.classifier.weight.copy_(full.classifier.weight[:, sl])
            self.classifier.bias.copy_(full.classifier.bias)

    def forward(self, x, h, lc):
        if self.method == A:
            return (self.classifier(h.to(self.classifier.weight.dtype)), None, None, None)
        hats = torch.stack([rm(x.unsqueeze(1)) for rm in self.pair], dim=1)
        logs = self.matrix_log(hats)
        hb = self.vec(logs).to(self.classifier.weight.dtype)
        return (self.classifier(hb.flatten(1)), torch.linalg.matrix_norm(logs - lc[None], ord='fro'), logs, hb)

def build(method, cfg, tc, device):
    full = base.build(classifier, 'BCS_RGN', cfg, tc, device)
    model = SingleRoute(full, method, cfg, device)
    audit = {'initial_full_model_sha256': base.state_digest(full), 'initial_model_sha256': base.state_digest(model), 'initial_rm_sha256': base.state_digest(model.pair) if method == B else None}
    del full
    return (model, audit)

@torch.no_grad()
def predict(model, v, ids, h, lc, means, tc, device):
    model.eval()
    store = {}
    wd = model.classifier.weight[1].double() - model.classifier.weight[0].double()
    bias = float((model.classifier.bias[1] - model.classifier.bias[0]).double())
    d2 = model.D ** 2
    for i in range(0, len(ids), tc.batch_size):
        jj = ids[i:i + tc.batch_size]
        ha = h[i:i + len(jj)].to(device) if model.method == A else None
        x = base.batch(v, jj, tc, device) if model.method == B else None
        z, e, logs, hb = model(x, ha, lc)
        s = z[:, 1].double() - z[:, 0].double()
        q = dict(logit_los=z[:, 0], logit_nlos=z[:, 1], score=s, bias=torch.full_like(s, bias))
        if model.method == A:
            q['score_A'] = ha.double() @ wd
        else:
            q['score_B_LOS'] = hb[:, 0].double() @ wd[:d2]
            q['score_B_NLOS'] = hb[:, 1].double() @ wd[d2:]
            q['score_B'] = q['score_B_LOS'] + q['score_B_NLOS']
            fr = torch.linalg.matrix_norm(classifier.le.exp_h(logs) - means[None], ord='fro')
            q.update(e0_le=e[:, 0], e1_le=e[:, 1], e0_fro=fr[:, 0], e1_fro=fr[:, 1], geometry_score=e[:, 0] - e[:, 1])
        for k, x in q.items():
            store.setdefault(k, []).append(x.cpu().numpy())
    ans = {k: np.concatenate(x) for k, x in store.items()}
    ans['p_nlos'] = classifier.j.softmax_positive(np.column_stack((ans['logit_los'], ans['logit_nlos'])))
    require(all((len(x) == len(ids) and np.isfinite(x).all() for x in ans.values())), 'Invalid predictions')
    return ans

def metrics(y, z, means):
    r = classifier.j.probability_metrics(y, z['p_nlos'], z['score'])
    if means is not None:
        r.update(classifier.j.geometry_metrics(y, np.column_stack((z['e0_le'], z['e1_le'])), np.column_stack((z['e0_fro'], z['e1_fro'])), means))
    else:
        r['joint'] = r['bce']
    return r

def choose_s1(history):
    best = chosen = None
    for r in history:
        rec = classifier.j.checkpoint_record(r['epoch'], {k: r['val_' + k] for k in ('ba', 'auc', 'nlos_f1', 'accuracy', 'bce')})
        if classifier.j.better_checkpoint(rec, best):
            best = rec
            chosen = r
    return chosen
