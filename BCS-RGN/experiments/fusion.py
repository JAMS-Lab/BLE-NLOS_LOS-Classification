from __future__ import annotations
from experiments.io_utils import require
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from bcs_rgn.features import multiply_paths, normalized_products
import torch
from torch import nn
from scipy.special import expit
METHODS = {'COHERENT_MEAN': 'coherent_mean', 'BCS_RGN': 'magnitude_geomean_phase_sum'}
SPLITS = ('train', 'val', 'test')

def require(ok, msg):
    if not bool(ok):
        raise ValueError(msg)

def write_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys((k for row in rows for k in row)))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

def state_digest(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        x = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(x.dtype).encode())
        h.update(str(tuple(x.shape)).encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()

def atomic_save(path, obj):
    tmp = path.with_suffix('.pt.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)

def hankel(q, D):
    return np.stack([q[..., k:k + D] for k in range(q.shape[-1] - D + 1)], axis=-1).astype(np.complex64)


def prepare(raw, cfg, keys=('BCS_RGN',), collect_stats=False):
    n = len(raw)
    D = cfg.D
    S = cfg.S
    v = {k: np.empty((n, D, S), np.complex64) for k in keys}
    stats = {}
    for i in range(0, n, 256):
        sl = slice(i, min(i + 256, n))
        chunk = raw[sl]
        b = len(chunk)
        u = normalized_products(chunk.reshape(-1, 79))
        u = u.reshape(b, 4, 5, 77)
        q = u.mean(axis=2)
        if 'COHERENT_MEAN' in v or collect_stats:
            qa = u.mean(axis=(1, 2))
            if 'COHERENT_MEAN' in v:
                v['COHERENT_MEAN'][sl] = hankel(qa, D)
        if 'BCS_RGN' in v:
            qm = multiply_paths(q)
            v['BCS_RGN'][sl] = hankel(qm, D)
        if not collect_stats:
            continue
        pn = np.linalg.norm(q, axis=-1)
        den = pn.mean(1)
        require((den > 0).all(), 'All-zero input path group')
        an = np.linalg.norm(qa, axis=-1)
        mn = np.linalg.norm(qm, axis=-1)
        vals = dict(path_mean_norm=den, coherent_norm=an, multiplicative_norm=mn, coherent_ratio=an / den, multiplicative_ratio=mn / den, min_path_norm=pn.min(1), zero_product_fraction=(np.abs(qm) == 0).mean(1), mean_path_amplitude=np.abs(q).mean((1, 2)), coherent_mean_amplitude=np.abs(qa).mean(1), multiplicative_mean_amplitude=np.abs(qm).mean(1))
        for k, a in vals.items():
            if k not in stats:
                stats[k] = np.empty(n)
            stats[k][sl] = a
    return v, stats

class DualRoute(nn.Module):

    def __init__(self, pair, vec, head, method, D, matrix_log):
        super().__init__()
        self.pair = pair
        self.vec = vec
        self.classifier = head
        self.method = method
        self.D = D
        self.matrix_log = matrix_log

    def forward(self, x, raw_h, lc, details=False):
        b = x.shape[0]
        D = self.D
        hats = torch.stack([rm(x.unsqueeze(1)) for rm in self.pair], dim=1)
        logs = self.matrix_log(hats)
        hb = self.vec(logs).to(self.classifier.weight.dtype)
        ha = raw_h.to(self.classifier.weight.dtype)
        h = torch.cat((ha, hb.flatten(1)), dim=1)
        z = self.classifier(h)
        err = torch.linalg.matrix_norm(logs - lc[None], ord='fro')
        if details:
            return (z, err, logs, ha, hb, hats)
        return (z, err)

def build(classifier, method, cfg, tc, device):
    pair, vec, head = classifier.build(cfg, tc, device)
    model = DualRoute(pair, vec, head, method, cfg.D, classifier.j.matrix_log)
    return model

@torch.no_grad()
def raw_features(classifier, v, ids, cfg, tc, width=None):
    """Fixed raw HPD features, complex128 CPU, per requested split only."""
    logs = []
    eigs = []
    traces = []
    for i in range(0, len(ids), tc.batch_size):
        x = torch.from_numpy(v[ids[i:i + tc.batch_size]]).to(torch.complex128)
        b = len(x)
        r = classifier.d.raw_hpd(x.reshape(-1, cfg.D, width or cfg.S), cfg.eps0)
        s, e = classifier.d.log_hpd(r)
        e = e.reshape(b, 1, cfg.D)
        logs.append(s.cpu())
        eigs.append(e.cpu().numpy())
        traces.append(e.sum(-1).mean(-1).cpu().numpy())
    s = torch.cat(logs)
    e = np.concatenate(eigs, axis=0)
    require(torch.isfinite(s).all().item() and np.isfinite(e).all() and (e > 0).all(), 'Invalid raw HPD')
    vec = classifier.d.HermitianVectorize(cfg.D).cpu()
    h = vec(s).to(torch.float64 if tc.precision == 'float64' else torch.float32)
    return (h, s, dict(raw_min_eigenvalue=e.min((1, 2)), raw_max_condition=(e.max(-1) / e.min(-1)).max(1), raw_trace=np.concatenate(traces)))

def fit_centers(classifier, logs, y):
    means = classifier.le.fit_centers(logs, y)
    lc = classifier.j.matrix_log(means).detach().cpu()
    require(torch.isfinite(lc).all().item(), 'Invalid centers')
    return (means, lc)

def batch(v, ids, tc, device):
    return torch.from_numpy(v[ids]).to(device=device, dtype=torch.complex128 if tc.precision == 'float64' else torch.complex64)

@torch.no_grad()
def predict(classifier, model, v, ids, h, lc, means, tc, device):
    model.eval()
    store = {}
    w = model.classifier.weight.detach().double()
    wd = w[1] - w[0]
    D2 = model.D ** 2
    bias = float((model.classifier.bias[1] - model.classifier.bias[0]).detach())
    for i in range(0, len(ids), tc.batch_size):
        jj = ids[i:i + tc.batch_size]
        z, err, logs, ha, hb, hats = model(batch(v, jj, tc, device), h[i:i + len(jj)].to(device), lc, True)
        fr = torch.linalg.matrix_norm(classifier.le.exp_h(logs.detach()) - means[None], ord='fro')
        score = z[:, 1].double() - z[:, 0].double()
        a = ha.double() @ wd[:D2]
        b0 = hb[:, 0].double() @ wd[D2:2 * D2]
        b1 = hb[:, 1].double() @ wd[2 * D2:]
        q = dict(logit_los=z[:, 0], logit_nlos=z[:, 1], score=score, e0_le=err[:, 0], e1_le=err[:, 1], e0_fro=fr[:, 0], e1_fro=fr[:, 1], geometry_score=err[:, 0] - err[:, 1], score_A=a, score_B_LOS=b0, score_B_NLOS=b1, score_B=b0 + b1, bias=torch.full_like(score, bias))
        for k, x in q.items():
            store.setdefault(k, []).append(x.detach().cpu().numpy())
    ans = {k: np.concatenate(x) for k, x in store.items()}
    ans['p_nlos'] = classifier.j.softmax_positive(np.column_stack((ans['logit_los'], ans['logit_nlos'])))
    require(all((len(x) == len(ids) and np.isfinite(x).all() for x in ans.values())), 'Invalid predictions')
    return ans

def metrics(classifier, y, z, means):
    r = classifier.j.probability_metrics(y, z['p_nlos'], z['score'])
    r.update(classifier.j.geometry_metrics(y, np.column_stack((z['e0_le'], z['e1_le'])), np.column_stack((z['e0_fro'], z['e1_fro'])), means))
    for k in ('score_A', 'score_B', 'score_B_LOS', 'score_B_NLOS'):
        s = z[k]
        m = classifier.j.probability_metrics(y, expit(s), s)
        r[k + '_auc'] = m['auc']
        r[k + '_mean_los'] = float(s[y == 0].mean())
        r[k + '_mean_nlos'] = float(s[y == 1].mean())
    return r

def describe_rows(meta, method, split, y, stats):
    rows = []
    for label in ('ALL', 0, 1):
        mask = np.ones(len(y), bool) if label == 'ALL' else y == label
        if not mask.any():
            continue
        for k, v in stats.items():
            x = np.asarray(v)[mask]
            q = np.quantile(x, [0, 0.05, 0.5, 0.95, 1])
            rows.append(dict(**meta, method=method, split=split, label=label, metric=k, n=len(x), mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0, min=float(q[0]), p05=float(q[1]), median=float(q[2]), p95=float(q[3]), max=float(q[4])))
    return rows

def summarize(rows):
    ans = []
    for method, split in sorted({(r['method'], r['split']) for r in rows}):
        rr = [r for r in rows if r['method'] == method and r['split'] == split]
        require(len({r['fold'] for r in rr}) == len(rr), 'Duplicate fold')
        o = dict(method=method, split=split, folds=len(rr))
        for k in rr[0]:
            if k in ('fold', 'heldout_distance', 'method', 'split', 'rule', 'bn_mode', 'identity'):
                continue
            if all((isinstance(r.get(k), (int, float, np.integer, np.floating)) for r in rr)):
                x = np.asarray([r[k] for r in rr], float)
                o[k + '_mean'] = float(x.mean())
                o[k + '_sd'] = float(x.std(ddof=1)) if len(x) > 1 else None
        ans.append(o)
    return ans

def save_tables(out, tables):
    for k, rows in tables.items():
        write_csv(out / (k + '.csv'), rows)
    rr = tables['metrics_by_fold']
    ss = summarize(rr)
    write_csv(out / 'summary.csv', [r for r in ss if r['split'] == 'test'])
    write_csv(out / 'by_distance.csv', sorted((r for r in rr if r['split'] == 'test'), key=lambda r: (float(r['heldout_distance']), r['method'])))
