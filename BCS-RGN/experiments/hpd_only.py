from __future__ import annotations
from experiments.io_utils import require
from experiments import results
from experiments.protocol import training_args, EarlyStopper
import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from experiments import fusion as base
from experiments import classifier_init as classifier
from experiments import routes as ab
from experiments import training as es
A = ab.A
SPLITS = base.SPLITS
METHODS = {A: 452}
PRIMARY = {A: 'S1'}

def train(m, v, y, split, features, means, lc, cfg, tc, device, out, meta, args):
    out.mkdir(parents=True, exist_ok=False)
    model, init = ab.build(m, cfg, tc, device)
    tr, va = (split['train'], split['val'])
    yy = torch.as_tensor(y[tr], dtype=torch.long)
    ld = None
    md = None
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=(0.9, 0.999), eps=1e-08)
    rng = torch.Generator().manual_seed(tc.seed)
    history = []
    states = {}
    steps = 0
    stopper = EarlyStopper(args.epochs, args.min_epochs, args.patience, args.min_delta)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    classifier.t.sync(device)
    start = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(tr), generator=rng)
        ce_sum = gn_sum = 0.0
        nb = clips = 0
        for off in range(0, len(tr), tc.batch_size):
            ix = order[off:off + tc.batch_size]
            ids = tr[ix.numpy()]
            label = yy[ix].to(device)
            opt.zero_grad(set_to_none=True)
            z = model(None, features['train'][ix].to(device), None)[0]
            ce = F.cross_entropy(z, label)
            loss = ce
            require(torch.isfinite(loss).item(), 'Nonfinite loss')
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip, error_if_nonfinite=True))
            opt.step()
            steps += 1
            nb += 1
            clips += int(gn > tc.grad_clip)
            gn_sum += gn
            ce_sum += float(ce.detach()) * len(ids)
        pred = ab.predict(model, v, va, features['val'], ld, md, tc, device)
        vm = ab.metrics(y[va], pred, None)
        row = dict(epoch=ep, train_ce=ce_sum / len(tr), train_total=ce_sum / len(tr), grad_norm=gn_sum / nb, clip_fraction=clips / nb, optimizer_steps=steps, lr_used=tc.lr, lr_next=tc.lr, **{'val_' + k: x for k, x in vm.items() if np.isscalar(x)})
        ce_val = es.val_ce(y[va], pred)
        improved, reason = stopper.update(ep, ce_val)
        row.update(val_ce=ce_val, early_stop_improved=improved, early_stop_wait=stopper.wait, best_val_ce=stopper.best, best_val_ce_epoch=stopper.best_epoch, early_stop_reference_ce=stopper.reference, early_stop_reference_epoch=stopper.reference_epoch, stop_reason=reason or '')
        history.append(row)
        states[ep] = base.snapshot(model)
        base.write_csv(out / 'training_log.csv', history)
        print(f"Fold{meta['fold']} {m} {ep}/{args.epochs} TrainCE={row['train_ce']:.6f} ValBA={vm['ba']:.6f} ValCE={ce_val:.6f} Wait={stopper.wait}/{args.patience}", flush=True)
        if reason:
            break
    classifier.t.sync(device)
    duration = time.perf_counter() - start
    actual = len(history)
    peak = float(torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == 'cuda' else None
    rules = [PRIMARY[m]]
    records = {}
    for rule in rules:
        sel = ab.choose_s1(history)
        ep = int(sel['epoch'])
        model.load_state_dict(states[ep], strict=True)
        path = out / 'model.pt'
        ck = dict(**meta, method=m, rule=rule, primary=rule == PRIMARY[m], checkpoint_epoch=ep, parameters=METHODS[m], alpha=0.0, bn_mode='not_applicable', train_ids=torch.from_numpy(tr), val_ids=torch.from_numpy(va), class_means=means, log_centers=lc, model_config=asdict(cfg), train_config=asdict(tc), early_stopping=es.early_config(args), best_record=sel, **init, selected_model_sha256=base.state_digest(model), model_state_dict=states[ep])
        base.atomic_save(path, ck)
        records[rule] = dict(**meta, method=m, rule=rule, primary=rule == PRIMARY[m], checkpoint_epoch=ep, checkpoint_file=str(path.relative_to(out)), checkpoint_sha256=base.sha(path), val_ba=sel['val_ba'], val_auc=sel['val_auc'], val_ce=sel['val_ce'], val_bce=sel['val_bce'], val_matched_le=sel.get('val_matched_le'))
    audit = dict(**meta, method=m, parameters=METHODS[m], alpha=0.0, **init, actual_stop_epoch=actual, stop_reason=reason, optimizer_steps=steps, training_seconds=duration, selected_before_test=True, best_val_ce=stopper.best, best_val_ce_epoch=stopper.best_epoch, early_stop_wait=stopper.wait, early_stop_reference_ce=stopper.reference, early_stop_reference_epoch=stopper.reference_epoch, peak_cuda_allocated_mib=peak)
    base.write_csv(out / 'checkpoint_selection.csv', list(records.values()))
    base.write_json(out / 'training_summary.json', audit)
    return (records, audit, history)

def new_tables():
    return {k: [] for k in ('metrics_by_fold', 'training_audit', 'checkpoint_selection', 'training_epoch_metrics', 'inference_audit')}

def run_fold(fold, dist, split, vs, y, cfg, tc, device, out, identity, methods, args, tables):
    meta = dict(identity=identity, fold=fold, heldout_distance=str(dist))
    saved = {}
    for m in methods:
        v = vs['BCS_RGN']
        features = {}
        means = lc = None
        for name in ('train', 'val'):
            ids = split[name]
            h, l, _ = base.raw_features(classifier, v, ids, cfg, tc)
            features[name] = h
        dest = results.fold_dir(out, m, fold)
        records, audit, history = train(m, v, y, split, features, means, lc, cfg, tc, device, dest, meta, args)
        tables['checkpoint_selection'].extend(records.values())
        tables['training_audit'].append(audit)
        tables['training_epoch_metrics'].extend((dict(**meta, method=m, **r) for r in history))
        saved[m] = (features, means, lc, records, audit)
    for m in methods:
        features, means, lc, records, audit = saved[m]
        v = vs['BCS_RGN']
        dest = results.fold_dir(out, m, fold)
        features['test'], _, _ = base.raw_features(classifier, v, split['test'], cfg, tc)
        model, _ = ab.build(m, cfg, tc, device)
        ld = None
        md = None
        for rule, sel in records.items():
            path = dest / sel['checkpoint_file']
            ck = torch.load(path, map_location='cpu', weights_only=True)
            require(ck['identity'] == identity and ck['method'] == m and (ck['rule'] == rule), 'Checkpoint identity mismatch')
            model.load_state_dict(ck['model_state_dict'], strict=True)
            model.eval().requires_grad_(False)
            predictions = []
            for s in SPLITS:
                ids = split[s]
                z = ab.predict(model, v, ids, features[s], ld, md, tc, device)
                r = ab.metrics(y[ids], z, means)
                r['ce_logits'] = es.val_ce(y[ids], z)
                row = dict(**meta, method=m, split=s, rule=rule, bn_mode=ck['bn_mode'], best_epoch=sel['checkpoint_epoch'], actual_stop_epoch=audit['actual_stop_epoch'], parameters=METHODS[m], **r)
                target = 'metrics_by_fold'
                tables[target].append(row)
                predictions.extend([dict(**meta, method=m, rule=rule, split=s, sample_id=int(sid), label=int(y[sid]), prediction=int(z['p_nlos'][i] >= 0.5), **{k: float(a[i]) for k, a in z.items()}) for i, sid in enumerate(ids)])
                tables['inference_audit'].append(dict(**meta, method=m, rule=rule, split=s, n=len(ids), checkpoint_sha256=sel['checkpoint_sha256'], selected_before_test=True, network_optimizer_steps=0))
                if s == 'test':
                    print(f"Fold{fold} {m}/{rule} Test BA={r['ba']:.6f} AUC={r['auc']:.6f}", flush=True)
            results.save_fold(dest, predictions, tables['metrics_by_fold'][-3:])
        del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    a = training_args(p)
    torch.set_num_threads(a.cpu_threads)
    dev = torch.device(a.device)
    methods = list(METHODS)
    d = classifier.d
    selected = sorted(set(a.fold or range(1, 11)))
    root = (a.out or results.ROOT / 'ablations').resolve()
    out = root / 'records' / 'hpd_only'
    c, payload, folds, held = d.load_inputs(a)
    cfg, tc = d.ModelConfig(**c['model']), d.TrainConfig(**c['train'])
    y = payload['y'].astype(np.int64)
    raw = payload['H_windows']
    vs, _ = base.prepare(raw, cfg)
    del payload, raw
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(status='running', input_identity=c['identity'], source=c['source'], splits=c['splits'], model=asdict(cfg), training_reference=asdict(tc), methods={m: METHODS[m] for m in methods}, primary_rules={m: PRIMARY[m] for m in methods}, alpha={m: 0.0 for m in methods}, folds=selected, device=str(dev), early_stopping=es.early_config(a), bn_mode='original (except A-only)', ba_tolerance=0.005, optimizer='AdamW', center_fit='per variant train-only LE means, none for A-only', other_input_shape=[15, 63], final_l2=False, test_fit=False)
    identity = d.digest({k: v for k, v in manifest.items() if k != 'status'})
    manifest['identity'] = identity
    base.write_json(out / 'config.json', manifest)
    tables = new_tables()
    for f in selected:
        run_fold(f, held[f], folds[f], vs, y, cfg, tc, dev, root, identity, methods, a, tables)
        base.save_tables(out, tables)
        print(f'Fold{f} ({held[f]}m) complete: {out}', flush=True)
    manifest['status'] = 'complete'
    base.write_json(out / 'config.json', manifest)
    print(f'Completed: {out}', flush=True)
if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
