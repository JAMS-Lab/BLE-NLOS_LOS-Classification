from __future__ import annotations
from experiments.io_utils import require
from experiments import results
from experiments.protocol import training_args, EarlyStopper
import argparse
import math
import time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from experiments import fusion as base
from experiments import classifier_init as classifier
METHOD = 'BCS_RGN'
PARAMETERS = 33168
SPLITS = base.SPLITS
RULES = ('S3',)
build = base.build
batch = base.batch
predict = base.predict

def metrics(classifier, y, z, means, alpha):
    r = base.metrics(classifier, y, z, means)
    r['joint'] = r['bce'] + alpha * r['matched_le']
    return r
state_digest = base.state_digest
snapshot = base.snapshot
atomic_save = base.atomic_save
write_csv = base.write_csv
write_json = base.write_json
read_json = base.read_json
sha = base.sha
save_tables = base.save_tables

def val_ce(y, p):
    return float(np.logaddexp(0.0, (1 - 2 * np.asarray(y, dtype=np.int64)) * p['score']).mean())

def early_config(args):
    return dict(max_epochs=args.epochs, min_epochs=args.min_epochs, patience=args.patience, min_delta=args.min_delta, monitor='val_ce', count_from_first_epoch=True)

def train_one(classifier, method, cfg, tc, device, v, y, tr, va, features, means, lc, out, meta, args):
    out.mkdir(parents=True, exist_ok=False)
    model = build(classifier, method, cfg, tc, device)
    initial = state_digest(model)
    initial_rm = state_digest(model.pair)
    train_h, val_h = (features['train'], features['val'])
    lc_dev = lc.to(device)
    means_dev = means.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay, betas=(0.9, 0.999), eps=1e-08)
    rng = torch.Generator().manual_seed(tc.seed)
    yy = torch.as_tensor(y[tr], dtype=torch.long)
    history = []
    states = {}
    steps = 0
    epochs = args.epochs
    stopper = EarlyStopper(epochs, args.min_epochs, args.patience, args.min_delta)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    classifier.t.sync(device)
    start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(tr), generator=rng)
        ce_sum = le_sum = total = gn_sum = rm_sum = 0.0
        nb = clips = 0
        for off in range(0, len(tr), tc.batch_size):
            ix = order[off:off + tc.batch_size]
            ids = tr[ix.numpy()]
            label = yy[ix].to(device)
            opt.zero_grad(set_to_none=True)
            z, e = model(batch(v, ids, tc, device), train_h[ix].to(device), lc_dev)
            ce = F.cross_entropy(z, label)
            rm = e[torch.arange(len(ids), device=device), label].mean()
            loss = ce + args.alpha * rm
            require(torch.isfinite(loss).item(), 'Nonfinite loss')
            loss.backward()
            rg = classifier.t.grad_norm(model.pair)
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip, error_if_nonfinite=True))
            opt.step()
            steps += 1
            nb += 1
            clips += int(gn > tc.grad_clip)
            ce_sum += float(ce.detach()) * len(ids)
            le_sum += float(rm.detach()) * len(ids)
            total += float(loss.detach()) * len(ids)
            gn_sum += gn
            rm_sum += rg
        pred = predict(classifier, model, v, va, val_h, lc_dev, means_dev, tc, device)
        vm = metrics(classifier, y[va], pred, means, args.alpha)
        ce_val = val_ce(y[va], pred)
        improved, reason = stopper.update(ep, ce_val)
        row = dict(epoch=ep, train_ce=ce_sum / len(tr), train_le=le_sum / len(tr), train_total=total / len(tr), grad_norm=gn_sum / nb, rm_grad_norm=rm_sum / nb, clip_fraction=clips / nb, optimizer_steps=steps, lr_used=tc.lr, lr_next=tc.lr, **{'val_' + k: x for k, x in vm.items() if np.isscalar(x)})
        row.update(val_ce=ce_val, early_stop_improved=improved, early_stop_wait=stopper.wait, best_val_ce=stopper.best, best_val_ce_epoch=stopper.best_epoch, early_stop_reference_ce=stopper.reference, early_stop_reference_epoch=stopper.reference_epoch, stop_reason=reason or '')
        history.append(row)
        states[ep] = snapshot(model)
        write_csv(out / 'training_log.csv', history)
        print(f"Alpha={args.alpha:g} Fold{meta['fold']} BCS_RGN epoch {ep}/{epochs} TrainCE={row['train_ce']:.6f} ValBA={vm['ba']:.6f} ValCE={ce_val:.6f} LE={vm['matched_le']:.6f} Wait={stopper.wait}/{args.patience}", flush=True)
        if reason:
            break
    classifier.t.sync(device)
    duration = time.perf_counter() - start
    actual = len(history)
    peak = float(torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == 'cuda' else None
    choices = {'S3': classifier.t.select_s3(history)}
    records = {}
    for rule, selected in choices.items():
        ep = int(selected['epoch'])
        model.load_state_dict(states[ep], strict=True)
        state_hash = state_digest(model)
        path = out / 'model.pt'
        rec = dict(**meta, method=method, fusion=base.METHODS[method], rule=rule, bn_mode='original', parameters=PARAMETERS, checkpoint_epoch=ep, train_ids=torch.from_numpy(tr), val_ids=torch.from_numpy(va), class_means=means, log_centers=lc, model_config=asdict(cfg), train_config=asdict(tc), early_stopping=early_config(args), selection_prefix=actual, best_record=selected, initial_model_sha256=initial, initial_rm_sha256=initial_rm, selected_model_sha256=state_hash, model_state_dict=states[ep])
        atomic_save(path, rec)
        records[rule] = dict(**meta, method=method, rule=rule, bn_mode='original', checkpoint_epoch=ep, checkpoint_file=str(path.relative_to(out)), checkpoint_sha256=sha(path), selection_prefix=rec['selection_prefix'], val_ba=selected['val_ba'], val_auc=selected['val_auc'], val_ce=selected['val_ce'], val_matched_le=selected['val_matched_le'], val_joint=selected['val_joint'])
    audit = dict(**meta, method=method, parameters=PARAMETERS, actual_stop_epoch=actual, actual_epochs=actual, stop_epoch=actual, stop_reason=reason, optimizer_steps=steps, best_val_ce=stopper.best, best_val_ce_epoch=stopper.best_epoch, early_stop_wait=stopper.wait, early_stop_reference_ce=stopper.reference, early_stop_reference_epoch=stopper.reference_epoch, initial_model_sha256=initial, initial_rm_sha256=initial_rm, training_seconds=duration, selected_before_test=True, peak_cuda_allocated_mib=peak)
    write_csv(out / 'checkpoint_selection.csv', list(records.values()))
    write_json(out / 'training_summary.json', audit)
    return (records, audit, history)

def new_tables():
    return {k: [] for k in ('metrics_by_fold', 'training_audit', 'checkpoint_selection', 'training_epoch_metrics', 'inference_audit', 'geometry_input_stats', 'fusion_input_stats')}

def run_fold(fold, dist, split, v, stats, y, cfg, tc, device, out, identity, args, tables):
    meta = dict(identity=identity, fold=fold, heldout_distance=str(dist), alpha=args.alpha)
    features = {}
    spectra = {}
    means = lc = None
    for name in ('train', 'val'):
        ids = split[name]
        h, l, diag = base.raw_features(classifier, v, ids, cfg, tc)
        features[name] = h
        spectra[name] = diag
        if name == 'train':
            means, lc = base.fit_centers(classifier, l, y[ids])
    dest = out
    records, audit, history = train_one(classifier, METHOD, cfg, tc, device, v, y, split['train'], split['val'], features, means, lc, dest, meta, args)
    tables['checkpoint_selection'].extend(records.values())
    tables['training_audit'].append(audit)
    tables['training_epoch_metrics'].extend((dict(**meta, method=METHOD, **r) for r in history))
    features['test'], _, spectra['test'] = base.raw_features(classifier, v, split['test'], cfg, tc)
    model = build(classifier, METHOD, cfg, tc, device)
    lc_dev = lc.to(device)
    means_dev = means.to(device)
    predictions = []
    pred_cache = {}
    for rule, sel in records.items():
        path = dest / sel['checkpoint_file']
        ck = torch.load(path, map_location='cpu', weights_only=True)
        require(ck['identity'] == identity and ck['method'] == METHOD and (ck['rule'] == rule) and (ck['alpha'] == args.alpha), 'Checkpoint identity')
        model.load_state_dict(ck['model_state_dict'], strict=True)
        model.eval().requires_grad_(False)
        tag = 'BCS_RGN_' + rule
        for s in SPLITS:
            ids = split[s]
            key = (ck['checkpoint_epoch'], s)
            if key not in pred_cache:
                z = predict(classifier, model, v, ids, features[s], lc_dev, means_dev, tc, device)
                pred_cache[key] = (z, metrics(classifier, y[ids], z, means, args.alpha))
            z, r = pred_cache[key]
            r = dict(r, val_ce=val_ce(y[ids], z)) if s == 'val' else dict(r)
            r['ce_logits'] = val_ce(y[ids], z)
            r.pop('val_ce', None)
            tables['metrics_by_fold'].append(dict(**meta, method=tag, split=s, rule=rule, bn_mode='original', best_epoch=sel['checkpoint_epoch'], actual_stop_epoch=audit['actual_stop_epoch'], parameters=PARAMETERS, **r))
            predictions.extend((dict(**meta, method=tag, split=s, sample_id=int(sid), label=int(y[sid]), prediction=int(z['p_nlos'][i] >= 0.5), **{k: float(a[i]) for k, a in z.items()}) for i, sid in enumerate(ids)))
            tables['inference_audit'].append(dict(**meta, method=tag, split=s, n=len(ids), checkpoint_sha256=sel['checkpoint_sha256'], selected_before_test=True, network_optimizer_steps=0))
            if s == 'test':
                print(f"Fold{fold} {tag}: Test BA={r['ba']:.6f} AUC={r['auc']:.6f}", flush=True)
    results.save_fold(out, predictions, tables['metrics_by_fold'][-3:])
    for s in SPLITS:
        ids = split[s]
        tables['geometry_input_stats'].extend(base.describe_rows(meta, METHOD, s, y[ids], spectra[s]))
        tables['fusion_input_stats'].extend(base.describe_rows(meta, METHOD, s, y[ids], {k: a[ids] for k, a in stats.items()}))

    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return (history, records, audit)
METRIC_KEYS = ('ba', 'auc', 'los_recall', 'nlos_recall', 'nlos_f1', 'bce', 'ce_logits', 'matched_le', 'unmatched_le', 'le_margin', 'geometry_ba', 'geometry_auc', 'best_epoch', 'actual_stop_epoch')

def write_sweep(out, rows):
    rows = sorted(rows, key=lambda r: (float(r['alpha']), float(r['heldout_distance'])))
    write_csv(out / 'by_distance.csv', rows)
    summaries = []
    for alpha in sorted({float(r['alpha']) for r in rows}):
        rr = [r for r in rows if float(r['alpha']) == alpha]
        require(len({int(r['fold']) for r in rr}) == len(rr), 'Duplicate sweep fold')
        o = dict(alpha=alpha, rule='S3', folds=len(rr), source=rr[0]['source'])
        for k in METRIC_KEYS:
            if all((r.get(k) not in (None, '') for r in rr)):
                x = np.asarray([float(r[k]) for r in rr])
                o[k + '_mean'] = float(x.mean())
                o[k + '_sd'] = float(x.std(ddof=1)) if len(x) > 1 else None
        summaries.append(o)
    write_csv(out / 'summary.csv', summaries)
    write_csv(out / 'comparison.csv', [dict(alpha=r['alpha'], **{f"{float(x['heldout_distance']):g}m": 100 * float(x['ba']) for x in rows if float(x['alpha']) == r['alpha']}, mean=100 * r['ba_mean']) for r in summaries])

def sweep_row(r, alpha, source):
    return dict(alpha=alpha, source=source, fold=int(r['fold']), heldout_distance=str(r['heldout_distance']), rule='S3', **{k: float(r[k]) for k in METRIC_KEYS if r.get(k) not in (None, '')})

@threadpool_limits.wrap(limits=2)
def run(alphas, *, sensitivity=False):
    p = argparse.ArgumentParser(description="BCS-RGN, alpha = " + ", ".join(map(str, alphas)))
    if sensitivity:
        p.add_argument('--alpha', nargs='+', type=float, choices=alphas, default=alphas)
        p.add_argument('--main-dir', type=Path, help="Include completed main experiment in summary")
    a = training_args(p)
    torch.set_num_threads(a.cpu_threads)
    dev = torch.device(a.device)
    d = classifier.d
    selected = sorted(set(a.fold or range(1, 11)))
    if sensitivity:
        alphas = sorted(set(a.alpha))
    out = (a.out or results.ROOT / ('alpha_sensitivity' if sensitivity else 'main')).resolve()
    require(not out.exists() or not any(out.iterdir()), f'Output exists: {out}; use --out')
    c, payload, folds, held = d.load_inputs(a)
    cfg, tc = d.ModelConfig(**c['model']), d.TrainConfig(**c['train'])
    y = payload['y'].astype(np.int64)
    raw = payload['H_windows']
    features, stats = base.prepare(raw, cfg, collect_stats=True)
    v = features['BCS_RGN']
    del payload, raw
    rows = []
    if sensitivity and not a.main_dir and (results.ROOT / 'main' / 'config.json').is_file():
        a.main_dir = results.ROOT / 'main'
    if sensitivity and not a.main_dir:
        print('No main result found. Summary excludes alpha=0.01.')
    if sensitivity and a.main_dir:
        ref = a.main_dir.resolve()
        rm = read_json(ref / 'config.json')
        require(rm['status'] == 'complete' and rm['alpha'] == 0.01 and rm['primary_rule'] == 'S3'
                and rm['source'] == c['source'] and rm['splits'] == c['splits']
                and rm['model'] == asdict(cfg) and rm['training_reference'] == asdict(tc)
                and rm['early_stopping'] == early_config(a), 'Main experiment protocol mismatch')
        reference = [r for r in base.read_csv(ref / 'by_distance.csv')
                     if r['method'] == 'BCS_RGN_S3' and r['split'] == 'test' and int(r['fold']) in selected]
        require(len(reference) == len(selected) and {int(r['fold']) for r in reference} == set(selected)
                and all(r['identity'] == rm['identity'] and str(r['heldout_distance']) == str(held[int(r['fold'])])
                        for r in reference), 'Main experiment fold mismatch')
        rows = [sweep_row(r, 0.01, 'main') for r in reference]
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(status='running', input_identity=c['identity'], source=c['source'], splits=c['splits'], model=asdict(cfg), training_reference=asdict(tc), methods={'BCS_RGN': base.METHODS['BCS_RGN']}, folds=selected, device=str(dev), alphas=alphas, parameters=PARAMETERS, early_stopping=early_config(a), bn_mode='original', primary_rule='S3', ba_tolerance=0.005, optimizer='AdamW', loss='CE + alpha * mean unsquared matched LE distance', center_fit='per-fold raw BCS_RGN HPD LE mean, Train only', final_l2=False, test_fit=False)
    if sensitivity:
        manifest['completed_alphas'] = []
        write_json(out / 'config.json', manifest)
    expected = len(rows) + len(alphas) * len(selected)
    for alpha in alphas:
        a.alpha = alpha
        dest = out / f'alpha_{alpha:g}' if sensitivity else out
        if sensitivity:
            dest.mkdir()
        tables = new_tables()
        sub = {k: v for k, v in manifest.items() if k not in ('alphas', 'completed_alphas')}
        sub['alpha'] = alpha
        sub['identity'] = d.digest(sub)
        write_json(dest / 'config.json', sub)
        for f in selected:
            run_fold(f, held[f], folds[f], v, stats, y, cfg, tc, dev, dest / 'folds' / f'fold_{f:02d}', sub['identity'], a, tables)
            save_tables(dest, tables)
            print(f'Alpha={alpha:g} Fold{f} ({held[f]}m) complete', flush=True)
        require(len(tables['metrics_by_fold']) == 3 * len(selected), 'Incomplete coverage')
        sub['status'] = 'complete'
        write_json(dest / 'config.json', sub)
        if sensitivity:
            rows.extend(sweep_row(r, alpha, 'training') for r in tables['metrics_by_fold'] if r['split'] == 'test')
            write_sweep(out, rows)
            manifest['completed_alphas'].append(alpha)
            write_json(out / 'config.json', manifest)
    if sensitivity:
        require(len(rows) == expected, 'Incomplete sweep')
        manifest['status'] = 'complete'
        write_json(out / 'config.json', manifest)
    print(f'Completed: {out}', flush=True)
