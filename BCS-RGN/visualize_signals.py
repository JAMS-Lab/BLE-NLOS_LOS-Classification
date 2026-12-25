from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from bcs_rgn.features import normalized_products, multiply_paths
ROOT = Path(__file__).resolve().parent
from bcs_rgn.data import PAPER_SOURCE as SOURCE, RAW_IQ, MEASUREMENTS, source_fingerprint
from bcs_rgn.iq_data import read_measurements as read_raw_iq
from bcs_rgn.data import load_measurements
FREQ_RAW = np.arange(2402, 2481)
FREQ_PRODUCT = FREQ_RAW[1:-1]
PATH_COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7')
ADD_COLOR, MUL_COLOR = ('#D55E00', '#0072B2')
LABELS = ('LOS', 'NLOS')
METRICS = ('add_retention', 'mul_retention', 'phase_cancellation', 'magnitude_imbalance', 'mul_gt_add_fraction', 'mean_reference_amp', 'mean_add_amp', 'mean_mul_amp', 'valid_tone_fraction')
PHASE_METRICS = ('raw_abs_phase_step_median_rad', 'product_abs_phase_median_rad', 'raw_valid_fraction', 'product_valid_fraction')
BINS = np.linspace(-np.pi, np.pi, 73)
def setup_plots():
    global matplotlib, plt, MultipleLocator
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.18, 'figure.dpi': 120, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def load_data(args):
    if args.raw_root is not None:
        return (read_raw_iq(args.raw_root), str(args.raw_root.resolve()))
    if args.measurements == MEASUREMENTS:
        from Preprocess_data import prepare
        prepare(RAW_IQ, MEASUREMENTS.parent)
    return load_measurements(args.measurements), str(args.measurements.resolve())

def group_blocks(p):
    groups = {}
    names = p['block_names'].astype(str)
    for name in np.unique(names):
        ids = np.flatnonzero(names == name)
        i = ids[0]
        key = float(p['distances'][i]), int(p['y'][i])
        groups.setdefault(key, []).append((name, ids))
    return groups

def safe_ratio(a, b):
    a, b = (np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.divide(a, b, out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan), where=b > 0)

def fusion(w):
    u = normalized_products(w)
    q = u.mean(axis=2)
    add = u.mean(axis=(1, 2))
    mul = multiply_paths(q)
    ref = np.abs(q).mean(axis=1)
    add_a, mul_a = (np.abs(add), np.abs(mul))
    sums = ref.sum(axis=-1)
    valid_tone = ref > 0
    ar = safe_ratio(add_a.sum(axis=-1), sums)
    mr = safe_ratio(mul_a.sum(axis=-1), sums)
    greater = valid_tone & (mul_a > add_a + 1e-12 * ref)
    stats = dict(add_retention=ar, mul_retention=mr, phase_cancellation=1 - ar, magnitude_imbalance=1 - mr, mul_gt_add_fraction=safe_ratio(greater.sum(axis=-1), valid_tone.sum(axis=-1)), mean_reference_amp=ref.mean(-1), mean_add_amp=add_a.mean(-1), mean_mul_amp=mul_a.mean(-1), valid_tone_fraction=valid_tone.mean(-1))
    return (q, add, mul, ref, stats)

def principal(z):
    return np.where(np.abs(z) > 0, np.angle(z), np.nan)

def unwrap_segments(z):
    phase = principal(z)
    result = np.full(phase.shape, np.nan)
    for a, b in zip(phase.reshape(-1, phase.shape[-1]), result.reshape(-1, result.shape[-1])):
        valid = np.flatnonzero(np.isfinite(a))
        if len(valid):
            for seg in np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1):
                b[seg] = np.unwrap(a[seg])
    return result

def circular_step(z):
    return principal(z[..., 1:].astype(np.complex128) * np.conj(z[..., :-1].astype(np.complex128)))

def phase_stats(frames):
    u = normalized_products(frames)
    p0, p2 = (principal(frames), principal(u))
    first = circular_step(frames)
    metrics = dict(raw_abs_phase_step_median_rad=np.nanmedian(np.abs(first), axis=-1), product_abs_phase_median_rad=np.nanmedian(np.abs(p2), axis=-1), raw_valid_fraction=np.isfinite(p0).mean(-1), product_valid_fraction=np.isfinite(p2).mean(-1))
    h0 = np.histogram(p0[np.isfinite(p0)], bins=BINS)[0]
    h2 = np.histogram(p2[np.isfinite(p2)], bins=BINS)[0]
    return (metrics, np.stack((h0, h2)))

def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize(a):
    v = np.asarray(a, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return dict(n_valid=0, mean=float('nan'), median=float('nan'), p25=float('nan'), p75=float('nan'), std=float('nan'))
    p25, med, p75 = np.quantile(v, [0.25, 0.5, 0.75])
    return dict(n_valid=len(v), mean=float(v.mean()), median=float(med), p25=float(p25), p75=float(p75), std=float(v.std(ddof=1)) if len(v) > 1 else float('nan'))

def savefig(fig, path, formats):
    for ext in formats:
        fig.savefig(path.with_suffix('.' + ext), bbox_inches='tight')
    plt.close(fig)

def plot_examples(d, index, examples, folder, formats):
    """One figure per distance/replicate; both classes simultaneously."""
    if formats:
        fig1, axes1 = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True, constrained_layout=True)
        fig2, axes2 = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True, constrained_layout=True)
    phase_rows, fusion_rows = ([], [])
    for c, (name, sid, offset, w) in enumerate(examples):
        raw = w[:, 2, :]
        u = normalized_products(raw)
        ph0, ph2 = (unwrap_segments(raw), principal(u))
        if formats:
            ax0, ax2 = axes1[c]
        for p in range(4):
            if formats:
                kw = dict(color=PATH_COLORS[p], lw=1.1, alpha=0.9, label=f'Path {p + 1}')
                ax0.plot(FREQ_RAW, ph0[p], **kw)
                ax2.plot(FREQ_PRODUCT, ph2[p], linestyle='none', marker='.', ms=3.2, color=PATH_COLORS[p], alpha=0.85, label=f'Path {p + 1}')
            for k, f in enumerate(FREQ_RAW):
                phase_rows.append(dict(distance_m=d, label=LABELS[c], block=name, sample_id=sid, window_start=offset, frame_in_block=offset + 2, path=p + 1, frequency_MHz=int(f), raw_phase_wrapped_rad=float(principal(raw)[p, k]), raw_phase_unwrapped_rad=float(ph0[p, k]), product_phase_rad=float(ph2[p, k - 1]) if 1 <= k <= 77 else float('nan')))
        if formats:
            ax0.set_ylabel(f'{LABELS[c]}\nPhase (rad)')
            ax2.set_ylabel('Phase (rad)')
            ax2.set_ylim(-np.pi - 0.2, np.pi + 0.2)
            ax2.set_yticks([-np.pi, 0, np.pi], ['$-\\pi$', '0', '$\\pi$'])
        q, add, mul, ref, m = fusion(w[None])
        q, add, mul, ref = (q[0], add[0], mul[0], ref[0])
        amp, aa, ma = (np.abs(q), np.abs(add), np.abs(mul))
        if formats:
            a, b = axes2[c]
            for p in range(4):
                a.plot(FREQ_PRODUCT, amp[p], color=PATH_COLORS[p], alpha=0.3, lw=0.8, label=f'Path {p + 1}')
            a.plot(FREQ_PRODUCT, ref, color='#555555', ls='--', lw=1.5, label='Mean path magnitude')
            a.plot(FREQ_PRODUCT, aa, color=ADD_COLOR, lw=1.8, label='Additive fusion')
            a.plot(FREQ_PRODUCT, ma, color=MUL_COLOR, lw=1.8, label='Multiplicative fusion')
            b.plot(FREQ_PRODUCT, safe_ratio(aa, ref), color=ADD_COLOR, lw=1.4, label='Additive / reference')
            b.plot(FREQ_PRODUCT, safe_ratio(ma, ref), color=MUL_COLOR, lw=1.4, label='Multiplicative / reference')
            b.axhline(1, color='#555555', ls='--', lw=0.8)
            b.set_ylim(-0.035, 1.12)
            a.set_ylabel(f'{LABELS[c]}\nMagnitude')
            b.set_ylabel('Retention ratio')
            a.set_ylim(bottom=0)
            b.set_title(f"{LABELS[c]}: total retention {m['add_retention'][0]:.1%} / {m['mul_retention'][0]:.1%} (add / mul)", fontsize=9)
        for k, f in enumerate(FREQ_PRODUCT):
            fusion_rows.append(dict(distance_m=d, label=LABELS[c], block=name, sample_id=sid, window_start=offset, frequency_MHz=int(f), **{f'path{p + 1}_amplitude': float(amp[p, k]) for p in range(4)}, **{f'path{p + 1}_phase_rad': float(principal(q)[p, k]) for p in range(4)}, reference_magnitude=float(ref[k]), additive_magnitude=float(aa[k]), multiplicative_magnitude=float(ma[k]), additive_retention=float(safe_ratio(aa[k], ref[k])), multiplicative_retention=float(safe_ratio(ma[k], ref[k])), additive_phase_rad=float(principal(add)[k]), multiplicative_phase_rad=float(principal(mul)[k])))
    prefix = f'd{d:02.0f}m_example{index}'
    write_csv(folder / (prefix + '_phase.csv'), phase_rows)
    write_csv(folder / (prefix + '_fusion.csv'), fusion_rows)
    if not formats:
        return
    ymax = max((a.get_ylim()[1] for a in axes2[:, 0]))
    for a in axes2[:, 0]:
        a.set_ylim(0, ymax)
    for axes in (axes1, axes2):
        for ax in axes.flat:
            ax.set_xlim(2402, 2480)
            ax.xaxis.set_major_locator(MultipleLocator(20))
        for ax in axes[-1]:
            ax.set_xlabel('Frequency (MHz)')
    axes1[0, 0].set_title('Original CFR: 79 tones (unwrapped)')
    axes1[0, 1].set_title('Three-tone product: 77 tones (principal phase)')
    axes1[0, 0].legend(loc='best', ncol=2, fontsize=8, frameon=False)
    axes2[0, 0].set_title('Path and fused magnitudes')
    axes2[0, 0].legend(loc='best', ncol=2, fontsize=7.5, frameon=True)
    axes2[0, 1].legend(loc='lower right', fontsize=8, frameon=True)
    fig1.suptitle(f'{d:g} m | Measured CFR and second-order phase difference', fontsize=13)
    fig2.suptitle(f'{d:g} m | Additive vs multiplicative path fusion', fontsize=13)
    savefig(fig1, folder / (prefix + '_phase'), formats)
    savefig(fig2, folder / (prefix + '_fusion'), formats)

def summary_figures(dists, win_groups, hist, out, formats):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True, sharey=True, constrained_layout=True)
    for c in (0, 1):
        for metric, color, label in (('add_retention', ADD_COLOR, 'Additive'), ('mul_retention', MUL_COLOR, 'Multiplicative')):
            s = [summarize(win_groups[d, c][metric]) for d in dists]
            a = axes[c, 0]
            a.plot(dists, [r['median'] for r in s], '-o', color=color, lw=1.6, ms=4, label=label)
            a.fill_between(dists, [r['p25'] for r in s], [r['p75'] for r in s], color=color, alpha=0.13)
        s = [summarize(win_groups[d, c]['mul_gt_add_fraction']) for d in dists]
        axes[c, 1].plot(dists, [r['median'] for r in s], '-o', color='#007A59', lw=1.6, ms=4)
        axes[c, 1].fill_between(dists, [r['p25'] for r in s], [r['p75'] for r in s], color='#007A59', alpha=0.14)
        axes[c, 0].set_ylabel(f'{LABELS[c]}\nFraction')
    axes[0, 0].set_title('Fused magnitude / mean path magnitude')
    axes[0, 1].set_title('Tone fraction: multiplicative > additive')
    axes[0, 0].legend(frameon=False, loc='best')
    for a in axes.flat:
        a.set_ylim(0, 1.04)
        a.set_xticks(dists)
    for a in axes[-1]:
        a.set_xlabel('Distance (m)')
    fig.suptitle('All decision windows: median and interquartile range', fontsize=13)
    savefig(fig, out / 'all_distances_fusion_retention', formats)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True, sharey=True, constrained_layout=True)
    all_pct = {}
    for c in (0, 1):
        for k in (0, 1):
            counts = np.stack([hist[d, c][k] for d in dists])
            all_pct[c, k] = 100 * counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1)
    vmax = max((float(x.max()) for x in all_pct.values()))
    edges = np.r_[np.asarray(dists) - 0.5, dists[-1] + 0.5]
    for c in (0, 1):
        for k in (0, 1):
            a = axes[c, k]
            im = a.pcolormesh(BINS, edges, all_pct[c, k], cmap='viridis', vmin=0, vmax=vmax, shading='flat')
            a.set_yticks(dists)
            a.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], ['$-\\pi$', '$-\\pi/2$', '0', '$\\pi/2$', '$\\pi$'])
            a.grid(False)
            if k == 0:
                a.set_ylabel(f'{LABELS[c]} | Distance (m)')
            if c == 1:
                a.set_xlabel('Principal phase (rad)')
    axes[0, 0].set_title('Original CFR (wrapped)')
    axes[0, 1].set_title('Three-tone product')
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Valid phase observations per bin (%)')
    fig.suptitle('Measured phase distributions by distance and class', fontsize=13)
    savefig(fig, out / 'all_distances_phase_distributions', formats)

def analyze(payload, groups, out, formats, examples_per_class):
    examples_dir = out / 'per_distance'
    examples_dir.mkdir()
    phase_rows, win_rows, block_rows, summary_rows, example_rows = ([], [], [], [], [])
    win_groups = {}
    hist = {}
    phase_group = {}
    dists = sorted({g[0] for g in groups})
    h = payload['H_windows']
    for (d, c), block_group in sorted(groups.items()):
        vals = {m: [] for m in METRICS}
        pvals = {m: [] for m in PHASE_METRICS}
        hist[d, c] = np.zeros((2, len(BINS) - 1), dtype=np.int64)
        for name, ids in block_group:
            w = h[ids]
            frames = np.concatenate((w[0].transpose(1, 0, 2), w[1:, :, -1, :]), axis=0)
            ps, bh = phase_stats(frames)
            hist[d, c] += bh
            _, _, _, _, fs = fusion(w)
            for m in METRICS:
                vals[m].append(fs[m])
            for m in PHASE_METRICS:
                pvals[m].append(ps[m].reshape(-1))
            for j, sid in enumerate(ids):
                win_rows.append(dict(distance_m=d, label=LABELS[c], block=name, sample_id=int(sid), window_start=j, **{m: float(fs[m][j]) for m in METRICS}))
            for f in range(len(frames)):
                for p in range(4):
                    phase_rows.append(dict(distance_m=d, label=LABELS[c], block=name, frame_in_block=f, path=p + 1, **{m: float(ps[m][f, p]) for m in PHASE_METRICS}))
            for typ, md in (('fusion_window', fs), ('phase_frame_path', ps)):
                for m, v in md.items():
                    block_rows.append(dict(distance_m=d, label=LABELS[c], block=name, level=typ, metric=m, **summarize(v)))
        win_groups[d, c] = {m: np.concatenate(v) for m, v in vals.items()}
        phase_group[d, c] = {m: np.concatenate(v) for m, v in pvals.items()}
        for typ, data in (('fusion_window', win_groups[d, c]), ('phase_frame_path', phase_group[d, c])):
            for m, v in data.items():
                summary_rows.append(dict(distance_m=d, label=LABELS[c], n_blocks=len(block_group), level=typ, metric=m, **summarize(v)))
        print(f"{d:g}m {LABELS[c]}: {sum((len(ids) for _, ids in block_group))} windows; median retention add={summarize(win_groups[d, c]['add_retention'])['median']:.3f}, mul={summarize(win_groups[d, c]['mul_retention'])['median']:.3f}", flush=True)
    for d in dists:
        n = min(examples_per_class, len(groups[d, 0]), len(groups[d, 1]))
        for i in range(n):
            examples = []
            for c in (0, 1):
                g = groups[d, c]
                b = i if n > 1 else len(g) // 2
                name, ids = g[b]
                offset = len(ids) // 2
                sid = int(ids[offset])
                examples.append((name, sid, offset, h[sid]))
                example_rows.append(dict(distance_m=d, label=LABELS[c], example=i + 1, block=name, sample_id=sid, window_start=offset, center_frame=offset + 2, n_frames=5, selection='middle window; sorted block names; no metric selection'))
            plot_examples(d, i + 1, examples, examples_dir, formats)
    write_csv(out / 'fusion_by_window.csv', win_rows)
    write_csv(out / 'phase_by_unique_frame_path.csv', phase_rows)
    write_csv(out / 'summary_by_block.csv', block_rows)
    write_csv(out / 'summary_by_distance_class.csv', summary_rows)
    write_csv(out / 'example_selection.csv', example_rows)
    hist_rows = []
    for (d, c), counts in sorted(hist.items()):
        for k, name in enumerate(('raw_CFR79', 'triple_product77')):
            tot = int(counts[k].sum())
            for j, num in enumerate(counts[k]):
                hist_rows.append(dict(distance_m=d, label=LABELS[c], feature=name, bin_left_rad=BINS[j], bin_right_rad=BINS[j + 1], count=int(num), proportion=float(num / tot) if tot else float('nan')))
    write_csv(out / 'phase_histograms.csv', hist_rows)
    if formats:
        summary_figures(dists, win_groups, hist, out, formats)
    return dict(n_windows=len(win_rows), n_unique_frames=len(phase_rows) // 4, n_phase_frame_path_rows=len(phase_rows), n_blocks=sum(map(len, groups.values())), n_examples=len(example_rows))

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--measurements', type=Path, default=ROOT / 'data' / 'cs_measurements.npz')
    parser.add_argument('--raw-root', type=Path, default=None, help='Read the original IQ folder directly instead of the cache (read-only).')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--examples-per-class', type=int, choices=(1, 3), default=1)
    parser.add_argument('--formats', nargs='+', choices=('png', 'pdf', 'svg'), default=('png', 'pdf'))
    parser.add_argument('--data-only', action='store_true', help='Export statistics without rendering figures')
    args = parser.parse_args()
    if args.data_only:
        args.formats = []
    else:
        setup_plots()
    p, source_path = load_data(args)
    groups = group_blocks(p)
    source = source_fingerprint(p)
    out = args.out or ROOT / 'results' / 'signal_visualization'
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    audit = dict(status='running', data_source=source_path, source_fingerprint=source, label_map={'0': 'LOS', '1': 'NLOS'}, raw_shape=list(p['H_windows'].shape), preprocessing='three-tone conjugate product -> per-CFR L2 -> 5-frame mean -> 4-path magnitude GM with phase SUM (BCS_RGN); coherent mean (COHERENT_MEAN)', phase_stats='200 unique frames/block x 4 paths (not overlapping windows)', fusion_stats='all 196 original overlapping windows/block; no extra L2', example_selection='sorted block names; middle block per class or all 3; middle window; center frame', matches_paper_source=source == SOURCE, examples_per_class=args.examples_per_class, format=list(args.formats), numpy_version=np.__version__, matplotlib_version=matplotlib.__version__ if args.formats else None, note='Descriptive diagnostics only; not independent statistical replicates or extra classification experiment.')
    manifest = out / 'config.json'
    manifest.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    counts = analyze(p, groups, out, tuple(dict.fromkeys(args.formats)), args.examples_per_class)
    audit.update(counts, status='complete')
    manifest.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print('COMPLETE:', out, flush=True)
if __name__ == '__main__':
    main()
