"""Run each training protocol in a fresh interpreter."""
from experiments import results
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ('run-dir', 'measurements', 'split-dir', 'device', 'cpu-threads', 'fold',
           'epochs', 'min-epochs', 'patience', 'min-delta')


def run(groups):
    names = [m for methods in groups.values() for m in methods]
    p = argparse.ArgumentParser(description='Run all ablations or select a subset.')
    p.add_argument('--method', nargs='+', choices=names, type=str.upper)
    p.add_argument('--out', type=Path, help='Separate subdirectories for multiple protocols')
    p.add_argument('--dry-run', action='store_true', help='Print commands without training')
    p.add_argument('--main-dir', type=Path)
    p.add_argument('--a-only-dir', type=Path)
    for key in OPTIONS:
        if key == 'fold':
            p.add_argument('--fold', nargs='+', type=int, choices=range(1, 11))
        else:
            p.add_argument('--' + key)
    args = p.parse_args()
    selected = args.method or names
    jobs = {g: [m for m in methods if m in selected] for g, methods in groups.items()
            if set(methods).intersection(selected)}
    if args.a_only_dir and 'hpd_only' in jobs:
        if args.method:
            p.error('Cannot train HPD_ONLY and reuse --a-only-dir together')
        del jobs['hpd_only']
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT), env.get('PYTHONPATH'))))
    root = (args.out or results.ROOT / 'ablations').resolve()
    if not args.dry_run and root.exists() and any(root.iterdir()):
        p.error(f'Output exists: {root}. Choose a fresh --out directory.')
    for group, methods in jobs.items():
        cmd = [sys.executable, '-m', 'experiments.' + group]
        if group != 'hpd_only':
            cmd.extend(['--method', *methods])
        for key in OPTIONS:
            v = getattr(args, key.replace('-', '_'))
            if v is not None:
                cmd.extend(['--' + key, *map(str, v if isinstance(v, list) else [v])])
        cmd.extend(['--out', str(root)])
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, env=env, check=True)

    if not args.dry_run:
        results.combine(root, jobs, args.main_dir, args.a_only_dir)
        print('Completed:', root)
