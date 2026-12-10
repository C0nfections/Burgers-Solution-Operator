#!/usr/bin/env python3
"""Evaluate frozen Burgers models on test_locked.npz; no hyperparameter search.

Place beside operator_baselines.py, operator_deeponet.py, operator_pca_mlp.py.
Run after both neural-network validation experiments have finished.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits

from operator_baselines import refit_selected_and_predict, relative_l2_per_function
from operator_deeponet import DeepONet, predict as deep_predict, load_split
from operator_pca_mlp import predict_checkpoint as mlp_predict

ROOT = Path(__file__).resolve().parent
MODELS = ('PCR', 'ridge-PCR', 'PCA-MLP', 'DeepONet')
PAIRS = (('DeepONet', 'ridge-PCR'), ('PCA-MLP', 'ridge-PCR'),
         ('DeepONet', 'PCA-MLP'), ('ridge-PCR', 'PCR'))
SIZES = (50, 100, 200, 400, 800)
SEEDS = (4020, 4021, 4022, 4023, 4024)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b, label):
    require(np.array_equal(a, b), f'{label}: mismatch')


def close(a, b, label):
    # Allow small CPU/GPU and BLAS differences, not different models or datasets.
    if a.shape != b.shape or not np.allclose(a, b, rtol=1e-4, atol=2e-6):
        raise ValueError(f'{label}: cannot reproduce saved validation predictions; '
                         'check data, checkpoints, code and environment before test access')


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_details(path, sizes, seeds, models):
    df = pd.read_csv(path)
    keys = ['n_train', 'seed', 'model']
    require(not df.duplicated(keys).any(), f'{path}: duplicate runs')
    expected = {(n, s, m) for n in sizes for s in seeds for m in models}
    actual = set(df[keys].itertuples(index=False, name=None))
    require(expected <= actual, f'{path}: missing runs {sorted(expected - actual)}')
    return df.set_index(keys)


def predict_run(run, X, x, device):
    """No selection: refit deterministic linear models, reload neural weights."""
    preds = {}
    for name, settings in run['settings'].items():
        preds[name] = refit_selected_and_predict(run['Xt'], run['Yt'], X, settings)
    preds['DeepONet'] = deep_predict(run['deep'], X, x, run['xs'], run['ys'])
    preds['PCA-MLP'] = mlp_predict(run['mlp_path'], X, device=device)
    for name, pred in preds.items():
        require(pred.shape == (len(X), len(x)) and np.isfinite(pred).all(),
                f'{name}: invalid predictions')
    return preds


def prepare_runs(args, X, Y, x, ids, Xv, Yv, idv, device):
    """Verify all saved configurations and validation predictions BEFORE test access."""
    ddir, mdir = args.deep_results, args.mlp_results
    ddetails = load_details(ddir/'validation_details.csv', args.sizes, args.seeds,
                            ('PCR', 'ridge-PCR', 'DeepONet'))
    mdetails = load_details(mdir/'validation_details.csv', args.sizes, args.seeds, MODELS)
    row_by_id = {int(v): i for i, v in enumerate(ids)}
    require(len(row_by_id) == len(ids) and len(np.unique(idv)) == len(idv), 'Duplicate split IDs')
    runs, checks = [], []
    inputs = [ddir/'validation_details.csv', mdir/'validation_details.csv']
    for n in args.sizes:
        for seed in args.seeds:
            tag = f'N{n}_seed{seed}'
            dp, mp = ddir/f'{tag}_validation.npz', mdir/f'{tag}_validation.npz'
            dc, mc = ddir/'checkpoints'/f'{tag}.pt', mdir/'checkpoints'/f'{tag}.pt'
            inputs.extend([dp, mp, dc, mc])
            with np.load(dp) as d, np.load(mp) as m:
                for archive in (d, m):
                    for key, expected in [('sample_id', idv), ('x', x), ('X', Xv), ('Y', Yv)]:
                        same(archive[key], expected, f'{tag} {key}')
                train_ids = d['train_ids'].copy()
                same(m['train_ids'], train_ids, f'{tag} matched training IDs')
                require(train_ids.shape == (n,) and len(np.unique(train_ids)) == n,
                        f'{tag}: invalid training IDs')
                idx = np.array([row_by_id[int(v)] for v in train_ids])
                for name in ('PCR', 'ridge-PCR', 'DeepONet'):
                    same(d[name], m[name], f'{tag} {name} saved predictions')
                saved = {name: m[name].copy() for name in MODELS}
            deep = torch.load(dc, map_location='cpu', weights_only=True)
            mlp = torch.load(mc, map_location='cpu', weights_only=True)
            same(np.asarray(deep['train_ids']), train_ids, f'{tag} DeepONet checkpoint IDs')
            same(np.asarray(mlp['train_ids']), train_ids, f'{tag} PCA-MLP checkpoint IDs')
            require(deep['seed'] == seed, f'{tag}: DeepONet checkpoint seed mismatch')
            for checkpoint, row, label, keys in [
                (deep, ddetails.loc[(n, seed, 'DeepONet')], 'DeepONet', ('lr', 'epochs')),
                (mlp, mdetails.loc[(n, seed, 'PCA-MLP')], 'PCA-MLP',
                 ('lr', 'epochs', 'r_input', 'r_output'))]:
                for key in keys:
                    require(np.isclose(checkpoint[key], row[key], rtol=1e-10, atol=1e-12),
                            f'{tag} {label}: checkpoint {key} differs from selected configuration')
            net = DeepONet(deep['n_sensors'], deep['width'], deep['latent_dim']).to(device)
            net.load_state_dict(deep['state_dict'])
            net.eval()
            settings = {}
            for name in ('PCR', 'ridge-PCR'):
                row = ddetails.loc[(n, seed, name)]
                settings[name] = dict(model=name, r_input=int(row.r_input),
                                      r_output=int(row.r_output), alpha=float(row.alpha))
            run = dict(n=n, seed=seed, tag=tag, Xt=X[idx], Yt=Y[idx], train_ids=train_ids,
                       settings=settings, deep=net, xs=deep['x_scale'], ys=deep['y_scale'],
                       mlp_path=mc)
            predictions = predict_run(run, Xv, x, device)
            for name in MODELS:
                close(predictions[name], saved[name], f'{tag} {name}')
                score = float(relative_l2_per_function(predictions[name], Yv).mean())
                reported = float(mdetails.loc[(n, seed, name), 'validation_error'])
                require(np.isclose(score, reported, rtol=1e-4, atol=2e-6),
                        f'{tag} {name}: validation CSV mismatch')
                checks.append(dict(n_train=n, seed=seed, model=name, saved_error=reported,
                                   reproduced_error=score, max_abs_prediction_difference=float(
                                       np.max(np.abs(predictions[name]-saved[name])))))
            runs.append(run)
            print(f'Preflight {tag}: all four validation predictions verified', flush=True)
    return runs, checks, inputs


def paired_bootstrap(errors, sizes, seeds, ids, repetitions, seed):
    """Resample entire test functions, sharing indices across models and runs.

    Average over fixed seeds first; intervals are pointwise and conditional on
    the fitted models, not estimates of new-training-set uncertainty.
    """
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(repetitions, len(ids)))
    rows = []
    for n in sizes:
        pivot = errors[errors.n_train == n].pivot(index=['seed', 'sample_id'],
                                                  columns='model', values='error')
        pivot = pivot.reindex(pd.MultiIndex.from_product([seeds, ids], names=['seed', 'sample_id']))
        require(not pivot.isna().any().any(), f'N={n}: incomplete paired errors')
        for a, b in PAIRS:
            # One row per seed and one column per test function.
            differences = (pivot[a] - pivot[b]).to_numpy()
            differences = differences.reshape(len(seeds), len(ids))
            function_differences = differences.mean(axis=0)

            # Average the paired differences over resampled functions.
            bootstrap_means = function_differences[draws].mean(axis=1)
            lo, hi = np.quantile(bootstrap_means, [.025, .975])
            if hi < 0:
                interpretation = a
            elif lo > 0:
                interpretation = b
            else:
                interpretation = 'inconclusive'

            rows.append(dict(
                n_train=n, model_a=a, model_b=b,
                mean_difference=float(function_differences.mean()),
                ci_lower=float(lo), ci_upper=float(hi), n_test=len(ids),
                runs=len(seeds), bootstrap_reps=repetitions, bootstrap_seed=seed,
                interpretation=interpretation,
            ))
    return pd.DataFrame(rows)


def save_plots(out, summary, paired, x, X, Y, example, sizes):
    markers = {'PCR':'o', 'ridge-PCR':'s', 'PCA-MLP':'D', 'DeepONet':'^'}
    styles = {'PCR':'--', 'ridge-PCR':':', 'PCA-MLP':'-.', 'DeepONet':'-'}
    def learning(ax):
        for name in MODELS:
            g = summary[summary.model == name].sort_values('n_train')
            ax.errorbar(g.n_train, g['mean'], yerr=g.sd.fillna(0), marker=markers[name],
                        ls=styles[name], capsize=3, label=name, alpha=.9)
        ax.set(xlabel='Training pairs', ylabel='Mean relative L2 test error',
               title='Test error across runs (±1 run SD)')
        ax.set_xscale('log', base=2)
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    def difference(ax, a, b):
        g = paired[(paired.model_a == a) & (paired.model_b == b)].sort_values('n_train')
        ax.vlines(g.n_train, g.ci_lower, g.ci_upper, color='C0')
        ax.plot(g.n_train, g.mean_difference, 'o', color='C0')
        ax.axhline(0, ls='--', color='gray')
        ax.set_xscale('log', base=2)
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.set(xlabel='Training pairs', ylabel=f'{a} minus {b}', title='Paired difference (95% CI)')
        ax.grid(alpha=.25)
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(out/f'{name}.png', dpi=300)
        fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    learning(ax)
    finish(fig, 'test_learning_curves')
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    difference(ax, *PAIRS[0])
    finish(fig, 'paired_difference_ci')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    learning(axes[0])
    difference(axes[1], *PAIRS[0])
    finish(fig, 'final_key_figure')
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, pair in zip(axes.flat, PAIRS):
        difference(ax, *pair)
    finish(fig, 'all_paired_comparisons')
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(x, X[i], ':', color='gray', label='Initial condition')
        ax.plot(x, Y[i], color='black', linewidth=2, label='Numerical solution')
        for name in MODELS:
            ax.plot(x, example[name][i], ls=styles[name], label=name)
        ax.set(ylabel='u(x)', title=f'Fixed test example {i+1}')
        ax.grid(alpha=.25)
    axes[0].legend(ncol=2, fontsize=8)
    axes[-1].set_xlabel('Spatial position x')
    finish(fig, 'test_examples')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data')
    p.add_argument('--deep-results', type=Path, default=ROOT/'results'/'deeponet')
    p.add_argument('--mlp-results', type=Path, default=ROOT/'results'/'pca_mlp')
    p.add_argument('--out', type=Path, default=ROOT/'results'/'final_evaluation')
    p.add_argument('--sizes', nargs='+', type=int, default=list(SIZES))
    p.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    p.add_argument('--bootstrap-reps', type=int, default=10000)
    p.add_argument('--bootstrap-seed', type=int, default=4020)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--device', choices=['cpu','cuda','mps'], default='cpu')
    p.add_argument('--check-only', action='store_true', help='verify validation reproducibility without reading test data')
    args = p.parse_args()
    args.sizes = sorted(set(args.sizes))
    args.seeds = list(dict.fromkeys(args.seeds))
    require(args.bootstrap_reps >= 1000 and args.threads > 0, 'Use >=1000 bootstrap draws and positive threads')
    if not args.check_only and args.out.exists() and any(args.out.iterdir()):
        p.error('Output directory is not empty. Preserve previous results; choose a new --out for reproduction.')
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    X, Y, x, ids = load_split(args.data_dir, 'train')
    Xv, Yv, xv, idv = load_split(args.data_dir, 'validation')
    same(x, xv, 'train/validation grid')
    require(not np.intersect1d(ids, idv).size, 'Train/validation overlap')
    with threadpool_limits(limits=args.threads):
        runs, checks, inputs = prepare_runs(args, X, Y, x, ids, Xv, Yv, idv, device)
        if args.check_only:
            print('Preflight passed. Locked test set was not opened.')
            return
        # No test data is read until ALL model configurations pass preflight.
        test_path = args.data_dir/'test_locked.npz'
        with np.load(test_path) as d:
            Xt, Yt, xt, it = (d[k].copy() for k in ('X', 'Y', 'x', 'sample_id'))
        same(x, xt, 'test grid')
        require(Xt.shape == Yt.shape == (len(it), len(x)) and len(it) >= 2 and
                np.isfinite(Xt).all() and np.isfinite(Yt).all(), 'Invalid test data')
        require(len(np.unique(it)) == len(it) and not np.intersect1d(it, np.r_[ids,idv]).size,
                'Test IDs overlap or are duplicated')
        require(np.min(np.linalg.norm(Yt, axis=1)) > 1e-12, 'Test target has near-zero norm')
        args.out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(checks).to_csv(args.out/'validation_reproduction.csv', index=False)
        details, errors, predictions, train_ids = [], [], {}, {}
        for run in runs:
            n, seed, tag = run['n'], run['seed'], run['tag']
            pred = predict_run(run, Xt, x, device)
            train_ids[tag] = run['train_ids']
            for name in MODELS:
                e = relative_l2_per_function(pred[name], Yt)
                details.append(dict(n_train=n, seed=seed, model=name, test_error=float(e.mean()),
                                    median_test_error=float(np.median(e))))
                errors.extend(dict(n_train=n, seed=seed, model=name, sample_id=int(i), error=float(v))
                              for i, v in zip(it, e))
                predictions[f'{tag}_{name}'] = pred[name]
                print(f'{tag} {name:10s} test relative L2={e.mean():.6f}', flush=True)
            if n == args.sizes[-1] and seed == args.seeds[0]:
                example = pred
    details, errors = pd.DataFrame(details), pd.DataFrame(errors)
    summary = details.groupby(['n_train','model']).test_error.agg(mean='mean', sd='std', runs='count').reset_index()
    paired = paired_bootstrap(errors, args.sizes, args.seeds, it, args.bootstrap_reps, args.bootstrap_seed)
    for name, df in [('test_details', details), ('test_per_function', errors), ('test_summary', summary), ('paired_bootstrap', paired)]:
        df.to_csv(args.out/f'{name}.csv', index=False)
    np.savez_compressed(args.out/'test_predictions.npz', X=Xt, Y=Yt, x=x, sample_id=it,
                        **predictions, **{f'{k}_train_ids':v for k,v in train_ids.items()})
    save_plots(args.out, summary, paired, x, Xt, Yt, example, args.sizes)
    inputs.extend([args.data_dir/'train.npz', args.data_dir/'validation.npz', test_path,
                   Path(__file__).resolve(), ROOT/'operator_baselines.py', ROOT/'operator_deeponet.py', ROOT/'operator_pca_mlp.py'])
    for directory in (args.deep_results, args.mlp_results):
        if (directory/'config.json').exists():
            inputs.append(directory/'config.json')
    manifest = dict(arguments=vars(args), n_test=len(it), models=MODELS,
                    versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                                  sklearn=sklearn.__version__, torch=str(torch.__version__), matplotlib=matplotlib.__version__),
                    sha256={str(path.resolve()):sha256(path) for path in inputs},
                    inference='No hyperparameter search; fixed checkpoints and frozen linear settings.',
                    intervals='Pointwise percentile bootstrap over test functions, paired across all fixed seeds; not simultaneous and not training-set uncertainty.',
                    examples='First two test rows, largest training size, first specified seed.')
    (args.out/'evaluation_manifest.json').write_text(json.dumps(manifest, default=str, indent=2))
    print('\nTest summary:\n', summary.to_string(index=False))
    print('\nPrimary paired comparison:\n', paired[(paired.model_a=='DeepONet') & (paired.model_b=='ridge-PCR')].to_string(index=False))
    print(f'\nSaved final evaluation to {args.out}')


if __name__ == '__main__':
    main()
