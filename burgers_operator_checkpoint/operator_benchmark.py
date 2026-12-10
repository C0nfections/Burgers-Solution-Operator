#!/usr/bin/env python3
"""CPU cost benchmark for frozen Burgers models; no test-set access or retuning of final models.

Run beside the four operator_*.py scripts, after final evaluation.
Default: N=800, five original seeds; timed fixed-configuration refits and
warm inference. --include-tuning also repeats the original searches for timing.
All inference queries come from validation; test errors are read from the
existing final evaluation CSV only. Nothing in existing results is overwritten.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits, threadpool_info

import operator_baselines as base
import operator_deeponet as deep
import operator_pca_mlp as mlp
from operator_final_evaluation import prepare_runs, close, require, sha256

ROOT = Path(__file__).resolve().parent
MODELS = ('PCR', 'ridge-PCR', 'PCA-MLP', 'DeepONet')
SOLVER = 'Numerical solver'


def linear_fit(X, Y, settings):
    # Identical fit to refit_selected_and_predict: fit full PCA bases, regress
    # all 32 output scores, retain the selected output rank at prediction.
    px, py, zx, _, zy = base.fit_pca_scores(X, Y, X[:1])
    ri, ro = settings['r_input'], settings['r_output']
    reg = (LinearRegression() if settings['model'] == 'PCR' else
           Ridge(alpha=settings['alpha'], solver='svd'))
    reg.fit(zx[:, :ri], zy)
    def predict(A):
        return py.mean_ + reg.predict(px.transform(A)[:, :ri])[:, :ro] @ py.components_[:ro]
    return predict


def linear_search(X, Y, name):
    """Standalone model-specific CV cost; no shared work between PCR and ridge."""
    scores = {}
    alphas = (0.,) if name == 'PCR' else (1e-6, 1e-4, 1e-2, 1., 100.)
    for fit, hold in KFold(n_splits=5, shuffle=True, random_state=4020).split(X):
        _, py, zf, zh, zy = base.fit_pca_scores(X[fit], Y[fit], X[hold])
        for ri in (2, 4, 6, 8, 10):
            for alpha in alphas:
                reg = LinearRegression() if name == 'PCR' else Ridge(alpha=alpha, solver='svd')
                reg.fit(zf[:, :ri], zy)
                pr = reg.predict(zh[:, :ri])
                for ro in (4, 8, 12, 16, 24, 32):
                    pred = py.mean_ + pr[:, :ro] @ py.components_[:ro]
                    e = base.relative_l2_per_function(pred, Y[hold]).mean()
                    scores.setdefault((ri, ro, alpha), []).append((e, len(hold)))
    def criterion(k):
        e, w = zip(*scores[k])
        return (np.average(e, weights=w), *k)
    ri, ro, alpha = min(scores, key=criterion)
    return dict(r_input=ri, r_output=ro, alpha=alpha)


def neural_search(X, Y, x, cfg, seed, name, device):
    """Time only inner search (not refit); discard newly selected settings."""
    order = np.random.default_rng(seed + 10000).permutation(len(X))
    h = max(1, round(.2*len(X)))
    hold, fit = order[:h], order[h:]
    common = dict(width=cfg.width, epochs=cfg.epochs, batch_size=cfg.batch_size,
                  seed=seed, device=device, patience=cfg.patience,
                  monitor=(X[hold], Y[hold]))
    candidates = []
    if name == 'DeepONet':
        for lr in cfg.lrs:
            _, _, _, ep, err, _ = deep.train_model(X[fit], Y[fit], x,
                latent_dim=cfg.latent_dim, lr=lr, **common)
            candidates.append((err, lr, ep))
        _, lr, ep = min(candidates)
        return dict(lr=lr, epochs=ep)
    for ro in cfg.r_outputs:
        for lr in cfg.lrs:
            _, _, _, _, _, ep, err, _ = mlp.train_model(X[fit], Y[fit],
                r_input=cfg.r_input, r_output=ro, lr=lr, **common)
            candidates.append((err, ro, lr, ep))
    _, ro, lr, ep = min(candidates, key=lambda c: (c[0], c[1], c[2]))
    return dict(r_output=ro, lr=lr, epochs=ep, r_input=cfg.r_input)


def mlp_loaded(c, device):
    net = deep.make_mlp(c['r_input'], c['width'], c['r_output']).to(device)
    net.load_state_dict(c['state_dict'])
    net.eval()
    xm, xb = c['x_mean'].numpy(), c['x_basis'].numpy()
    ym, yb = c['y_mean'].numpy(), c['y_basis'].numpy()
    @torch.no_grad()
    def predict(A):
        z = (A-xm) @ xb.T / c['x_scale']
        out = net(torch.as_tensor(z, dtype=torch.float32, device=device)).cpu().numpy()
        return (out*c['y_scale']) @ yb + ym
    return predict


def solver_predict(A, cfg):
    # The original inputs are 5-mode Fourier functions sampled on a periodic
    # grid. Zero-padding their Fourier coefficients recovers the 256-grid
    # initial condition from the same 64 values available to the ML models.
    # The input Nyquist frequency is zero for this distribution.
    m, n = A.shape[1], cfg['n_solver']
    coeff = np.fft.rfft(A, axis=1)
    if m % 2 == 0:
        coeff[:, -1] *= .5  # split the real Nyquist mode for interpolation
    initial = np.fft.irfft(coeff, n=n, axis=1)*(n/m)
    Y, _ = base.solve_burgers(initial, cfg['viscosity'], cfg['final_time'], cfg['cfl'])
    return Y[:, ::n//m]


def timed_call(fn):
    start = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - start
    return result, elapsed


def latency(fn, A, repeats, target):
    """Median of repeated warm wall-clock timings; calibrate calls per repeat."""
    fn(A)  # warm-up, not timed
    _, pilot = timed_call(lambda: fn(A))
    estimated_calls = int(target / max(pilot, 1e-9))
    loops = max(1, min(2000, estimated_calls))
    vals = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(loops):
            fn(A)
        vals.append((time.perf_counter()-start)/loops)
    return np.asarray(vals), loops


def fit_neural_again(name, run, c, cfg, x, device):
    # Timing-only refit using frozen LR/epochs; do not use this model for
    # inference, replace a checkpoint or update the final evaluation.
    common = dict(width=c['width'], lr=c['lr'], epochs=int(c['epochs']),
                  batch_size=cfg.batch_size, seed=run['seed'], device=device,
                  patience=cfg.patience)
    if name == 'DeepONet':
        return deep.train_model(run['Xt'], run['Yt'], x, latent_dim=c['latent_dim'], **common)
    return mlp.train_model(run['Xt'], run['Yt'], r_input=c['r_input'],
                           r_output=c['r_output'], **common)


def save_figures(out, summary, batch_size, n, tuning):
    def save(fig, stem):
        fig.tight_layout()
        fig.savefig(out/f'{stem}.png', dpi=300)
        fig.savefig(out/f'{stem}.pdf', bbox_inches='tight')
        plt.close(fig)
    learned = summary.set_index('model').loc[list(MODELS)]
    allm = summary.set_index('model').loc[[SOLVER, *MODELS]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    pos = np.arange(len(MODELS))
    if tuning:
        ax.bar(pos-.18, learned.search_seconds_median, .36, label='Hyperparameter search')
        ax.bar(pos+.18, learned.refit_seconds_median, .36, label='Frozen refit')
        ax.legend()
    else:
        ax.bar(pos, learned.refit_seconds_median, .55, label='Frozen refit')
    ax.set_yscale('log')
    ax.set_xticks(pos, MODELS)
    ax.set(ylabel='Wall-clock seconds (log scale)', title=f'Training cost at N={n} (median across runs)')
    ax.grid(axis='y', alpha=.25)
    save(fig, 'training_time_comparison')
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pos = np.arange(len(allm))
    ax.bar(pos-.18, allm.single_ms_per_function, .36, label='Single query latency')
    ax.bar(pos+.18, allm.batch_ms_per_function, .36, label=f'Batch of {batch_size}: time / function')
    ax.set_yscale('log')
    ax.set_xticks(pos, allm.index, rotation=12)
    ax.set(ylabel='Milliseconds per function (log scale)', title='Warm CPU inference cost')
    ax.legend()
    ax.grid(axis='y', alpha=.25)
    save(fig, 'inference_time_comparison')
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, row in learned.iterrows():
        ax.scatter(row.single_ms_per_function, row.mean_test_error, s=65, label=name)
    ax.set_xscale('log')
    ax.set(xlabel='Single-query latency (ms, log scale)',
        ylabel='Mean relative L2 test error', title=f'Accuracy vs. inference cost (N={n})')
    ax.legend()
    ax.grid(alpha=.25)
    save(fig, 'accuracy_runtime_tradeoff')


def summarize_timings(detail, test):
    """Aggregate run medians and attach the previously measured test errors."""
    summary = detail.groupby('model',sort=False).agg(
        runs=('seed','size'),refit_seconds_median=('refit_seconds','median'),
        search_seconds_median=('search_seconds','median'),
        single_ms_per_function=('single_ms_per_function','median'),
        single_ms_run_sd=('single_ms_per_function','std'),
        batch_ms_per_function=('batch_ms_per_function','median'),
        batch_ms_run_sd=('batch_ms_per_function','std'),
        batch_ms_per_call=('batch_ms_per_call','median')).reset_index()
    summary = summary.merge(test.groupby('model').test_error.mean().rename('mean_test_error'),on='model',how='left')
    for kind in ('single','batch'):
        col=f'{kind}_ms_per_function'
        summary[f'{kind}_speedup_vs_solver'] = summary.loc[summary.model==SOLVER,col].iloc[0]/summary[col]
    summary['training_plus_search_seconds_median'] = summary.model.map(
        detail.assign(total=detail.refit_seconds+detail.search_seconds).groupby('model').total.median())
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data')
    p.add_argument('--deep-results', type=Path, default=ROOT/'results'/'deeponet')
    p.add_argument('--mlp-results', type=Path, default=ROOT/'results'/'pca_mlp')
    p.add_argument('--final-results', type=Path, default=ROOT/'results'/'final_evaluation')
    p.add_argument('--out', type=Path, default=ROOT/'results'/'benchmark')
    p.add_argument('--size', type=int, default=800)
    p.add_argument('--seeds', type=int, nargs='+', default=[4020,4021,4022,4023,4024])
    p.add_argument('--batch-size', type=int, default=32, help='Inference batch size, not training batch size')
    p.add_argument('--repeats', type=int, default=7, help='Timing repetitions per inference configuration')
    p.add_argument('--refit-repeats', type=int, default=1, help='Timing repeats per frozen training run')
    p.add_argument('--target-seconds', type=float, default=.05, help='Approximate minimum duration per inference timing repeat')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--include-tuning', action='store_true', help='Also repeat the original inner searches for timing only')
    args = p.parse_args()
    args.sizes = [args.size]
    args.seeds = list(dict.fromkeys(args.seeds))
    require(args.size >= 40 and min(args.batch_size,args.repeats,args.refit_repeats,args.threads) >= 1 and args.target_seconds > 0,
            'Invalid timing configuration')
    if args.out.exists() and any(args.out.iterdir()):
        p.error('Choose an empty --out directory to preserve results')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = torch.device('cpu')
    dc = SimpleNamespace(**json.loads((args.deep_results/'config.json').read_text()))
    mc = SimpleNamespace(**json.loads((args.mlp_results/'config.json').read_text()))
    cfg = json.loads((args.data_dir/'manifest.json').read_text())['config']
    X,Y,x,ids = deep.load_split(args.data_dir,'train')
    Xv,Yv,xv,idv = deep.load_split(args.data_dir,'validation')
    require(np.array_equal(x,xv) and not np.intersect1d(ids,idv).size, 'Invalid train/validation splits')
    require(args.batch_size <= len(Xv), 'Inference batch size exceeds validation set')
    require(cfg['n_solver'] % len(x) == 0 and cfg['n_solver'] > len(x) and
            cfg['n_fourier_modes'] < len(x)/2, 'Solver interpolation requires resolved Fourier inputs')
    test = pd.read_csv(args.final_results/'test_details.csv')
    test = test[(test.n_train==args.size) & test.seed.isin(args.seeds)]
    require(not test.duplicated(['seed','model']).any() and
            set(test[['seed','model']].itertuples(index=False,name=None))=={(s,m) for s in args.seeds for m in MODELS},
            'Final test CSV does not contain exactly the requested runs')
    require(np.isfinite(test.test_error).all(), 'Invalid saved test errors')
    rows, timing_rows, searches = [], [], []
    queries = {'single':Xv[:1], 'batch':Xv[:args.batch_size]}
    def measure(name, seed, fn, fit_time=np.nan, search_time=np.nan):
        row = dict(n_train=args.size, seed=seed, model=name, refit_seconds=fit_time, search_seconds=search_time)
        for kind,A in queries.items():
            vals, loops = latency(fn,A,args.repeats,args.target_seconds)
            row[f'{kind}_ms_per_function'] = float(np.median(vals)*1000/len(A))
            row[f'{kind}_ms_per_call'] = float(np.median(vals)*1000)
            timing_rows.extend(dict(model=name,seed=seed,mode=kind,repeat=i+1,queries=len(A),calls=loops,
                                    seconds_per_call=v) for i,v in enumerate(vals))
        rows.append(row)
        print(f'{name:16s} seed={seed}: refit={fit_time:.4g}s, single={row["single_ms_per_function"]:.5g}ms, '
              f'batch/function={row["batch_ms_per_function"]:.5g}ms',flush=True)
    with threadpool_limits(limits=args.threads):
        runs, checks, inputs = prepare_runs(args,X,Y,x,ids,Xv,Yv,idv,device)
        args.out.mkdir(parents=True,exist_ok=True)
        # Check the solver starts from the correct resolved input and reproduces
        # numerical labels on the fixed batch (time-step sequence can differ).
        solver_error = float(base.relative_l2_per_function(solver_predict(queries['batch'],cfg),Yv[:args.batch_size]).mean())
        require(solver_error < .01, f'Solver mismatch on benchmark queries: {solver_error:g}')
        measure(SOLVER, -1, lambda A: solver_predict(A,cfg))
        # Warm PyTorch optimizer infrastructure outside timings.
        warm = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(warm.parameters(), lr=.001)
        warm(torch.ones((2, 2))).square().mean().backward()
        opt.step()
        del warm, opt
        for run in runs:
            seed,tag = run['seed'],run['tag']
            d = torch.load(args.deep_results/'checkpoints'/f'{tag}.pt',map_location='cpu',weights_only=True)
            m = torch.load(run['mlp_path'],map_location='cpu',weights_only=True)
            for name in MODELS:
                if name in run['settings']:
                    frozen = run['settings'][name]
                    fit_fn = lambda: linear_fit(run['Xt'],run['Yt'],frozen)
                    fn = fit_fn()  # separate inference setup, not timed
                    search_fn = lambda: linear_search(run['Xt'],run['Yt'],name)
                else:
                    c,conf = (d,dc) if name=='DeepONet' else (m,mc)
                    frozen = {k:c[k] for k in ('lr','epochs')}
                    if name=='PCA-MLP':
                        frozen.update(r_input=c['r_input'],r_output=c['r_output'])
                    fit_fn = lambda: fit_neural_again(name,run,c,conf,x,device)
                    fn = (lambda A: deep.predict(run['deep'],A,x,run['xs'],run['ys'])) if name=='DeepONet' else mlp_loaded(m,device)
                    search_fn = lambda: neural_search(run['Xt'],run['Yt'],x,conf,seed,name,device)
                with np.load(args.mlp_results/f'{tag}_validation.npz') as saved:
                    close(fn(Xv),saved[name],f'{tag} benchmark {name}')
                # Warm optimizer/BLAS initialization is outside measured refits:
                # preflight and the tiny Adam step above have initialized libraries.
                fit_times = []
                for rep in range(args.refit_repeats):
                    _,seconds = timed_call(fit_fn)
                    fit_times.append(seconds)
                    timing_rows.append(dict(model=name,seed=seed,mode='refit',repeat=rep+1,queries=0,calls=1,seconds_per_call=seconds))
                search_seconds = np.nan
                if args.include_tuning:
                    chosen,search_seconds = timed_call(search_fn)
                    match = all(np.isclose(chosen[k],frozen[k],rtol=1e-10,atol=1e-12) for k in chosen)
                    searches.append(dict(model=name,seed=seed,seconds=search_seconds,selection_matches=bool(match),
                                         rerun_selection=json.dumps(chosen),frozen_selection=json.dumps(frozen)))
                measure(name,seed,fn,float(np.median(fit_times)),search_seconds)
                pd.DataFrame(rows).to_csv(args.out/'benchmark_details.csv',index=False)
                pd.DataFrame(timing_rows).to_csv(args.out/'timing_repetitions.csv',index=False)
                if searches:
                    pd.DataFrame(searches).to_csv(args.out/'search_details.csv',index=False)
        threads = threadpool_info()
    detail = pd.DataFrame(rows)
    summary = summarize_timings(detail, test)
    summary.to_csv(args.out/'benchmark_summary.csv',index=False)
    pd.DataFrame(checks).to_csv(args.out/'validation_reproduction.csv',index=False)
    save_figures(args.out,summary,args.batch_size,args.size,args.include_tuning)
    inputs.extend([args.data_dir/'manifest.json',args.data_dir/'train.npz',args.data_dir/'validation.npz',
                   args.final_results/'test_details.csv',args.deep_results/'config.json',args.mlp_results/'config.json',
                   Path(__file__),ROOT/'operator_baselines.py',ROOT/'operator_deeponet.py',ROOT/'operator_pca_mlp.py',ROOT/'operator_final_evaluation.py'])
    manifest = dict(arguments=vars(args),platform=platform.platform(),processor=platform.processor(),machine=platform.machine(),
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,torch=str(torch.__version__),matplotlib=matplotlib.__version__),
        threadpools=threads, solver_validation_discrepancy=solver_error, hashes={str(v):sha256(v) for v in inputs},
        policy='Validation queries only. Test errors copied from final evaluation CSV. No test NPZ access, no checkpoint changes.',
        timing='CPU wall clock. Excludes checkpoint I/O, imports and warm-up for inference; includes input scaling, PCA, tensor conversion and reconstruction. Solver includes periodic Fourier interpolation and downsampling. Median within repeats then across seeds. Frozen refit includes preprocessing and optimizer creation; excludes search, dataset generation, file writes. Search is optional, standalone per method, and excludes final refit. Search results never change frozen settings. Training batch sizes come from original configs.',
        limitations='Only fixed first validation query and first validation batch timed; timings are hardware- and workload-specific. PDE solver serves as numerical reference, not exact ground truth. Solver time depends on input and batch. Training-data simulation cost excluded. No uncertainty claim from timing repetitions.')
    (args.out/'benchmark_manifest.json').write_text(json.dumps(manifest,default=str,indent=2))
    print('\nBenchmark summary:\n',summary.to_string(index=False))
    print(f'\nSaved benchmark to {args.out}. Test dataset not opened.')


if __name__=='__main__':
    main()
