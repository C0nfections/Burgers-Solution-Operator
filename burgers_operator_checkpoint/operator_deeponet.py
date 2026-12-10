#!/usr/bin/env python3
"""Train a data-driven DeepONet on the existing Burgers dataset.

Run beside operator_baselines.py and data/. No test files are opened.
Example: python operator_deeponet.py --sizes 800 --seeds 4020 --compare-baselines
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from operator_baselines import relative_l2_per_function, scan_models, refit_selected_and_predict

ROOT = Path(__file__).resolve().parent


def make_mlp(input_dim, width, latent_dim):
    """Two hidden layers, linear output (signed basis coefficients)."""
    return nn.Sequential(
        nn.Linear(input_dim, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, latent_dim),
    )


class DeepONet(nn.Module):
    """Cartesian-product DeepONet: one branch per function, one trunk per x."""
    def __init__(self, n_sensors=64, width=128, latent_dim=64):
        super().__init__()
        self.branch = make_mlp(n_sensors, width, latent_dim)
        self.trunk = make_mlp(2, width, latent_dim)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, u0, x):
        # u0: (batch, n_sensors); x: (n_query,) or (n_query, 1)
        # Periodic features encode x=0 and x=1 identically.
        x = x.reshape(-1, 1)
        coordinates = torch.cat((torch.sin(2 * torch.pi * x),
                                 torch.cos(2 * torch.pi * x)), dim=1)
        b = self.branch(u0)           # (batch, latent_dim)
        t = self.trunk(coordinates)   # (n_query, latent_dim)
        return b @ t.T + self.bias    # (batch, n_query)


def load_split(data_dir, split):
    # Keep the test set locked during training.
    if split not in ('train', 'validation'):
        raise ValueError('Only train and validation are allowed during development')
    with np.load(data_dir / f'{split}.npz') as d:
        X, Y, x, ids = (d[k].copy() for k in ('X', 'Y', 'x', 'sample_id'))
    if X.ndim != 2 or Y.shape != (len(X), len(x)) or X.shape[1] != len(x):
        raise ValueError('Unexpected dataset shapes')
    if not all(np.isfinite(v).all() for v in (X, Y, x)):
        raise ValueError('Nonfinite data')
    return X, Y, x, ids


def relative_l2_torch(pred, truth):
    return (torch.linalg.vector_norm(pred - truth, dim=1) /
            torch.linalg.vector_norm(truth, dim=1).clamp_min(1e-12))


def train_model(X, Y, x, *, width, latent_dim, lr, epochs, batch_size,
                seed, device, patience=40, monitor=None):
    """Fit on X,Y only; optional inner holdout selects the best epoch."""
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    # Scalar scaling retains the periodic structure and uses fitting data only.
    x_scale = max(float(np.std(X)), 1e-12)
    y_scale = max(float(np.std(Y)), 1e-12)
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)
    U, V, coords = tensor(X / x_scale), tensor(Y / y_scale), tensor(x)
    model = DeepONet(X.shape[1], width, latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    history, best_error, best_epoch, best_state = [], float('inf'), 0, None
    if monitor is not None:
        Um, Vm = tensor(monitor[0] / x_scale), tensor(monitor[1])
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in np.array_split(rng.permutation(len(U)),
                                    int(np.ceil(len(U) / batch_size))):
            idx = torch.as_tensor(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(U[idx], coords)
            loss = nn.functional.mse_loss(pred, V[idx])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        row = {'epoch': epoch, 'train_mse_scaled': total / len(U)}
        if monitor is not None:
            model.eval()
            with torch.no_grad():
                score = float(relative_l2_torch(model(Um, coords) * y_scale, Vm).mean())
            if not np.isfinite(score):
                raise FloatingPointError('Nonfinite validation error')
            row['inner_relative_l2'] = score
            if score < best_error:
                best_error, best_epoch = score, epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append(row)
        if monitor is not None and epoch - best_epoch >= patience:
            break
    if monitor is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    return model, x_scale, y_scale, best_epoch, best_error, history


@torch.no_grad()
def predict(model, X, x, x_scale, y_scale):
    model.eval()
    device = next(model.parameters()).device
    U = torch.as_tensor(X / x_scale, dtype=torch.float32, device=device)
    coords = torch.as_tensor(x, dtype=torch.float32, device=device)
    return (model(U, coords) * y_scale).cpu().numpy()


def fit_deeponet(X, Y, x, args, seed, device):
    """Select LR and epoch on an inner split, then refit on all N functions."""
    order = np.random.default_rng(seed + 10000).permutation(len(X))
    n_holdout = max(1, round(0.2 * len(X)))
    hold, fit = order[:n_holdout], order[n_holdout:]
    candidates, histories = [], []
    for lr in args.lrs:
        _, _, _, epoch, error, history = train_model(
            X[fit], Y[fit], x, width=args.width, latent_dim=args.latent_dim,
            lr=lr, epochs=args.epochs, batch_size=args.batch_size, seed=seed,
            device=device, patience=args.patience, monitor=(X[hold], Y[hold]))
        candidates.append((error, lr, epoch))
        histories.extend(dict(row, stage='inner', lr=lr) for row in history)
    inner_error, lr, epoch = min(candidates)
    # Reuse the selected number of epochs when refitting on all N examples.
    model, xs, ys, _, _, history = train_model(
        X, Y, x, width=args.width, latent_dim=args.latent_dim, lr=lr,
        epochs=epoch, batch_size=args.batch_size, seed=seed, device=device)
    histories.extend(dict(row, stage='refit', lr=lr) for row in history)
    return model, xs, ys, lr, epoch, inner_error, histories


def fit_linear_baselines(X, Y, X_eval):
    """Reproduce uploaded baseline's five-fold rank/alpha selection per subset."""
    scores = {}
    for fit, hold in KFold(n_splits=5, shuffle=True, random_state=4020).split(X):
        _, _, candidates = scan_models(X[fit], Y[fit], X[hold], Y[hold])
        for c in candidates:
            key = (c['model'], c['r_input'], c['r_output'], c['alpha'])
            scores.setdefault(key, []).append((c['validation_error'], len(hold)))
    result = {}
    for name in ('PCR', 'ridge-PCR'):
        def criterion(key):
            errs, weights = zip(*scores[key])
            return np.average(errs, weights=weights), key[1], key[2], key[3]
        key = min((k for k in scores if k[0] == name), key=criterion)
        selected = dict(model=name, r_input=key[1], r_output=key[2], alpha=key[3])
        result[name] = (refit_selected_and_predict(X, Y, X_eval, selected), selected)
    return result


def save_plots(out, details, x, Xv, Yv, example_predictions, histories):
    summary = details.groupby(['n_train', 'model'])['validation_error'].agg(
        mean='mean', sd='std', runs='count').reset_index()
    summary.to_csv(out / 'validation_summary.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in summary.groupby('model'):
        ax.errorbar(group.n_train, group['mean'], yerr=group.sd.fillna(0),
                    marker='o', capsize=3, label=name)
    sizes = sorted(details.n_train.unique())
    ax.set_xscale('log', base=2)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.set(xlabel='Number of training functions', ylabel='Mean relative L2 error',
           title='Validation learning curves (±1 run SD when available)')
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'validation_learning_curves.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(x, Xv[i], ':', label='Initial condition')
        ax.plot(x, Yv[i], label='Solver truth', linewidth=2)
        for name, pred in example_predictions.items():
            ax.plot(x, pred[i], '--', label=name)
        ax.set(ylabel='u(x)', title=f'Validation function {i+1}')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel('x')
    fig.tight_layout()
    fig.savefig(out / 'validation_examples.png', dpi=180)
    plt.close(fig)
    h = pd.DataFrame(histories)
    fig, ax = plt.subplots(figsize=(7, 4))
    for lr, g in h[h.stage == 'inner'].groupby('lr'):
        ax.plot(g.epoch, g.inner_relative_l2, label=f'LR={lr:g}')
    ax.set(xlabel='Epoch', ylabel='Inner holdout mean relative L2 error',
           title='DeepONet tuning history (largest N, first seed)')
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out / 'inner_training_history.png', dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data')
    p.add_argument('--out', type=Path, default=ROOT/'results'/'deeponet')
    p.add_argument('--sizes', nargs='+', type=int, default=[50,100,200,400,800])
    p.add_argument('--seeds', nargs='+', type=int, default=[4020,4021,4022,4023,4024])
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--latent-dim', type=int, default=64)
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--patience', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lrs', nargs='+', type=float, default=[1e-3,3e-4])
    p.add_argument('--device', choices=['cpu','cuda','mps','auto'], default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--compare-baselines', action='store_true')
    args = p.parse_args()
    if min(args.width,args.latent_dim,args.epochs,args.patience,args.batch_size,args.threads) < 1 or min(args.lrs) <= 0:
        p.error('Positive hyperparameters required')
    torch.set_num_threads(args.threads)
    dev = args.device
    if dev == 'auto':
        dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    device = torch.device(dev)
    X, Y, x, ids = load_split(args.data_dir, 'train')
    Xv, Yv, xv, idv = load_split(args.data_dir, 'validation')
    if not np.array_equal(x,xv) or np.intersect1d(ids,idv).size:
        raise ValueError('Grid mismatch or train/validation ID overlap')
    sizes, seeds = sorted(set(args.sizes)), list(dict.fromkeys(args.seeds))
    if min(sizes) < 2 or max(sizes) > len(X) or (args.compare_baselines and min(sizes) < 40):
        p.error('Invalid sizes; baseline CV requires at least 40 functions')
    out = args.out
    if out.exists() and any(out.iterdir()):
        p.error(f'{out} is not empty; use --out with a new directory to avoid overwriting results')
    out.mkdir(parents=True, exist_ok=True)
    (out/'checkpoints').mkdir(exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    details, errors, history_rows = [], [], []
    example_predictions, example_history = {}, []
    for n in sizes:
        for seed in seeds:
            # Nested subsets: the same permutation prefix for each training size.
            if n == len(X):
                idx = np.arange(len(X))
            else:
                rng = np.random.default_rng(seed)
                idx = rng.permutation(len(X))[:n]
            Xt, Yt = X[idx], Y[idx]
            t0 = time.perf_counter()
            model, xs, ys, lr, epoch, inner, history = fit_deeponet(Xt,Yt,x,args,seed,device)
            seconds = time.perf_counter()-t0
            pred = predict(model,Xv,x,xs,ys)
            tag = f'N{n}_seed{seed}'
            torch.save({'state_dict': {k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'n_sensors': X.shape[1], 'width': args.width, 'latent_dim': args.latent_dim,
                        'x_scale':xs, 'y_scale':ys, 'lr':lr, 'epochs':epoch,
                        'train_ids': ids[idx].tolist(), 'seed':seed}, out/'checkpoints'/f'{tag}.pt')
            preds = {'DeepONet':pred}
            extra = {'DeepONet': dict(lr=lr, epochs=epoch, inner_error=inner, train_seconds=seconds)}
            if args.compare_baselines:
                with threadpool_limits(limits=args.threads):
                    baseline = fit_linear_baselines(Xt,Yt,Xv)
                for name,(pr, settings) in baseline.items():
                    preds[name] = pr
                    extra[name] = {k:v for k,v in settings.items() if k != 'model'}
            for name, pr in preds.items():
                e = relative_l2_per_function(pr,Yv)
                details.append(dict(n_train=n, seed=seed, model=name,
                                    validation_error=float(e.mean()), **extra[name]))
                errors.extend(dict(n_train=n,seed=seed,model=name,sample_id=int(i),error=float(v))
                              for i,v in zip(idv,e))
                print(f'N={n:4d} seed={seed} {name:10s} validation relative L2={e.mean():.5f}', flush=True)
            np.savez_compressed(out/f'{tag}_validation.npz', sample_id=idv, x=x, X=Xv,Y=Yv,
                                train_ids=ids[idx], **preds)
            history_rows.extend(dict(row,n_train=n,seed=seed) for row in history)
            if n == sizes[-1] and seed == seeds[0]:
                example_predictions, example_history = preds, history
            # Save incrementally so completed runs survive interruptions.
            pd.DataFrame(details).to_csv(out/'validation_details.csv',index=False)
            pd.DataFrame(errors).to_csv(out/'validation_per_function.csv',index=False)
            pd.DataFrame(history_rows).to_csv(out/'training_history.csv',index=False)
    save_plots(out,pd.DataFrame(details),x,Xv,Yv,example_predictions,example_history)
    print(f'Saved results to {out}. Locked test set was not opened.')


if __name__ == '__main__':
    main()
