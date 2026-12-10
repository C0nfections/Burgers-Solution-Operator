#!/usr/bin/env python3
"""PCA-MLP for Burgers' equation, matched to an existing DeepONet run.

Place next to operator_deeponet.py and operator_baselines.py. Reads only
train/validation data and existing validation predictions. No test access.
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
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from operator_deeponet import load_split, make_mlp
from operator_baselines import relative_l2_per_function

ROOT = Path(__file__).resolve().parent


def fit_transform(X, Y, r_input, r_output):
    """Fit both PCA bases and scalar normalizers on fitting functions only."""
    px = PCA(n_components=r_input, svd_solver='full')
    py = PCA(n_components=r_output, svd_solver='full')
    zx = px.fit_transform(X)
    zy = py.fit_transform(Y)
    # One scale per score matrix, not whitening individual PCs. This preserves
    # the relative importance of output modes in the squared-error objective.
    xs = max(float(np.std(X)), 1e-12)
    ys = max(float(np.std(Y)), 1e-12)
    return px, py, zx / xs, zy / ys, xs, ys


def train_model(X, Y, *, r_input, r_output, width, lr, epochs, batch_size,
                seed, device, patience, monitor=None):
    """Train MLP on PCA coefficients; monitor in physical solution space."""
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    px, py, zx, zy, xs, ys = fit_transform(X, Y, r_input, r_output)
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)
    U, V = tensor(zx), tensor(zy)
    model = make_mlp(r_input, width, r_output).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    best_error, best_epoch, best_state = float('inf'), 0, None
    history = []
    if monitor is not None:
        Um = tensor(px.transform(monitor[0]) / xs)
        basis, mean = tensor(py.components_), tensor(py.mean_)
        truth = tensor(monitor[1])
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in np.array_split(rng.permutation(len(U)),
                                    int(np.ceil(len(U) / batch_size))):
            idx = torch.as_tensor(batch, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(U[idx]), V[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        row = dict(epoch=epoch, train_mse_scaled=total / len(U))
        if monitor is not None:
            model.eval()
            with torch.no_grad():
                pred = (model(Um) * ys) @ basis + mean
                error = float((torch.linalg.vector_norm(pred-truth, dim=1) /
                               torch.linalg.vector_norm(truth, dim=1).clamp_min(1e-12)).mean())
            if not np.isfinite(error):
                raise FloatingPointError('Nonfinite inner validation error')
            row['inner_relative_l2'] = error
            if error < best_error:
                best_error, best_epoch = error, epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append(row)
        if monitor is not None and epoch - best_epoch >= patience:
            break
    if monitor is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    return model, px, py, xs, ys, best_epoch, best_error, history


@torch.no_grad()
def predict(model, px, py, xs, ys, X):
    model.eval()
    device = next(model.parameters()).device
    z = torch.as_tensor(px.transform(X) / xs, dtype=torch.float32, device=device)
    return py.inverse_transform(model(z).cpu().numpy() * ys)


def fit_pca_mlp(X, Y, args, seed, device):
    # Identical inner holdout to operator_deeponet.py.
    order = np.random.default_rng(seed + 10000).permutation(len(X))
    n_hold = max(1, round(.2 * len(X)))
    hold, fit = order[:n_hold], order[n_hold:]
    common = dict(r_input=args.r_input, width=args.width, batch_size=args.batch_size,
                  seed=seed, device=device, patience=args.patience)
    candidates, histories = [], []
    for r in args.r_outputs:
        if r > min(len(fit)-1, Y.shape[1]):
            raise ValueError(f'Output rank {r} too high for inner fit of {len(fit)} functions')
        for lr in args.lrs:
            _, _, _, _, _, epoch, error, history = train_model(
                X[fit], Y[fit], r_output=r, lr=lr, epochs=args.epochs,
                monitor=(X[hold], Y[hold]), **common)
            candidates.append(dict(r_output=r, lr=lr, epochs=epoch, inner_error=error))
            histories.extend(dict(row, stage='inner', r_output=r, lr=lr) for row in history)
    best = min(candidates, key=lambda c: (c['inner_error'], c['r_output'], c['lr']))
    model, px, py, xs, ys, _, _, history = train_model(
        X, Y, r_output=best['r_output'], lr=best['lr'], epochs=best['epochs'], **common)
    histories.extend(dict(row, stage='refit', r_output=best['r_output'], lr=best['lr']) for row in history)
    return model, px, py, xs, ys, best, candidates, histories


def save_checkpoint(path, model, px, py, xs, ys, args, best, train_ids):
    # Store plain tensors rather than pickled sklearn objects.
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    x_mean=torch.from_numpy(px.mean_.copy()), x_basis=torch.from_numpy(px.components_.copy()),
                    y_mean=torch.from_numpy(py.mean_.copy()), y_basis=torch.from_numpy(py.components_.copy()),
                    x_scale=xs, y_scale=ys, r_input=args.r_input, width=args.width,
                    train_ids=train_ids.tolist(), **best), path)


@torch.no_grad()
def predict_checkpoint(path, X, device='cpu'):
    """Reload a trusted local checkpoint and predict in original solution units."""
    c = torch.load(path, map_location='cpu', weights_only=True)
    model = make_mlp(c['r_input'], c['width'], c['r_output']).to(device)
    model.load_state_dict(c['state_dict'])
    model.eval()
    zx = (np.asarray(X)-c['x_mean'].numpy()) @ c['x_basis'].numpy().T / c['x_scale']
    zy = model(torch.as_tensor(zx, dtype=torch.float32, device=device)).cpu().numpy() * c['y_scale']
    return zy @ c['y_basis'].numpy() + c['y_mean'].numpy()


def save_plots(out, details, scans, x, Xv, Yv, example):
    summary = details.groupby(['n_train','model'])['validation_error'].agg(
        mean='mean', sd='std', runs='count').reset_index()
    summary.to_csv(out/'validation_summary.csv', index=False)
    fig, ax = plt.subplots(figsize=(8,5))
    for name, g in summary.groupby('model'):
        ax.errorbar(g.n_train, g['mean'], yerr=g.sd.fillna(0), marker='o', capsize=4, label=name)
    sizes = sorted(details.n_train.unique())
    ax.set_xscale('log', base=2)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.set(xlabel='Number of training functions', ylabel='Mean relative L2 error',
           title='Validation learning curves (±1 run SD when available)')
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out/'validation_learning_curves.png', dpi=180)
    plt.close(fig)
    # Best LR at each rank, evaluated on the INNER holdout, never test data.
    scan = scans.groupby(['n_train','seed','r_output']).inner_error.min().reset_index()
    rank_summary = scan.groupby(['n_train','r_output']).inner_error.agg(mean='mean',sd='std',runs='count').reset_index()
    rank_summary.to_csv(out/'rank_summary.csv',index=False)
    fig, ax = plt.subplots(figsize=(7,4.5))
    for n,g in rank_summary.groupby('n_train'):
        ax.errorbar(g.r_output,g['mean'],yerr=g.sd.fillna(0),marker='o',capsize=3,label=f'N={n}')
    ax.set(xlabel='Output PCA components', ylabel='Mean inner holdout relative L2 error',
           title='PCA-MLP output rank sensitivity (±1 run SD)')
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out/'rank_sensitivity.png',dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2,1,figsize=(8,6),sharex=True)
    for i,ax in enumerate(axes):
        ax.plot(x,Xv[i],':',label='Initial condition')
        ax.plot(x,Yv[i],label='Solver truth',linewidth=2)
        for name,pred in example.items():
            ax.plot(x,pred[i],'--',label=name)
        ax.set(ylabel='u(x)',title=f'Validation function {i+1}')
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8,ncol=2)
    axes[-1].set_xlabel('x')
    fig.tight_layout()
    fig.savefig(out/'validation_examples.png',dpi=180)
    plt.close(fig)


def load_matched_runs(deep_results, sizes, seeds, ids, x, Xv, Yv, idv):
    """Reuse the exact training subsets and validation predictions from DeepONet."""
    models = ('PCR', 'ridge-PCR', 'DeepONet')
    matched={}
    id_to_row = {int(v): i for i, v in enumerate(ids)}
    if len(id_to_row) != len(ids):
        raise ValueError('Duplicate training IDs')
    for n in sizes:
        for seed in seeds:
            tag=f'N{n}_seed{seed}'
            with np.load(deep_results/f'{tag}_validation.npz') as d:
                # Reuse the exact saved subset and row order, including at N=800.
                train_ids = d['train_ids']
                if train_ids.shape != (n,) or len(np.unique(train_ids)) != n:
                    raise ValueError(f'{tag}: invalid training IDs')
                idx = np.array([id_to_row[int(v)] for v in train_ids], dtype=int)
                for k,v in [('sample_id',idv),('x',x),('X',Xv),('Y',Yv)]:
                    if not np.array_equal(d[k],v):
                        raise ValueError(f'{tag}: mismatch in {k}')
                preds={name:d[name].copy() for name in models}
            if any(pr.shape!=Yv.shape or not np.isfinite(pr).all() for pr in preds.values()):
                raise ValueError(f'{tag}: invalid stored predictions')
            matched[n,seed]=(idx,preds)
    return matched


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    p.add_argument('--deep-results',type=Path,default=ROOT/'results'/'deeponet')
    p.add_argument('--out',type=Path,default=ROOT/'results'/'pca_mlp')
    p.add_argument('--sizes',nargs='+',type=int,default=[50,100,200,400,800])
    p.add_argument('--seeds',nargs='+',type=int,default=[4020,4021,4022,4023,4024])
    p.add_argument('--r-input',type=int,default=10)
    p.add_argument('--r-outputs',nargs='+',type=int,default=[8,16,32])
    p.add_argument('--width',type=int,default=128)
    p.add_argument('--lrs',nargs='+',type=float,default=[.001,.0003])
    p.add_argument('--epochs',type=int,default=400)
    p.add_argument('--patience',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--device',choices=['cpu','cuda','mps'],default='cpu')
    p.add_argument('--threads',type=int,default=1)
    args=p.parse_args()
    if min(args.r_input,args.width,args.epochs,args.patience,args.batch_size,args.threads,*args.r_outputs)<1 or min(args.lrs)<=0:
        p.error('Positive hyperparameters required')
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    X,Y,x,ids=load_split(args.data_dir,'train')
    Xv,Yv,xv,idv=load_split(args.data_dir,'validation')
    if not np.array_equal(x,xv) or np.intersect1d(ids,idv).size:
        raise ValueError('Grid mismatch or train/validation ID overlap')
    sizes=sorted(set(args.sizes))
    seeds=list(dict.fromkeys(args.seeds))
    if min(sizes)<2 or max(sizes)>len(X):
        p.error('Invalid training size')
    smallest_inner=min(sizes)-max(1,round(.2*min(sizes)))
    if args.r_input>min(smallest_inner-1,X.shape[1]) or max(args.r_outputs)>min(smallest_inner-1,Y.shape[1]):
        p.error('PCA ranks must fit smallest inner training set')
    matched = load_matched_runs(args.deep_results, sizes, seeds, ids, x, Xv, Yv, idv)
    out=args.out
    if out.exists() and any(out.iterdir()):
        p.error(f'{out} is not empty; choose another --out')
    out.mkdir(parents=True,exist_ok=True)
    (out/'checkpoints').mkdir()
    (out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    details,errors,scans,histories=[],[],[],[]
    for n in sizes:
        for seed in seeds:
            idx,preds=matched[n,seed]
            tag=f'N{n}_seed{seed}'
            t0=time.perf_counter()
            with threadpool_limits(limits=args.threads):
                model,px,py,xs,ys,best,candidates,history=fit_pca_mlp(X[idx],Y[idx],args,seed,device)
            seconds=time.perf_counter()-t0
            preds['PCA-MLP']=predict(model,px,py,xs,ys,Xv)
            save_checkpoint(out/'checkpoints'/f'{tag}.pt',model,px,py,xs,ys,args,best,ids[idx])
            scans.extend(dict(row,n_train=n,seed=seed) for row in candidates)
            histories.extend(dict(row,n_train=n,seed=seed) for row in history)
            for name,pr in preds.items():
                e=relative_l2_per_function(pr,Yv)
                extra=dict(r_input=args.r_input,train_seconds=seconds,**best) if name=='PCA-MLP' else {}
                details.append(dict(n_train=n,seed=seed,model=name,validation_error=float(e.mean()),**extra))
                errors.extend(dict(n_train=n,seed=seed,model=name,sample_id=int(i),error=float(v)) for i,v in zip(idv,e))
            np.savez_compressed(out/f'{tag}_validation.npz',sample_id=idv,train_ids=ids[idx],x=x,X=Xv,Y=Yv,**preds)
            if n==sizes[-1] and seed==seeds[0]:
                example=preds
            for filename,rows in [('validation_details.csv',details),('validation_per_function.csv',errors),
                                  ('rank_scan.csv',scans),('training_history.csv',histories)]:
                pd.DataFrame(rows).to_csv(out/filename,index=False)
            print(f'N={n:4d} seed={seed} PCA-MLP relative L2={details[-1]["validation_error"]:.5f} '
                  f'(rank={best["r_output"]}, lr={best["lr"]:g}, epochs={best["epochs"]})',flush=True)
    save_plots(out,pd.DataFrame(details),pd.DataFrame(scans),x,Xv,Yv,example)
    print(f'Saved four-model results to {out}. Locked test set was not opened.')


if __name__=='__main__':
    main()
