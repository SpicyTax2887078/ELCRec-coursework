"""Regenerate every figure in this repository from the committed CSV files.

No training logs are required: all inputs live under the repository root.
    results.csv                              main experiments
    ablation.csv                             Grocery ablations
    training_history.csv                     per-epoch training history
    temperature_comparison/temperature_history.csv   temperature control
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent
FIGDIR = BASE / 'figures'
TMPDIR = BASE / 'temperature_comparison'
METRICS = ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']

plt.rcParams.update({
    'figure.dpi': 150, 'font.size': 11, 'axes.grid': True, 'grid.alpha': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False,
})


def metric_bar(results):
    models = ['GRU4Rec', 'SASRec', 'ELCRec']
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, ds in zip(axes, ['Grocery_and_Gourmet_Food', 'MovieLens_1M']):
        sub = results[results.dataset == ds].set_index('model').loc[models]
        x = range(len(METRICS))
        w = 0.26
        for i, m in enumerate(models):
            ax.bar([j + i * w for j in x], sub.loc[m, METRICS].values, w, label=m)
        ax.set_xticks([j + w for j in x])
        ax.set_xticklabels(METRICS, rotation=30)
        ax.set_title(ds)
        ax.set_ylim(0, sub[METRICS].values.max() * 1.18)
        ax.legend()
    fig.suptitle('Test performance (sampled ranking, 1 positive + 99 negatives)')
    fig.tight_layout()
    fig.savefig(FIGDIR / 'results.png', bbox_inches='tight')
    plt.close(fig)


def ablation_bar(ablation):
    order = ['B', 'B+ICL', 'B+ELCM', 'ELCRec']
    sub = ablation.set_index('variant').loc[order]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = range(len(METRICS))
    w = 0.2
    for i, v in enumerate(order):
        ax.bar([j + i * w for j in x], sub.loc[v, METRICS].values, w, label=v)
    ax.set_xticks([j + 1.5 * w for j in x])
    ax.set_xticklabels(METRICS, rotation=30)
    ax.set_title('Grocery ablation (test metrics)')
    ax.set_ylim(0, sub[METRICS].values.max() * 1.18)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGDIR / 'ablation.png', bbox_inches='tight')
    plt.close(fig)


def curves(history):
    for ds, frame in history.groupby('dataset'):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        for model, sub in frame.groupby('model'):
            sub = sub.sort_values('epoch')
            axes[0].plot(sub.epoch, sub.loss, label=model)
            axes[1].plot(sub.epoch, sub.dev_NDCG20, label=model)
        axes[0].set_xlabel('epoch')
        axes[0].set_ylabel('train loss')
        axes[1].set_xlabel('epoch')
        axes[1].set_ylabel('dev NDCG@20')
        for ax in axes:
            ax.legend()
        fig.suptitle(ds)
        fig.tight_layout()
        fig.savefig(FIGDIR / ('training_%s.png' % ds), bbox_inches='tight')
        plt.close(fig)


def temperature_curves(comparison, history):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for name, sub in history.groupby('experiment', sort=False):
        sub = sub.sort_values('epoch')
        axes[0].plot(sub.epoch, sub.dev_NDCG20, label=name)
        axes[1].plot(sub.epoch, sub.loss, label=name)
    for best_epoch in comparison['best_epoch']:
        axes[0].axvline(best_epoch, ls='--', lw=0.9, alpha=0.6)
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('dev NDCG@20')
    axes[0].set_title('Validation NDCG@20')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('train loss')
    axes[1].set_title('Training loss')
    for ax in axes:
        ax.legend()
    fig.suptitle('Grocery ELCRec: temperature 1.0 vs 0.2 (dashed = best epoch)')
    fig.tight_layout()
    fig.savefig(TMPDIR / 'temperature_curves.png', bbox_inches='tight')
    plt.close(fig)


def main():
    FIGDIR.mkdir(exist_ok=True)
    TMPDIR.mkdir(exist_ok=True)
    results = pd.read_csv(BASE / 'results.csv')
    ablation = pd.read_csv(BASE / 'ablation.csv')
    history = pd.read_csv(BASE / 'training_history.csv')
    metric_bar(results)
    ablation_bar(ablation)
    curves(history)

    comp_path = TMPDIR / 'temperature_comparison.csv'
    hist_path = TMPDIR / 'temperature_history.csv'
    if comp_path.exists() and hist_path.exists():
        temperature_curves(pd.read_csv(comp_path), pd.read_csv(hist_path))
        print('temperature curves written')
    else:
        print('temperature CSVs not found, skipped temperature figure')
    print('figures written to', FIGDIR, 'and', TMPDIR)


if __name__ == '__main__':
    main()
