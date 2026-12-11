"""Regenerate the figures in this repository from the committed CSV files.

No training logs are required: all inputs live under the repository root.
    results.csv                                         main experiments
    training_history.csv                                per-epoch training history
    temperature_selection/temperature_selection.csv     ELCRec temperature selection
    temperature_selection/temperature_history.csv       per-epoch curves of that check

By default only the main-experiment figures are drawn. Pass --include-temperature
to also redraw the temperature-selection figure.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent
FIGDIR = BASE / 'figures'
TMPDIR = BASE / 'temperature_selection'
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


def temperature_curves(selection, history):
    """Validation NDCG@20 of each candidate temperature, one panel per dataset."""
    datasets = list(dict.fromkeys(selection['dataset']))
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.8 * len(datasets), 4.0))
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        sub = history[history.dataset == ds]
        for tau, frame in sub.groupby('temperature', sort=False):
            frame = frame.sort_values('epoch')
            ax.plot(frame.epoch, frame.dev_NDCG20, label='tau=%s' % tau)
        for tau, best in zip(selection[selection.dataset == ds]['temperature'],
                             selection[selection.dataset == ds]['best_dev_NDCG20']):
            ax.axhline(best, ls=':', lw=0.9, alpha=0.5)
        ax.set_xlabel('epoch')
        ax.set_ylabel('validation NDCG@20')
        ax.set_title(ds)
        ax.legend()
    fig.suptitle('ELCRec temperature selection on validation NDCG@20')
    fig.tight_layout()
    fig.savefig(TMPDIR / 'temperature_selection.png', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-temperature', action='store_true',
                        help='also redraw the temperature-selection figure')
    args = parser.parse_args()

    FIGDIR.mkdir(exist_ok=True)
    metric_bar(pd.read_csv(BASE / 'results.csv'))
    curves(pd.read_csv(BASE / 'training_history.csv'))
    print('main figures written to', FIGDIR)

    if args.include_temperature:
        sel_path = TMPDIR / 'temperature_selection.csv'
        hist_path = TMPDIR / 'temperature_history.csv'
        if sel_path.exists() and hist_path.exists():
            temperature_curves(pd.read_csv(sel_path), pd.read_csv(hist_path))
            print('temperature-selection figure written to', TMPDIR)
        else:
            print('temperature CSVs not found, skipped temperature figure')


if __name__ == '__main__':
    main()
