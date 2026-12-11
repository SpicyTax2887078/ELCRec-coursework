"""Record the ELCRec temperature selection on validation NDCG@20.

Both datasets are covered: for each candidate temperature it reads the run's log,
keeps the best validation NDCG@20 and the resulting test metrics, and writes

    temperature_selection/temperature_selection.csv   one row per dataset x temperature
    temperature_selection/temperature_history.csv     per-epoch curves of those runs

The validation column is what the configuration in configs.py was chosen on; the
test columns are recorded for the archive only and never used for selection.

Missing logs leave the committed CSVs untouched, mirroring extract_results.py.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / 'temperature_selection'

EPOCH_RE = re.compile(
    r'Epoch\s+(\d+)\s+loss=([\d.eE+-]+)\s+\[([\d.]+) s\]\s+'
    r'dev=\(HR@20:([\d.]+),NDCG@20:([\d.]+)\)\s+\[([\d.]+) s\]( \*)?')
BEST_RE = re.compile(r'Best Iter\(dev\)=\s+(\d+)\s+dev=\(HR@20:([\d.]+),NDCG@20:([\d.]+)\)')
STOP_RE = re.compile(r'Early stop at (\d+)')
TEST_RE = re.compile(r'Test After Training: \(([^)]+)\)')

# (dataset, temperature, log tag) -- tags as written by scripts/run_*.sh
RUNS = [
    ('Grocery_and_Gourmet_Food', 1.0, 'main_Grocery_and_Gourmet_Food_ELCRec', 'main'),
    ('Grocery_and_Gourmet_Food', 0.2, 'grocery_tau02', 'temperature'),
    ('MovieLens_1M', 1.0, 'main_MovieLens_1M_ELCRec', 'main'),
    ('MovieLens_1M', 0.2, 'movielens1m_tau02', 'temperature'),
]


def parse(log_path):
    text = log_path.read_text()
    epochs = [
        dict(epoch=int(m.group(1)), loss=float(m.group(2)), train_s=float(m.group(3)),
             dev_HR20=float(m.group(4)), dev_NDCG20=float(m.group(5)))
        for m in EPOCH_RE.finditer(text)
    ]
    if not epochs:
        raise ValueError('no epoch lines parsed in %s' % log_path)
    best, stop, test = BEST_RE.search(text), STOP_RE.search(text), TEST_RE.search(text)
    if best is None or test is None:
        raise ValueError('missing best-iteration or test-result line in %s' % log_path)
    return dict(
        epochs=epochs,
        best_epoch=int(best.group(1)),
        best_dev_HR20=float(best.group(2)),
        best_dev_NDCG20=float(best.group(3)),
        stop_epoch=int(stop.group(1)) if stop else None,
        epochs_run=len(epochs),
        train_seconds=round(sum(e['train_s'] for e in epochs), 1),
        test={k: float(v) for k, v in (p.split(':') for p in test.group(1).split(','))},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-log-dir', type=Path, default=BASE / 'logs' / 'main')
    parser.add_argument('--temperature-log-dir', type=Path,
                        default=BASE / 'logs' / 'temperature')
    parser.add_argument('--out-dir', type=Path, default=OUT)
    args = parser.parse_args()

    paths = []
    for dataset, tau, tag, where in RUNS:
        log_dir = args.main_log_dir if where == 'main' else args.temperature_log_dir
        paths.append((dataset, tau, log_dir / (tag + '.log')))

    missing = ['%s tau=%s (%s)' % (ds, tau, p.name)
               for ds, tau, p in paths if not p.exists()]
    if missing:
        print('WARNING: missing logs for %s' % ', '.join(missing), file=sys.stderr)
        print('Committed temperature_selection/*.csv left unchanged.', file=sys.stderr)
        return

    rows, hist = [], []
    for dataset, tau, path in paths:
        d = parse(path)
        row = dict(dataset=dataset, temperature=tau, selection_metric='dev NDCG@20',
                   best_dev_NDCG20=d['best_dev_NDCG20'], best_epoch=d['best_epoch'],
                   epochs_run=d['epochs_run'], early_stop_at=d['stop_epoch'],
                   train_seconds=d['train_seconds'])
        row.update(d['test'])
        rows.append(row)
        for e in d['epochs']:
            hist.append(dict(dataset=dataset, temperature=tau, **e))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / 'temperature_selection.csv', index=False)
    pd.DataFrame(hist).to_csv(args.out_dir / 'temperature_history.csv', index=False)

    print(df.to_string(index=False))
    print()
    for dataset in dict.fromkeys(df['dataset']):
        sub = df[df.dataset == dataset]
        chosen = sub.loc[sub['best_dev_NDCG20'].idxmax()]
        print('%s -> tau=%s selected on validation NDCG@20 (%.4f)'
              % (dataset, chosen['temperature'], chosen['best_dev_NDCG20']))
    print('wrote', args.out_dir / 'temperature_selection.csv')


if __name__ == '__main__':
    main()
