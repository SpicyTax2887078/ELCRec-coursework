"""Compare Grocery ELCRec at temperature=1.0 (formal) and temperature=0.2 (control).

Reads the logs written by scripts/run_grocery.sh and scripts/run_temperature.sh and
regenerates temperature_comparison/. As with extract_results.py, missing logs leave
the committed comparison files untouched.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / 'temperature_comparison'

EPOCH_RE = re.compile(
    r'Epoch\s+(\d+)\s+loss=([\d.eE+-]+)\s+\[([\d.]+) s\]\s+'
    r'dev=\(HR@20:([\d.]+),NDCG@20:([\d.]+)\)\s+\[([\d.]+) s\]( \*)?')
BEST_RE = re.compile(r'Best Iter\(dev\)=\s*(\d+)\s+dev=\(HR@20:([\d.]+),NDCG@20:([\d.]+)\)')
STOP_RE = re.compile(r'Early stop at (\d+)')
TEST_RE = re.compile(r'Test After Training: \(([^)]+)\)')


def parse(log_path):
    text = log_path.read_text()
    epochs = [
        dict(epoch=int(m.group(1)), loss=float(m.group(2)), train_s=float(m.group(3)),
             dev_HR20=float(m.group(4)), dev_NDCG20=float(m.group(5)))
        for m in EPOCH_RE.finditer(text)
    ]
    if not epochs:
        raise ValueError('no epoch lines parsed')
    best, stop, test = BEST_RE.search(text), STOP_RE.search(text), TEST_RE.search(text)
    if best is None or test is None:
        raise ValueError('missing best-iteration or test-result line')
    return dict(
        epochs=epochs,
        best_epoch=int(best.group(1)),
        best_dev_HR20=float(best.group(2)),
        best_dev_NDCG20=float(best.group(3)),
        stop_epoch=int(stop.group(1)) if stop else None,
        epochs_run=len(epochs),
        train_seconds=sum(e['train_s'] for e in epochs),
        test={k: float(v) for k, v in (p.split(':') for p in test.group(1).split(','))},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-log', type=Path,
                        default=BASE / 'logs/main/main_Grocery_and_Gourmet_Food_ELCRec.log')
    parser.add_argument('--control-log', type=Path,
                        default=BASE / 'logs/temperature/grocery_tau02.log')
    args = parser.parse_args()

    runs = [('tau=1.0 (formal)', args.main_log), ('tau=0.2 (control)', args.control_log)]
    missing = [name for name, path in runs if not path.exists()]
    if missing:
        print('WARNING: missing logs for %s' % ', '.join(missing), file=sys.stderr)
        print('Committed temperature_comparison/*.csv left unchanged.', file=sys.stderr)
        return

    data = {name: parse(path) for name, path in runs}
    OUT.mkdir(exist_ok=True)

    rows = []
    for name, d in data.items():
        row = dict(experiment=name, best_epoch=d['best_epoch'], epochs_run=d['epochs_run'],
                   early_stop_at=d['stop_epoch'], train_seconds=round(d['train_seconds'], 1),
                   best_dev_HR20=d['best_dev_HR20'], best_dev_NDCG20=d['best_dev_NDCG20'])
        row.update(d['test'])
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / 'temperature_comparison.csv', index=False)

    hist = [dict(experiment=name, **e) for name, d in data.items() for e in d['epochs']]
    pd.DataFrame(hist).to_csv(OUT / 'temperature_history.csv', index=False)

    print(pd.DataFrame(rows).to_string(index=False))
    print('wrote %s' % (OUT / 'temperature_comparison.csv'))
    print('wrote %s' % (OUT / 'temperature_history.csv'))
    print('Run make_plots.py to redraw the figure.')


if __name__ == '__main__':
    main()
