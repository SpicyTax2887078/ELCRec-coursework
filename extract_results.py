"""Parse ReChorus training logs into results.csv, ablation.csv and training_history.csv.

The committed CSVs are the released reference results. This script only overwrites
them after re-training: if any log required for a table is missing, that table is
left untouched and a warning is printed, so a fresh clone without logs keeps the
released numbers intact.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent

MAIN_RUNS = [
    ('Grocery_and_Gourmet_Food', 'main_Grocery_and_Gourmet_Food_ELCRec', 'ELCRec'),
    ('Grocery_and_Gourmet_Food', 'main_Grocery_and_Gourmet_Food_SASRec', 'SASRec'),
    ('Grocery_and_Gourmet_Food', 'main_Grocery_and_Gourmet_Food_GRU4Rec', 'GRU4Rec'),
    ('MovieLens_1M', 'main_MovieLens_1M_ELCRec', 'ELCRec'),
    ('MovieLens_1M', 'main_MovieLens_1M_SASRec', 'SASRec'),
    ('MovieLens_1M', 'main_MovieLens_1M_GRU4Rec', 'GRU4Rec'),
]
ABLATIONS = [
    ('B', 0.0, 0.0, 0.0, 'ablation_Grocery_and_Gourmet_Food_B'),
    ('B+ICL', 0.0, 0.1, 0.1, 'ablation_Grocery_and_Gourmet_Food_B_ICL'),
    ('B+ELCM', 0.1, 0.0, 0.0, 'ablation_Grocery_and_Gourmet_Food_B_ELCM'),
    ('ELCRec', 0.1, 0.1, 0.1, 'main_Grocery_and_Gourmet_Food_ELCRec'),
]
EPOCH_RE = re.compile(
    r'Epoch\s+(\d+)\s+loss=([\d.eE+-]+)\s+\[([\d.]+) s\]\s+'
    r'dev=\(HR@20:([\d.]+),NDCG@20:([\d.]+)\)\s+\[([\d.]+) s\]( \*)?')
BEST_RE = re.compile(r'Best Iter\(dev\)=\s*(\d+)')
STOP_RE = re.compile(r'Early stop at (\d+)')
TEST_RE = re.compile(r'Test After Training: \(([^)]+)\)')


def parse_metrics(text):
    return {k: float(v) for k, v in (p.split(':') for p in text.split(','))}


def parse_run(log_path):
    text = log_path.read_text()
    epochs = [
        dict(epoch=int(m.group(1)), loss=float(m.group(2)), train_s=float(m.group(3)),
             dev_HR20=float(m.group(4)), dev_NDCG20=float(m.group(5)),
             eval_s=float(m.group(6)), best_mark=bool(m.group(7)))
        for m in EPOCH_RE.finditer(text)
    ]
    if not epochs:
        raise ValueError('no epoch lines parsed')
    best = BEST_RE.search(text)
    stop = STOP_RE.search(text)
    test = TEST_RE.search(text)
    if best is None or test is None:
        raise ValueError('missing best-iteration or test-result line')
    return (epochs, int(best.group(1)),
            int(stop.group(1)) if stop else None,
            parse_metrics(test.group(1)))


def channel_seconds(log_dir, tag):
    for name in ('channel_A.log', 'channel_B.log', 'channel.log'):
        path = log_dir / name
        if not path.exists():
            continue
        text = path.read_text()
        start = re.search(r'\[([0-9: -]+)\] START %s\b' % re.escape(tag), text)
        end = re.search(r'\[([0-9: -]+)\] EXIT_%s=(\d+)' % re.escape(tag), text)
        if start and end and end.group(2) == '0':
            return (pd.Timestamp(end.group(1)) - pd.Timestamp(start.group(1))).total_seconds()
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-dir', type=Path, default=BASE / 'logs' / 'main')
    parser.add_argument('--out-dir', type=Path, default=BASE)
    args = parser.parse_args()
    log_dir, out_dir = args.log_dir, args.out_dir

    missing = [tag for _, tag, _ in MAIN_RUNS if not (log_dir / (tag + '.log')).exists()]
    if missing:
        print('WARNING: missing main logs for %s' % ', '.join(missing), file=sys.stderr)
        print('Existing results.csv / training_history.csv left unchanged.', file=sys.stderr)
    else:
        rows, hist = [], []
        for ds, tag, model in MAIN_RUNS:
            epochs, best, stop_epoch, test = parse_run(log_dir / (tag + '.log'))
            rows.append(dict(dataset=ds, model=model, best_epoch=best,
                             epochs_run=len(epochs), early_stop_at=stop_epoch,
                             train_seconds=channel_seconds(log_dir, tag), **test))
            for e in epochs:
                hist.append(dict(dataset=ds, model=model, **e))
        pd.DataFrame(rows).to_csv(out_dir / 'results.csv', index=False)
        pd.DataFrame(hist).to_csv(out_dir / 'training_history.csv', index=False)
        print('wrote results.csv and training_history.csv (%d epoch rows)' % len(hist))

    missing_ab = [tag for _, _, _, _, tag in ABLATIONS
                  if not (log_dir / (tag + '.log')).exists()]
    if missing_ab:
        print('WARNING: missing ablation logs for %s' % ', '.join(missing_ab),
              file=sys.stderr)
        print('Existing ablation.csv left unchanged.', file=sys.stderr)
    else:
        ab_rows = []
        for name, cw, iw, tw, tag in ABLATIONS:
            epochs, best, stop_epoch, test = parse_run(log_dir / (tag + '.log'))
            ab_rows.append(dict(variant=name, cluster_weight=cw, instance_weight=iw,
                                intent_weight=tw, best_epoch=best, epochs_run=len(epochs),
                                early_stop_at=stop_epoch, **test))
        pd.DataFrame(ab_rows).to_csv(out_dir / 'ablation.csv', index=False)
        print('wrote ablation.csv')

    print('results:', out_dir / 'results.csv')
    print('history:', out_dir / 'training_history.csv')
    print('ablation:', out_dir / 'ablation.csv')


if __name__ == '__main__':
    main()
