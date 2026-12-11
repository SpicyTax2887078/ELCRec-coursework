"""Parse ReChorus training logs into results.csv and training_history.csv.

The committed CSVs are the released reference results. This script only overwrites
them after re-training: if any log required for a table is missing, the tables are
left untouched and a warning is printed, so a fresh clone without logs keeps the
released numbers intact.

--log-dir must point at the directory that scripts/run_*.sh wrote, i.e. the same
value as LOG_DIR in those scripts (scripts/run_all.sh passes it through).
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import configs  # noqa: E402  (ELCRec temperature per dataset)

# (dataset, log tag, model, log subdirectory). The ELCRec rows use the run that
# matches the temperature fixed in configs.py, which may live in the temperature
# log directory; baselines come from the main directory.
MAIN_RUNS = [
    ('Grocery_and_Gourmet_Food', 'main_Grocery_and_Gourmet_Food_ELCRec', 'ELCRec', 'main'),
    ('Grocery_and_Gourmet_Food', 'main_Grocery_and_Gourmet_Food_SASRec', 'SASRec', 'main'),
    ('Grocery_and_Gourmet_Food', 'main_Grocery_and_Gourmet_Food_GRU4Rec', 'GRU4Rec', 'main'),
    ('MovieLens_1M', 'main_MovieLens_1M_ELCRec', 'ELCRec', 'main'),
    ('MovieLens_1M', 'main_MovieLens_1M_SASRec', 'SASRec', 'main'),
    ('MovieLens_1M', 'main_MovieLens_1M_GRU4Rec', 'GRU4Rec', 'main'),
]
# Log tag of the tau=0.2 candidate per dataset, as written by scripts/run_temperature.sh.
TEMPERATURE_TAG = {
    'Grocery_and_Gourmet_Food': 'grocery_tau02',
    'MovieLens_1M': 'movielens1m_tau02',
}
# Recorded in results.csv so the ELCRec configuration behind each row is explicit.
ARGS_RE = re.compile(r'^ ([A-Za-z_][A-Za-z0-9_]*)\s+\| (.*?)\s*$')


def parse_args_table(log_path):
    """Return the effective hyper-parameters ReChorus logged for a run."""
    return {m.group(1): m.group(2)
            for m in (ARGS_RE.match(line) for line in log_path.read_text().splitlines()) if m}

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
    """Wall-clock seconds of the run, from the launcher's START/EXIT lines.

    Kept for reference; results.csv reports the sum of the per-epoch training
    times instead, which excludes data loading and validation overhead.
    """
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
    parser.add_argument('--log-dir', type=Path, default=BASE / 'logs' / 'main',
                        help='directory holding the formal run logs')
    parser.add_argument('--temperature-log-dir', type=Path,
                        default=BASE / 'logs' / 'temperature',
                        help='directory holding the temperature-candidate logs')
    parser.add_argument('--out-dir', type=Path, default=BASE)
    args = parser.parse_args()
    log_dir, out_dir = args.log_dir, args.out_dir

    # Resolve each row to the log that matches the dataset's configured ELCRec
    # temperature. The formal Grocery ELCRec entry is the tau=0.2 run, whose tag
    # lives in the temperature directory; the remaining five logs are in main.
    final = []
    for ds, main_tag, model, _ in MAIN_RUNS:
        path = log_dir / (main_tag + '.log')
        if model == 'ELCRec':
            wanted = float(configs.temperature_for(ds))
            if path.exists():
                logged = parse_args_table(path).get('temperature')
                if logged is not None and abs(float(logged) - wanted) > 1e-9:
                    candidate = args.temperature_log_dir / (TEMPERATURE_TAG[ds] + '.log')
                    if candidate.exists():
                        path = candidate
        final.append((ds, model, path))

    missing = ['%s/%s' % (model, ds) for ds, model, p in final if not p.exists()]
    if missing:
        print('WARNING: missing logs for %s' % ', '.join(missing), file=sys.stderr)
        print('Existing results.csv / training_history.csv left unchanged.', file=sys.stderr)
    else:
        rows, hist = [], []
        for ds, model, log_path in final:
            epochs, best, stop_epoch, test = parse_run(log_path)
            hyper = parse_args_table(log_path)
            rows.append(dict(dataset=ds, model=model,
                             temperature=hyper.get('temperature'),
                             best_epoch=best,
                             epochs_run=len(epochs), early_stop_at=stop_epoch,
                             train_seconds=round(sum(e['train_s'] for e in epochs), 1),
                             **test))
            for e in epochs:
                hist.append(dict(dataset=ds, model=model, **e))
        pd.DataFrame(rows).to_csv(out_dir / 'results.csv', index=False)
        pd.DataFrame(hist).to_csv(out_dir / 'training_history.csv', index=False)
        print('wrote results.csv and training_history.csv (%d epoch rows)' % len(hist))

    print('results:', out_dir / 'results.csv')
    print('history:', out_dir / 'training_history.csv')


if __name__ == '__main__':
    main()
