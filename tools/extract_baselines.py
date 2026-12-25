"""Parse official-protocol baseline logs (SASRecOfficial / GRU4RecOfficial)."""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = ROOT / 'logs' / 'baseline_official'
OUT = ROOT / 'results' / 'official' / 'baseline_official_results.csv'
DATASETS = ['Sports_and_Outdoors', 'Beauty', 'Toys_and_Games', 'Yelp']
MODELS = ['SASRecOfficial', 'GRU4RecOfficial']
SASREC_LAYERS = {'Beauty': 1, 'Sports_and_Outdoors': 2, 'Toys_and_Games': 3, 'Yelp': 2}

EPOCH_RE = re.compile(
    r'^Epoch\s+(\d+)\s+loss=([\d.eE+-]+)\s+dev=\(HIT@5:([\d.]+),NDCG@5:([\d.]+),'
    r'HIT@20:([\d.]+),NDCG@20:([\d.]+)\)( \*)?$', re.M)
BEST_RE = re.compile(
    r'Best Iter\(dev\)=\s*(\d+)\s+dev=\(HIT@5:([\d.]+),NDCG@5:([\d.]+),'
    r'HIT@20:([\d.]+),NDCG@20:([\d.]+)\)')
TEST_RE = re.compile(
    r'Test After Training: \(HIT@5:([\d.]+),NDCG@5:([\d.]+),HIT@20:([\d.]+),NDCG@20:([\d.]+)\)')
STOP_RE = re.compile(r'Early stop at (\d+)')
START_RE = re.compile(r'\[([0-9: -]+)\] START (baseline_\S+)_(\S+) on GPU')
EXIT_RE = re.compile(r'\[([0-9: -]+)\] EXIT_(baseline_\S+)_(\S+)=(\d+)')


def duration(ds, model):
    tag = f'baseline_{ds}_{model}'
    p = LOGDIR / 'status.txt'
    if not p.exists():
        return None
    start = end = None
    for line in p.read_text().splitlines():
        m = re.search(r'\[([0-9: -]+)\] START ' + re.escape(tag) + r'\b', line)
        if m:
            start = pd.Timestamp(m.group(1))
        m = re.search(r'\[([0-9: -]+)\] EXIT_' + re.escape(tag) + r'=(\d+)', line)
        if m and m.group(2) == '0':
            end = pd.Timestamp(m.group(1))
    if start is None or end is None:
        return None
    return (end - start).total_seconds()


def parse(ds, model):
    p = LOGDIR / f'baseline_{ds}_{model}.out'
    if not p.exists():
        return None, None
    text = p.read_text(errors='ignore')
    epochs = [dict(epoch=int(m.group(1)), loss=float(m.group(2)),
                   dev_HIT5=float(m.group(3)), dev_NDCG5=float(m.group(4)),
                   dev_HIT20=float(m.group(5)), dev_NDCG20=float(m.group(6)),
                   best_mark=bool(m.group(7))) for m in EPOCH_RE.finditer(text)]
    bm = BEST_RE.search(text)
    tm = TEST_RE.search(text)
    st = STOP_RE.search(text)
    if not (epochs and bm and tm):
        return None, epochs
    row = dict(dataset=ds, model=model, seed=1,
               num_hidden_layers=(SASREC_LAYERS[ds] if model == 'SASRecOfficial' else None),
               emb_size=64, hidden_size=64,
               best_epoch=int(bm.group(1)), epochs_run=len(epochs),
               early_stop_at=int(st.group(1)) if st else None,
               train_seconds=duration(ds, model),
               best_dev_HIT5=float(bm.group(2)), best_dev_NDCG5=float(bm.group(3)),
               best_dev_HIT20=float(bm.group(4)), best_dev_NDCG20=float(bm.group(5)),
               test_HIT5=float(tm.group(1)), test_NDCG5=float(tm.group(2)),
               test_HIT20=float(tm.group(3)), test_NDCG20=float(tm.group(4)))
    return row, epochs


def main():
    rows, hist = [], []
    for ds in DATASETS:
        for model in MODELS:
            row, epochs = parse(ds, model)
            if row is None:
                print('[missing/incomplete]', ds, model)
            else:
                rows.append(row)
            for e in epochs or []:
                hist.append(dict(dataset=ds, model=model, **e))
    OUT.parent.mkdir(exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(pd.DataFrame(rows).to_string(index=False))
    if hist:
        pd.DataFrame(hist).to_csv(OUT.parent / 'baseline_official_training_history.csv',
                                  index=False)


if __name__ == '__main__':
    main()
