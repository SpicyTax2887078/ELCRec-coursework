"""Parse official-protocol ablation logs (B_ICL / B_ELCM / B)."""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOGDIR = ROOT / 'logs' / 'ablation_official'
OUT = ROOT / 'results' / 'official' / 'ablation_official_results.csv'
DATASETS = ['Sports_and_Outdoors', 'Beauty', 'Toys_and_Games', 'Yelp']
VARIANTS = ['B', 'B_ICL', 'B_ELCM']
CFG = {
    'Sports_and_Outdoors': dict(num_hidden_layers=2, num_intent_clusters=512, trade_off=1.0, prototype='concat'),
    'Beauty': dict(num_hidden_layers=1, num_intent_clusters=256, trade_off=10.0, prototype='shift'),
    'Toys_and_Games': dict(num_hidden_layers=3, num_intent_clusters=512, trade_off=1.0, prototype='concat'),
    'Yelp': dict(num_hidden_layers=2, num_intent_clusters=256, trade_off=0.1, prototype='concat'),
}
EPOCH_RE = re.compile(
    r'^Epoch\s+(\d+)\s+rec_loss=([\d.eE+-]+)\s+joint_loss=([\d.eE+-]+)\s+'
    r'dev=\(HIT@5:([\d.]+),NDCG@5:([\d.]+),HIT@20:([\d.]+),NDCG@20:([\d.]+)\)( \*)?$', re.M)
BEST_RE = re.compile(
    r'Best Iter\(dev\)=\s*(\d+)\s+dev=\(HIT@5:([\d.]+),NDCG@5:([\d.]+),HIT@20:([\d.]+),NDCG@20:([\d.]+)\)')
TEST_RE = re.compile(
    r'Test After Training: \(HIT@5:([\d.]+),NDCG@5:([\d.]+),HIT@20:([\d.]+),NDCG@20:([\d.]+)\)')
STOP_RE = re.compile(r'Early stop at (\d+)')


def duration(tag):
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


def parse(ds, var):
    tag = f'ablation_{ds}_{var}'
    p = LOGDIR / f'{tag}.out'
    if not p.exists():
        return None, None
    text = p.read_text(errors='ignore')
    epochs = [dict(epoch=int(m.group(1)), rec_loss=float(m.group(2)),
                   joint_loss=float(m.group(3)), dev_HIT5=float(m.group(4)),
                   dev_NDCG5=float(m.group(5)), dev_HIT20=float(m.group(6)),
                   dev_NDCG20=float(m.group(7)), best_mark=bool(m.group(8)))
              for m in EPOCH_RE.finditer(text)]
    bm = BEST_RE.search(text)
    tm = TEST_RE.search(text)
    st = STOP_RE.search(text)
    if not (epochs and bm and tm):
        return None, epochs
    row = dict(dataset=ds, variant=var, seed=1, **CFG[ds],
               cf_weight=0.1 if var == 'B_ICL' else 0.0,
               intent_cf_weight=0.1 if var == 'B_ICL' else 0.0,
               trade_off_used=CFG[ds]['trade_off'] if var == 'B_ELCM' else 0.0,
               best_epoch=int(bm.group(1)), epochs_run=len(epochs),
               early_stop_at=int(st.group(1)) if st else None,
               train_seconds=duration(tag),
               best_dev_HIT5=float(bm.group(2)), best_dev_NDCG5=float(bm.group(3)),
               best_dev_HIT20=float(bm.group(4)), best_dev_NDCG20=float(bm.group(5)),
               test_HIT5=float(tm.group(1)), test_NDCG5=float(tm.group(2)),
               test_HIT20=float(tm.group(3)), test_NDCG20=float(tm.group(4)))
    row['test_metric_sum'] = (row['test_HIT5'] + row['test_NDCG5'] +
                              row['test_HIT20'] + row['test_NDCG20'])
    return row, epochs


def main():
    rows, hist = [], []
    for ds in DATASETS:
        for var in VARIANTS:
            row, epochs = parse(ds, var)
            if row is None:
                print('[missing/incomplete]', ds, var)
            else:
                rows.append(row)
            for e in epochs or []:
                hist.append(dict(dataset=ds, variant=var, **e))
    OUT.parent.mkdir(exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(OUT, index=False)
        print(pd.DataFrame(rows).to_string(index=False))
    if hist:
        pd.DataFrame(hist).to_csv(OUT.parent / 'ablation_official_training_history.csv',
                                  index=False)


if __name__ == '__main__':
    main()
