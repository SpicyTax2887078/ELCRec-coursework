"""Build chronological ReChorus Top-K splits from the ELCRec author datasets.

Raw format (ELCRec-author/data/<Name>.txt): one user per line, `user_id item_1 ... item_n`.
Protocol:
  * leave-one-out: last item = test, second-to-last = dev, rest = train
  * each dev/test record gets 99 sampled negatives (seed 0), drawn from the full
    item catalogue excluding every item in that user's sequence
  * item/user ids are kept as-is (already contiguous from 1)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def convert(raw: Path, output: Path, seed: int = 0, n_neg: int = 99):
    rows = []
    with open(raw) as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            user = int(parts[0])
            seq = [int(x) for x in parts[1:]]
            if len(seq) < 3:
                raise ValueError(f'user {user} has only {len(seq)} items')
            rows.append((user, seq))

    # time encodes the position in the user's own chronological sequence (1..n)
    records = []
    for user, seq in rows:
        for t, item in enumerate(seq, start=1):
            records.append((user, item, t))
    data = pd.DataFrame(records, columns=['user_id', 'item_id', 'time'])

    catalog = np.arange(1, data.item_id.max() + 1)
    users = data.user_id.drop_duplicates().tolist()
    positives = {u: set(s) for u, s in zip(users, [seq for _, seq in rows])}
    rng = np.random.default_rng(seed)

    parts = {}
    for user, seq in rows:
        if len(seq) >= 3:
            parts[user] = (seq[:-2], seq[-2], seq[-1])
    train = pd.DataFrame(
        [(u, item, t) for u, seq in rows for t, item in enumerate(seq[:-2], start=1)],
        columns=['user_id', 'item_id', 'time'])
    dev_rows = [(u, parts[u][1], len(seq) - 1) for u, seq in rows]
    test_rows = [(u, parts[u][2], len(seq)) for u, seq in rows]
    dev = pd.DataFrame(dev_rows, columns=['user_id', 'item_id', 'time'])
    test = pd.DataFrame(test_rows, columns=['user_id', 'item_id', 'time'])
    for split in (dev, test):
        split['neg_items'] = [
            rng.choice(np.setdiff1d(catalog, list(positives[u])), size=n_neg,
                       replace=False).tolist()
            for u in split.user_id
        ]

    output.mkdir(parents=True, exist_ok=True)
    train.to_csv(output / 'train.csv', sep='\t', index=False)
    dev.to_csv(output / 'dev.csv', sep='\t', index=False)
    test.to_csv(output / 'test.csv', sep='\t', index=False)
    print(f'{output.name}: users={len(rows):,} items={int(data.item_id.max()):,} '
          f'interactions={len(data):,} train={len(train):,} dev={len(dev):,} test={len(test):,}')
    lens = [len(s) for _, s in rows]
    print(f'  seq len mean={np.mean(lens):.1f} median={np.median(lens):.0f} max={max(lens)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw-dir', type=Path, default=Path(__file__).resolve().parent.parent.parent / 'ELCRec-author' / 'data',
                    help='directory containing the official ELCRec data/*.txt files')
    ap.add_argument('--out-root', type=Path,
                    default=Path(__file__).resolve().parent.parent / 'ReChorus' / 'data')
    args = ap.parse_args()
    for name in ['Sports_and_Outdoors', 'Beauty', 'Toys_and_Games', 'Yelp']:
        convert(args.raw_dir / f'{name}.txt', args.out_root / name)


if __name__ == '__main__':
    main()
