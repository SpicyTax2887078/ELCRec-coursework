"""Build chronological ReChorus Top-K splits from GroupLens ratings.dat."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ratings', type=Path)
    parser.add_argument('--output', type=Path, default=Path('ReChorus/data/MovieLens_1M'))
    args = parser.parse_args()
    data = pd.read_csv(args.ratings, sep='::', engine='python',
                       names=['user_id', 'item_id', 'rating', 'time'])
    data = data.loc[data.rating >= 4, ['user_id', 'item_id', 'time']]
    data = data[data.groupby('user_id').item_id.transform('size') >= 3].copy()
    for column in ('user_id', 'item_id'):
        data[column] = pd.factorize(data[column], sort=True)[0] + 1
    data = data.sort_values(['user_id', 'time', 'item_id'])
    remaining = data.groupby('user_id').cumcount(ascending=False)
    catalog = np.arange(1, data.item_id.max() + 1)
    rng = np.random.default_rng(0)
    positives = data.groupby('user_id').item_id.agg(set).to_dict()
    args.output.mkdir(parents=True, exist_ok=True)
    for phase, selected in [('train', remaining >= 2), ('dev', remaining == 1),
                            ('test', remaining == 0)]:
        split = data.loc[selected].copy()
        if phase != 'train':
            split['neg_items'] = [
                rng.choice(np.setdiff1d(catalog, list(positives[user])), size=99,
                           replace=False).tolist()
                for user in split.user_id
            ]
        split.to_csv(args.output / f'{phase}.csv', sep='\t', index=False)
        print(f'{phase}: {len(split):,}')


if __name__ == '__main__':
    main()
