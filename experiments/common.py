"""Shared I/O and ID checks; stages can be run individually from any cwd."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import cut_tree
from sklearn.metrics import silhouette_score, davies_bouldin_score


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_data():
    return pd.read_csv(cfg.PRE / 'cleaned.csv', dtype={'id': str}, keep_default_na=False)


def load_matrix(path, data):
    with np.load(path, allow_pickle=False) as f:
        ids, x = f['ids'], f['X']
    if not np.array_equal(ids.astype(str), data['id'].astype(str).to_numpy()):
        raise ValueError(f'ID order mismatch: {path}; rerun pipeline.')
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError(f'Invalid matrix: {path}')
    return x


def save_matrix(path, x, data):
    np.savez_compressed(path, X=x, ids=data['id'].astype(str).to_numpy(dtype=str))


def distances(x):
    return squareform(pdist(x, metric=cfg.DISTANCE_METRIC))


def cut(z, k):
    # cut_tree yields exactly k groups even when merge heights tie.
    return cut_tree(z, n_clusters=[k]).ravel() + 1


def metrics(x, d, labels):
    return {'silhouette_score': float(silhouette_score(d, labels, metric='precomputed')),
            'davies_bouldin_index': float(davies_bouldin_score(x, labels))}


def choose_k(table):
    # Primary criterion: maximum silhouette. DBI breaks exact ties.
    return table.sort_values(['silhouette_score', 'davies_bouldin_index', 'k'],
                             ascending=[False, True, True]).iloc[0]
