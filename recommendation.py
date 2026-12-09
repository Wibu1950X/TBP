"""Ranking using exactly the Euclidean feature space of the final clustering."""
import numpy as np
import pandas as pd
from config import FINAL, DISTANCE_METRIC
from scipy.spatial.distance import cdist


def load_catalog():
    data = pd.read_csv(FINAL/'clustered_perfumes.csv', dtype={'id':str}, keep_default_na=False)
    with np.load(FINAL/'final_features.npz', allow_pickle=False) as f:
        ids, x = f['ids'], f['X']
    if data.id.duplicated().any() or not np.array_equal(ids.astype(str), data.id.to_numpy(dtype=str)):
        raise ValueError('ID alignment failed. Run the pipeline again.')
    if not np.isfinite(x).all() or len(data)!=len(x):
        raise ValueError('Invalid feature matrix. Run the pipeline again.')
    return data,x


def recommend(data,x,reference_id,limit=10,same_cluster=False,concentration=None):
    match=np.flatnonzero(data.id.to_numpy()==reference_id)
    if len(match)!=1:
        raise ValueError('Reference ID must identify exactly one perfume.')
    i=match[0]
    mask=np.ones(len(data),dtype=bool);mask[i]=False
    if same_cluster:mask &= data.cluster.to_numpy()==data.cluster.iloc[i]
    if concentration:mask &= data.concentration.to_numpy()==concentration
    ix=np.flatnonzero(mask)
    if not len(ix):return data.iloc[[]].assign(euclidean_distance=pd.Series(dtype=float))
    distance=cdist(x[ix],x[i:i+1],metric=DISTANCE_METRIC).ravel()
    order=np.argsort(distance,kind='stable')[:limit]
    result=data.iloc[ix[order]].copy()
    result['euclidean_distance']=distance[order]
    return result.reset_index(drop=True)


def compare(data,x,id_a,id_b):
    lookup={v:i for i,v in enumerate(data.id)}
    return float(np.linalg.norm(x[lookup[id_a]]-x[lookup[id_b]]))
