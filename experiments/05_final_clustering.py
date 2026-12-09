"""Persist final cluster assignments and exact representation used by the app."""
import numpy as np
import pandas as pd
from common import cfg, load_data, load_matrix, load_json, save_json, save_matrix, cut


def main():
    data=load_data()
    x=load_matrix(cfg.SVD/'selected_features.npz',data)
    sel=load_json(cfg.CLUST/'selection.json')
    rep=load_json(cfg.SVD/'selection.json')
    z=np.load(cfg.CLUST/'linkage.npy')
    labels=cut(z,sel['k'])
    data['cluster']=labels
    data.to_csv(cfg.FINAL/'clustered_perfumes.csv',index=False)
    save_matrix(cfg.FINAL/'final_features.npz',x,data)
    sizes=data.groupby('cluster').size().rename('count').reset_index()
    sizes['percent']=sizes['count']/len(data)*100
    sizes.to_csv(cfg.FINAL/'cluster_distribution.csv',index=False)
    centroids=np.stack([x[labels==c].mean(axis=0) for c in sorted(np.unique(labels))])
    np.savez_compressed(cfg.FINAL/'centroids.npz', X=centroids, clusters=np.unique(labels))
    # Cut height only exists when adjoining Ward merge heights differ.
    n=len(data); k=sel['k']; low=float(z[n-k-1,2]) if n-k>0 else 0.0; high=float(z[n-k,2])
    cut_height=(low+high)/2 if high>low else None
    summary={'n_samples':n,'representation':rep['representation'],'n_features':x.shape[1], 'k':k,'linkage':cfg.LINKAGE_METHOD,'metric':cfg.DISTANCE_METRIC,
             'silhouette_score':sel['silhouette_score'],'davies_bouldin_index':sel['davies_bouldin_index'],'cut_height':cut_height,'lower_merge_height':low,'upper_merge_height':high}
    save_json(cfg.FINAL/'summary.json',summary)
    print('Final model:',summary)

if __name__ == '__main__':
    main()
