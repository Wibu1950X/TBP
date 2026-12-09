"""One Ward hierarchy per representation; compare cuts using silhouette and DBI."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from common import cfg, load_data, load_matrix, save_json, load_json, distances, cut, metrics, choose_k


def evaluate(x, z, ks, d):
    rows=[]
    for k in ks:
        labels=cut(z,k)
        sizes=np.unique(labels,return_counts=True)[1]
        rows.append({'k':k, 'actual_clusters':len(sizes), **metrics(x,d,labels),
                     'min_cluster_size':int(sizes.min()), 'max_cluster_size':int(sizes.max()),
                     'singleton_clusters':int((sizes==1).sum())})
    return pd.DataFrame(rows)


def main():
    data=load_data()
    x=load_matrix(cfg.SVD/'selected_features.npz',data)
    z=linkage(x,method=cfg.LINKAGE_METHOD,metric=cfg.DISTANCE_METRIC)
    d=distances(x)
    hi=min(cfg.K_MAX,len(x)-1)
    table=evaluate(x,z,range(cfg.K_MIN,hi+1),d)
    best=choose_k(table)
    dbbest=table.sort_values(['davies_bouldin_index','k']).iloc[0]
    extended=bool((best.k==hi or dbbest.k==hi) and hi<min(cfg.K_EXTENDED_MAX,len(x)-1))
    if extended:
        table=pd.concat([table,evaluate(x,z,range(hi+1,min(cfg.K_EXTENDED_MAX,len(x)-1)+1),d)],ignore_index=True)
    best=choose_k(table)
    dbbest=table.sort_values(['davies_bouldin_index','k']).iloc[0]
    k=int(best.k)
    table['selected']=table.k.eq(k)
    table.to_csv(cfg.CLUST/'k_evaluation.csv',index=False)
    np.save(cfg.CLUST/'linkage.npy',z)
    pd.DataFrame(z,columns=['cluster_1','cluster_2','ward_height','member_count']).to_csv(cfg.CLUST/'linkage_matrix.csv',index=False)
    save_json(cfg.CLUST/'selection.json',{'k':k,'silhouette_score':float(best.silhouette_score),'davies_bouldin_index':float(best.davies_bouldin_index),
         'dbi_best_k':int(dbbest.k),'dbi_best_value':float(dbbest.davies_bouldin_index),'extended_range':extended,'max_tested_k':int(table.k.max()),
         'optimum_at_upper_boundary':bool(k==table.k.max() or dbbest.k==table.k.max()),
         'reason':'Maximize silhouette; DBI breaks exact ties; smaller k breaks remaining ties. DBI and size distribution are supporting diagnostics.'})
    # Baseline comparison: evaluate both partitions in ORIGINAL TF-IDF geometry at same k.
    original=load_matrix(cfg.FEAT/'tfidf.npz',data)
    original_d=distances(original)
    z0=linkage(original,method=cfg.LINKAGE_METHOD,metric=cfg.DISTANCE_METRIC)
    baseline=evaluate(original,z0,table.k.astype(int),original_d)
    baseline.to_csv(cfg.CLUST/'no_svd_k_evaluation.csv',index=False)
    kb=int(choose_k(baseline).k)
    compare=[]
    for name,labels,count in [('selected_representation',cut(z,k),k),('no_svd_same_k',cut(z0,k),k),('no_svd_best_k',cut(z0,kb),kb)]:
        compare.append({'model':name,'k':count,'evaluation_space':'original_tfidf',**metrics(original,original_d,labels)})
    pd.DataFrame(compare).to_csv(cfg.CLUST/'baseline_comparison.csv',index=False)
    print(f'k selected: {k}; silhouette={best.silhouette_score:.5f}; DBI={best.davies_bouldin_index:.5f}; DBI optimum k={int(dbbest.k)}')

if __name__ == '__main__':
    main()
