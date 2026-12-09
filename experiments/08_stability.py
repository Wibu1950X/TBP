"""Diagnostic stability: fixed fitted representation, repeated 80% subsamples."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.metrics import adjusted_rand_score
from common import cfg, load_data, load_matrix, load_json, save_json

def cuts_fast(z, ks):
    # Ward linkage rows are ordered merges; obtain partitions by merge count.
    n=len(z)+1
    parent=np.arange(n)
    reps=np.empty(2*n-1,dtype=int); reps[:n]=np.arange(n)
    wanted={n-k:j for j,k in enumerate(ks)}
    result=np.empty((n,len(ks)),dtype=int)
    def root(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]
            a=parent[a]
        return a
    for t in range(n):
        if t in wanted:
            result[:,wanted[t]]=[root(i) for i in range(n)]
        if t==n-1: break
        a,b=map(int,z[t,:2]); ra,rb=root(reps[a]),root(reps[b])
        parent[rb]=ra; reps[n+t]=ra
    return result

def main():
    data=load_data()
    x=load_matrix(cfg.SVD/'selected_features.npz',data)
    table=pd.read_csv(cfg.CLUST/'k_evaluation.csv')
    ks=table.k.astype(int).tolist()
    z=np.load(cfg.CLUST/'linkage.npy')
    full=cuts_fast(z,ks)
    # Verify equivalent partitions against SciPy for every requested cut.
    check=cut_tree(z,n_clusters=ks)
    assert all(adjusted_rand_score(full[:,j],check[:,j])==1.0 for j in range(len(ks)))
    rng=np.random.default_rng(cfg.RANDOM_STATE)
    n=int(len(x)*cfg.SUBSAMPLE_RATIO)
    if n<=max(ks):
        raise ValueError('Subsample must contain more rows than maximum k.')
    rows=[]
    for r in range(cfg.STABILITY_REPEATS):
        idx=np.sort(rng.choice(len(x),size=n,replace=False))
        sub_z=linkage(x[idx],method=cfg.LINKAGE_METHOD,metric=cfg.DISTANCE_METRIC)
        sub=cuts_fast(sub_z,ks)
        for j,k in enumerate(ks):
            rows.append({'repeat':r+1,'k':k,'sample_size':n,'ari':adjusted_rand_score(full[idx,j],sub[:,j])})
    detail=pd.DataFrame(rows)
    detail.to_csv(cfg.CLUST/'stability_repeats.csv',index=False)
    stats=detail.groupby('k').ari.agg(mean_ari='mean',std_ari='std',min_ari='min',max_ari='max').reset_index()
    result=table.merge(stats,on='k',validate='one_to_one')
    result.to_csv(cfg.CLUST/'stability_results.csv',index=False)
    selected=load_json(cfg.CLUST/'selection.json')['k']
    best=result.sort_values(['mean_ari','k'],ascending=[False,True]).iloc[0]
    chosen=result.loc[result.k==selected].iloc[0]
    save_json(cfg.CLUST/'stability_summary.json',{'ratio':cfg.SUBSAMPLE_RATIO,'repeats':cfg.STABILITY_REPEATS,'sample_size':n,'selected_k':selected,'selected_mean_ari':float(chosen.mean_ari),'selected_std_ari':float(chosen.std_ari),'best_stability_k':int(best.k),'best_mean_ari':float(best.mean_ari),'scope':'fixed TF-IDF / SVD representation; clustering only; diagnostic, not a selection criterion'})
    fig,ax=plt.subplots(figsize=(10,5))
    ax.errorbar(result.k,result.mean_ari,yerr=result.std_ari,fmt='o-',markersize=3,capsize=2,label=f'Mean ± SD ({cfg.STABILITY_REPEATS} subsamples)')
    ax.axvline(selected,ls='--',label=f'Selected k={selected}')
    ax.set(xlabel='Number of clusters',ylabel='Adjusted Rand Index',title='Cluster stability — fixed representation')
    ax.legend();fig.tight_layout();fig.savefig(cfg.VIZ/'13_stability_vs_k.png',dpi=160);plt.close(fig)
    print('Stability:',load_json(cfg.CLUST/'stability_summary.json'))

if __name__=='__main__': main()
