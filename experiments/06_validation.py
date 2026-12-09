"""Internal Euclidean metrics, catalog-reference agreement, and note profiles."""
from collections import Counter
import re
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_samples
from common import cfg, load_matrix, distances, save_json, load_json


def main():
    data=pd.read_csv(cfg.FINAL/'clustered_perfumes.csv',dtype={'id':str},keep_default_na=False)
    x=load_matrix(cfg.FINAL/'final_features.npz',data)
    tfidf=load_matrix(cfg.FEAT/'tfidf.npz',data)
    vocabulary=pd.read_csv(cfg.FEAT/'feature_vocabulary.csv').feature.to_numpy()
    labels=data.cluster.to_numpy()
    clusters=np.unique(labels)
    centers=np.stack([x[labels==c].mean(axis=0) for c in clusters])
    d=cdist(x,centers,metric=cfg.DISTANCE_METRIC)
    ix=np.searchsorted(clusters,labels)
    own=d[np.arange(len(x)),ix]
    other=d.copy();other[np.arange(len(x)),ix]=np.inf
    rival=other.min(axis=1)
    sil=silhouette_samples(distances(x),labels,metric='precomputed')
    detail=data[['id','name','cluster']].copy()
    detail['own_centroid_distance']=own
    detail['nearest_other_centroid_distance']=rival
    detail['distance_margin']=rival-own
    detail['nearest_own_centroid']=own<=rival+1e-12
    detail['silhouette']=sil
    detail.to_csv(cfg.FINAL/'individual_evaluation.csv',index=False)
    per=detail.groupby('cluster').agg(count=('id','size'),cohesion_distance=('own_centroid_distance','mean'),competing_centroid_distance=('nearest_other_centroid_distance','mean'),margin=('distance_margin','mean'),nearest_own_fraction=('nearest_own_centroid','mean'),mean_silhouette=('silhouette','mean')).reset_index()
    per.to_csv(cfg.FINAL/'cluster_internal_metrics.csv',index=False)
    ref=data[cfg.EXTERNAL_LABEL].astype(str).str.strip(); valid=ref.ne('')
    ari=float(adjusted_rand_score(ref[valid],labels[valid])) if valid.sum()>1 else None
    nmi=float(normalized_mutual_info_score(ref[valid],labels[valid])) if valid.sum()>1 else None
    counts=pd.crosstab(data.loc[valid,'cluster'],ref[valid]); counts.to_csv(cfg.FINAL/'family_contingency.csv')
    counts.div(counts.sum(axis=1),axis=0).mul(100).to_csv(cfg.FINAL/'family_percent.csv')
    profiles=[]; note_rows=[]; char_rows=[]
    for c in clusters:
        mask=labels==c; sub=data.loc[mask]; n=len(sub)
        means=tfidf[mask].mean(axis=0); freqs=(tfidf[mask]>0).sum(axis=0)
        aroma_idx=np.flatnonzero(~np.isin(vocabulary,list(cfg.NOTE_COLUMNS.values())))
        top=aroma_idx[np.argsort(-means[aroma_idx],kind='stable')[:10]]
        for j in aroma_idx[freqs[aroma_idx]>0]:
            note_rows.append({'cluster':c,'feature':vocabulary[j],'mean_tfidf':means[j],'count':int(freqs[j]),'prevalence_percent':100*freqs[j]/n})
        chars=Counter(t for s in sub.character for t in sorted(set(x.strip().casefold() for x in re.split('[;,]',str(s)) if x.strip())))
        for name,count in chars.most_common():
            char_rows.append({'cluster':c,'character':name,'count':count,'prevalence_percent':100*count/n})
        fam=sub[cfg.EXTERNAL_LABEL].replace('',np.nan).value_counts()
        profiles.append({'cluster':c,'count':n,'top_notes_mean_tfidf':'; '.join(vocabulary[j] for j in top if means[j]>0),
                         'top_family':'; '.join(f'{a} ({100*b/n:.1f}%)' for a,b in fam.head(3).items()),
                         'top_character':'; '.join(f'{a} ({100*b/n:.1f}%)' for a,b in chars.most_common(3))})
    pd.DataFrame(profiles).to_csv(cfg.FINAL/'cluster_profiles.csv',index=False)
    pd.DataFrame(note_rows).to_csv(cfg.FINAL/'cluster_note_profiles.csv',index=False)
    pd.DataFrame(char_rows).to_csv(cfg.FINAL/'cluster_character_profiles.csv',index=False)
    result={'external_reference':cfg.EXTERNAL_LABEL,'n_reference_labels':int(ref[valid].nunique()),'n_reference_samples':int(valid.sum()),'ari':ari,'nmi':nmi,
            'mean_cohesion_distance':float(own.mean()),'mean_competing_centroid_distance':float(rival.mean()),'mean_distance_margin':float((rival-own).mean()),
            'nearest_own_centroid_fraction':float(detail.nearest_own_centroid.mean()),'negative_silhouette_fraction':float((sil<0).mean())}
    save_json(cfg.FINAL/'validation.json',result)
    print('Validation:',result)

if __name__ == '__main__':
    main()
