"""Select dimension independently of clustering and external labels."""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import TruncatedSVD
from common import cfg, load_data, load_matrix, save_matrix, save_json, distances


def nearest(d, k):
    d = np.round(d, 12)  # treat floating-point ties consistently
    np.fill_diagonal(d, np.inf)
    # Stable sorting uses original row order as deterministic tie breaker.
    return np.argsort(d, axis=1, kind='stable')[:, :k]


def main():
    data = load_data()
    x = load_matrix(cfg.FEAT/'tfidf.npz', data)
    n,p = x.shape
    nn = min(cfg.NEIGHBOR_COUNT, n-1)
    d0 = distances(x)
    upper = np.triu_indices(n,1)
    orig = d0[upper]
    r0 = rankdata(np.round(orig, 12))
    neighbors0 = nearest(d0,nn)
    rows = []
    selected = None
    for d in sorted(set(cfg.SVD_COMPONENTS)):
        if not 1 <= d < min(n,p):
            continue
        model = TruncatedSVD(n_components=d, algorithm='randomized', n_iter=cfg.SVD_N_ITER, random_state=cfg.RANDOM_STATE)
        z = model.fit_transform(x)
        dist = distances(z)
        vec = dist[upper]
        rho = float(np.corrcoef(r0, rankdata(np.round(vec, 12)))[0,1])
        overlap = float(np.mean([len(set(a).intersection(b))/nn for a,b in zip(neighbors0, nearest(dist,nn))]))
        evr = float(model.explained_variance_ratio_.sum())
        stress = float(np.linalg.norm(orig-vec)/np.linalg.norm(orig))
        passes = bool(evr>=cfg.MIN_EXPLAINED_VARIANCE and rho>=cfg.MIN_DISTANCE_CORRELATION and overlap>=cfg.MIN_NEIGHBOR_OVERLAP)
        row = {'representation':'svd', 'n_components':d, 'explained_variance':evr, 'distance_spearman':rho, 'neighbor_overlap':overlap, 'relative_distance_error':stress, 'passes_thresholds':passes}
        rows.append(row)
        if passes and selected is None:
            selected = (row, z.copy(), model)
        print(f'SVD {d:3d}: EV={evr:.4f}, rho={rho:.4f}, NN={overlap:.4f}, passes={passes}', flush=True)
    rows.append({'representation':'no_svd', 'n_components':p, 'explained_variance':1.0,'distance_spearman':1.0,'neighbor_overlap':1.0,'relative_distance_error':0.0,'passes_thresholds':True})
    if selected is None:
        chosen, final, model = rows[-1], x, None
        reason = 'No tested SVD meets all thresholds; retain full TF-IDF.'
    else:
        chosen, final, model = selected
        reason = 'Smallest tested SVD dimension meeting all three predeclared thresholds.'
    for row in rows:
        row['selected'] = row is chosen
    pd.DataFrame(rows).to_csv(cfg.SVD/'svd_evaluation.csv', index=False)
    save_matrix(cfg.SVD/'selected_features.npz', final, data)
    joblib.dump(model, cfg.SVD/'svd_model.joblib')
    save_json(cfg.SVD/'selection.json', {**chosen, 'reason':reason, 'original_dimensions':p, 'neighbor_count':nn, 'distance_tie_rounding_decimals':12, 'original_pairs_at_sqrt2_fraction':float(np.mean(np.isclose(orig, np.sqrt(2), rtol=0, atol=1e-12))),
        'thresholds':{'explained_variance':cfg.MIN_EXPLAINED_VARIANCE,'distance_spearman':cfg.MIN_DISTANCE_CORRELATION,'neighbor_overlap':cfg.MIN_NEIGHBOR_OVERLAP}})
    print('Selected representation:', chosen['representation'], chosen['n_components'])

if __name__ == '__main__':
    main()
