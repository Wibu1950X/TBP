"""TF-IDF with L2 normalization; unigram notes ignore position; three standalone legacy markers are retained."""
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from common import cfg, load_data, save_matrix, save_json


def main():
    data = load_data()
    vectorizer = TfidfVectorizer(norm=cfg.TFIDF_NORM, lowercase=False, token_pattern=r'(?u)\S+', ngram_range=(1,1))
    sparse = vectorizer.fit_transform(data.combined_notes)
    x = sparse.toarray()
    features = vectorizer.get_feature_names_out()
    if np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError('Zero TF-IDF vector detected.')
    save_matrix(cfg.FEAT/'tfidf.npz', x, data)
    joblib.dump(vectorizer, cfg.FEAT/'tfidf_vectorizer.joblib')
    pd.DataFrame({'feature': features, 'idf': vectorizer.idf_, 'document_frequency': np.asarray((sparse>0).sum(axis=0)).ravel()}).to_csv(cfg.FEAT/'feature_vocabulary.csv', index=False)
    frame = pd.DataFrame(x, columns=features)
    frame.insert(0, 'id', data.id)
    frame.to_csv(cfg.FEAT/'tfidf.csv', index=False)
    stats = {'n_samples': len(x), 'n_features': x.shape[1], 'sparsity_percent': float(100*(1-sparse.nnz/(x.size))),
             'aroma_features': int(sum(n not in cfg.NOTE_COLUMNS.values() for n in features)), 'standalone_markers': [p for p in cfg.NOTE_COLUMNS.values() if p in features], 'position_encoded': False}
    save_json(cfg.FEAT/'tfidf_summary.json', stats)
    print('TF-IDF:', stats)

if __name__ == '__main__':
    main()
