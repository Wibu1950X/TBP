"""All experiment settings. No fixed final SVD dimension or cluster count."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'perfumes.csv'
RESULTS = ROOT / 'results'
PRE = RESULTS / 'preprocessing'
FEAT = RESULTS / 'features'
SVD = RESULTS / 'svd_experiment'
CLUST = RESULTS / 'clustering_experiment'
FINAL = RESULTS / 'final_model'
VIZ = RESULTS / 'visualizations'
RANDOM_STATE = 42
NOTE_COLUMNS = {'top_notes': 'top', 'heart_notes': 'heart', 'base_notes': 'base'}
TFIDF_NORM = 'l2'
SVD_COMPONENTS = [5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 400]
SVD_N_ITER = 5  # scikit-learn default
MIN_EXPLAINED_VARIANCE = 0.70
MIN_DISTANCE_CORRELATION = 0.90
MIN_NEIGHBOR_OVERLAP = 0.80
NEIGHBOR_COUNT = 10
LINKAGE_METHOD = 'ward'
DISTANCE_METRIC = 'euclidean'
K_MIN = 2
K_MAX = 30
K_EXTENDED_MAX = 50  # extend if either metric's optimum is at K_MAX
SUBSAMPLE_RATIO = 0.80
STABILITY_REPEATS = 20
EXTERNAL_LABEL = 'family'
TOP_NOTES = 25
TSNE_PERPLEXITY = 30
PLOT_ELLIPSE = False  # optional, descriptive only
ELLIPSE_COVERAGE = 0.85
for path in (PRE, FEAT, SVD, CLUST, FINAL, VIZ):
    path.mkdir(parents=True, exist_ok=True)
