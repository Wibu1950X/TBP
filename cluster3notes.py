
# ============================================================
# HIERARCHICAL CLUSTERING PARFUM
# TF-IDF + WARD LINKAGE + EUCLIDEAN DISTANCE
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import TSNE

from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import euclidean

from matplotlib.patches import Ellipse
from scipy.stats import chi2

# ============================================================
# 1. KONFIGURASI
# ============================================================

INPUT_FILE = "perfumes.csv"
OUTPUT_DIR = "hasil_clustering"

# Kriteria operasional pemilihan cluster utama (persentase anggota)
MAIN_K_RANGE = range(4, 8)
MAIN_MIN_SHARE = 5.0
MAIN_MAX_SHARE = 40.0

# Rentang jumlah cluster untuk evaluasi
K_EVALUASI = range(2, 15)

# Jumlah komponen Truncated SVD
N_COMPONENTS = 15

# Random state untuk reproduksibilitas
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. MEMBACA DATASET
# ============================================================

df = pd.read_csv(INPUT_FILE)

# Kolom yang digunakan
FEATURE_COLUMNS = [
    "top_notes",
    "heart_notes",
    "base_notes"
]

# Kolom identitas untuk output
IDENTITY_COLUMNS = ["id", "name"]

# Memastikan kolom tersedia
required_columns = IDENTITY_COLUMNS + FEATURE_COLUMNS

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom tidak ditemukan dalam dataset: {missing_columns}"
    )

# Mengambil kolom yang relevan
data = df[required_columns].copy()


# ============================================================
# 3. PREPROCESSING
# ============================================================

# Menangani nilai kosong pada kolom notes
data[FEATURE_COLUMNS] = data[FEATURE_COLUMNS].fillna("")


def clean_notes(text):
    text = str(text).lower()
    
    # Pecah berdasarkan titik koma (;) ATAU koma (,)
    notes_list = re.split(r"[;,]", text)
    cleaned_list = []
    
    for note in notes_list:
        # Hapus karakter aneh selain huruf dan spasi
        note = re.sub(r"[^a-z\s]", " ", note)
        note = re.sub(r"\s+", " ", note).strip()
        if note:
            # Ubah spasi di dalam satu note jadi underscore (misal: orange_blossom)
            cleaned_list.append(note.replace(" ", "_"))
            
    return " ".join(cleaned_list)


# Membersihkan setiap kolom notes
for col in FEATURE_COLUMNS:
    data[col] = data[col].apply(clean_notes)


# Menghapus parfum yang ketiga notes-nya kosong
data["notes_total"] = (
    data["top_notes"] + " " +
    data["heart_notes"] + " " +
    data["base_notes"]
).str.strip()

data = data[
    data["notes_total"] != ""
].copy()

data.reset_index(drop=True, inplace=True)


# ============================================================
# 4. MENGGABUNGKAN NOTES
# ============================================================

# Posisi notes dipertahankan menggunakan token penanda
data["combined_notes"] = (
    "top " + data["top_notes"] +
    " heart " + data["heart_notes"] +
    " base " + data["base_notes"]
).str.strip()


# Menyimpan hasil preprocessing
data.to_csv(
    os.path.join(OUTPUT_DIR, "01_preprocessing.csv"),
    index=False
)


# ============================================================
# 5. TF-IDF VECTORIZATION
# ============================================================

vectorizer = TfidfVectorizer(
    lowercase=True,
    token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z_]+\b"
)

X_tfidf = vectorizer.fit_transform(
    data["combined_notes"]
)

# ============================================================
# 6. REDUKSI DIMENSI MENGGUNAKAN TRUNCATED SVD
# ============================================================

# Memastikan jumlah komponen valid
max_components = min(
    X_tfidf.shape[0] - 1,
    X_tfidf.shape[1] - 1
)

if N_COMPONENTS < 1 or N_COMPONENTS > max_components:
    raise ValueError(
        f"N_COMPONENTS harus antara 1 dan {max_components}. "
        f"Jumlah data dan fitur TF-IDF tidak mencukupi."
    )


# Inisialisasi Truncated SVD
svd = TruncatedSVD(
    n_components=N_COMPONENTS,
    algorithm="randomized",
    n_iter=7,
    random_state=RANDOM_STATE
)

# Melakukan reduksi dimensi
X_svd = svd.fit_transform(X_tfidf)


# Menghitung total explained variance ratio
total_explained_variance = np.sum(
    svd.explained_variance_ratio_
)


# Menyimpan hasil reduksi dimensi
svd_df = pd.DataFrame(
    X_svd,
    columns=[
        f"SVD_{i+1}"
        for i in range(N_COMPONENTS)
    ]
)

svd_df.insert(0, "name", data["name"].values)
svd_df.insert(0, "id", data["id"].values)

svd_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "03_hasil_truncated_svd.csv"
    ),
    index=False
)


# Menyimpan explained variance setiap komponen
svd_variance_df = pd.DataFrame({
    "komponen": [
        f"SVD_{i+1}"
        for i in range(N_COMPONENTS)
    ],
    "explained_variance_ratio":
        svd.explained_variance_ratio_,
    "cumulative_explained_variance":
        np.cumsum(svd.explained_variance_ratio_)
})

svd_variance_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "06_explained_variance_svd.csv"
    ),
    index=False
)


print("\n=== HASIL TRUNCATED SVD ===")
print("Dimensi awal TF-IDF:", X_tfidf.shape)
print("Dimensi setelah SVD:", X_svd.shape)

print(
    "Total explained variance ratio:",
    total_explained_variance
)

# Mengubah matriks sparse menjadi dense
# Dibutuhkan oleh scipy linkage untuk Ward
X_dense = X_tfidf.toarray()

# Menyimpan matriks TF-IDF
tfidf_df = pd.DataFrame(
    X_dense,
    columns=vectorizer.get_feature_names_out()
)

tfidf_df.insert(0, "name", data["name"])
tfidf_df.insert(0, "id", data["id"])

tfidf_df.to_csv(
    os.path.join(OUTPUT_DIR, "02_matriks_tfidf.csv"),
    index=False
)


# ============================================================
# 6. HIERARCHICAL CLUSTERING
# ============================================================

# Ward linkage dengan Euclidean distance
Z = linkage(
    X_svd,
    method="ward",
    metric="euclidean"
)


# Menyimpan linkage matrix
linkage_df = pd.DataFrame(
    Z,
    columns=[
        "cluster_1",
        "cluster_2",
        "distance",
        "jumlah_anggota"
    ]
)

linkage_df.to_csv(
    os.path.join(OUTPUT_DIR, "04_linkage_matrix.csv"),
    index=False
)


# ============================================================
# 7. DENDROGRAM
# ============================================================

plt.figure(figsize=(18, 8))

dendrogram(
    Z,
    truncate_mode="lastp",
    p=30,
    leaf_rotation=90,
    leaf_font_size=9
)

plt.title("Dendrogram Hierarchical Clustering Parfum")
plt.xlabel("Cluster / Sampel")
plt.ylabel("Ward Distance (Euclidean)")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "05_dendrogram.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. EVALUASI BERBAGAI JUMLAH CLUSTER (k=2–14)
# ============================================================
hasil_evaluasi = []
label_by_k = pd.DataFrame({"id": data["id"], "name": data["name"]})
for k in K_EVALUASI:
    labels = fcluster(Z, t=k, criterion="maxclust")
    label_by_k[f"k_{k}"] = labels
    _, counts = np.unique(labels, return_counts=True)
    jumlah_cluster_terbentuk = len(counts)
    silhouette = np.nan
    dbi = np.nan
    if 2 <= jumlah_cluster_terbentuk < len(data):
        silhouette = silhouette_score(X_svd, labels, metric="euclidean")
        dbi = davies_bouldin_score(X_svd, labels)
    hasil_evaluasi.append({
        "k_target": k,
        "jumlah_cluster_terbentuk": jumlah_cluster_terbentuk,
        "silhouette_score": silhouette,
        "davies_bouldin_index": dbi,
        "min_cluster_pct": counts.min() / len(data) * 100,
        "max_cluster_pct": counts.max() / len(data) * 100,
    })

evaluasi_df = pd.DataFrame(hasil_evaluasi)
valid = (evaluasi_df["k_target"] == evaluasi_df["jumlah_cluster_terbentuk"]) & (
    np.isfinite(evaluasi_df["silhouette_score"]) & np.isfinite(evaluasi_df["davies_bouldin_index"]))
valid_df = evaluasi_df.loc[valid]
if valid_df.empty:
    raise ValueError("Tidak ada kandidat k dengan evaluasi valid.")

# ============================================================
# 9. PEMILIHAN TIGA KANDIDAT DAN CLUSTER UTAMA
# ============================================================
# Kriteria operasional: 4–7 cluster, porsi tiap cluster 5–40%.
# Jumlah peringkat Silhouette dan DBI terkecil menang; jika seri, pilih k lebih kecil.
evaluasi_df["main_eligible"] = valid & (
    evaluasi_df["k_target"].isin(MAIN_K_RANGE) &
    (evaluasi_df["min_cluster_pct"] >= MAIN_MIN_SHARE) &
    (evaluasi_df["max_cluster_pct"] <= MAIN_MAX_SHARE))
eligible = evaluasi_df["main_eligible"]
evaluasi_df["main_rank_silhouette"] = evaluasi_df.loc[eligible, "silhouette_score"].rank(ascending=False, method="min")
evaluasi_df["main_rank_dbi"] = evaluasi_df.loc[eligible, "davies_bouldin_index"].rank(ascending=True, method="min")
evaluasi_df["main_rank_total"] = evaluasi_df["main_rank_silhouette"] + evaluasi_df["main_rank_dbi"]
if not eligible.any():
    raise ValueError("Tidak ada kandidat k utama yang lolos. Tinjau kriteria secara eksplisit.")
main = evaluasi_df.loc[eligible].sort_values(["main_rank_total", "k_target"]).iloc[0]
K_FINAL = int(main["k_target"])
best_sil = evaluasi_df.loc[valid].sort_values(["silhouette_score", "k_target"], ascending=[False, True]).iloc[0]
best_dbi = evaluasi_df.loc[valid].sort_values(["davies_bouldin_index", "k_target"]).iloc[0]
kandidat_df = pd.DataFrame([
    {"role": role, **row.to_dict()} for role, row in [
        ("Best Silhouette", best_sil), ("Best DBI", best_dbi), ("Main Cluster", main)
    ]
])
# Satu k dapat meraih lebih dari satu peran jika metriknya memang demikian.
kandidat_df.to_csv(os.path.join(OUTPUT_DIR, "18_k_terpilih.csv"), index=False)
evaluasi_df.to_csv(os.path.join(OUTPUT_DIR, "08_evaluasi_k.csv"), index=False)
label_by_k.to_csv(os.path.join(OUTPUT_DIR, "17_label_semua_k.csv"), index=False)
labels_final = label_by_k[f"k_{K_FINAL}"].to_numpy()
data["cluster"] = labels_final
data.to_csv(os.path.join(OUTPUT_DIR, "07_hasil_clustering.csv"), index=False)
print("\n=== TIGA KANDIDAT K ===")
print(kandidat_df[["role", "k_target", "silhouette_score", "davies_bouldin_index"]].to_string(index=False))
print("K utama:", K_FINAL)

# ============================================================
# 10. EVALUASI DISTRIBUSI CLUSTER FINAL
# ============================================================

distribusi = (
    data.groupby("cluster")
    .agg(
        jumlah_parfum=("id", "count")
    )
    .reset_index()
)

distribusi["persentase"] = (
    distribusi["jumlah_parfum"] /
    len(data) * 100
)

distribusi.to_csv(
    os.path.join(OUTPUT_DIR, "09_distribusi_cluster.csv"),
    index=False
)


# ============================================================
# 11. SILHOUETTE CLUSTER FINAL
# ============================================================

# Silhouette Score
silhouette_final = silhouette_score(
    X_svd,
    labels_final,
    metric="euclidean"
)

# Davies-Bouldin Index
dbi_final = davies_bouldin_score(
    X_svd,
    labels_final
)

summary_final = pd.DataFrame([{
    "jumlah_data": len(data),
    "jumlah_cluster": len(np.unique(labels_final)),
    "k_target": K_FINAL,
    "silhouette_score": silhouette_final,
    "davies_bouldin_index": dbi_final,
    "representation": "TF-IDF + Truncated SVD",
    "linkage": "Ward",
    "distance": "Euclidean"
}])

summary_final.to_csv(
    os.path.join(OUTPUT_DIR, "10_ringkasan_final.csv"),
    index=False
)


# ============================================================
# 12. MENAMPILKAN HASIL
# ============================================================

print("=" * 50)
print("HIERARCHICAL CLUSTERING PARFUM")
print("=" * 50)

print("Jumlah data:", len(data))
print("Jumlah cluster:", len(np.unique(labels_final)))
print("Silhouette Score:", silhouette_final)
print("Davies-Bouldin Index:", dbi_final)

print("\nEvaluasi berbagai jumlah cluster:")
print(evaluasi_df)

print("\nDistribusi cluster final:")
print(distribusi)

print("\nHasil tersimpan di folder:", OUTPUT_DIR)

# ============================================================
# 13. PROFIL TOP 5 BAHAN AROMA DOMINAN PER CLUSTER
# ============================================================
print(f"\n=== PROFIL TOP 5 BAHAN AROMA DOMINAN (k={K_FINAL}) ===")

# Ambil fitur TF-IDF murni (tanpa kolom id & name) lalu gabungkan dengan label cluster
fitur_only = tfidf_df.drop(columns=["id", "name"]).copy()
fitur_only["cluster"] = data["cluster"]

# Hapus token penanda 'top', 'heart', 'base' dari tampilan agar yang muncul murni nama bahan aroma
kolom_aroma = [col for col in fitur_only.columns if col not in ["cluster", "top", "heart", "base"]]

for c in sorted(data["cluster"].unique()):
    jumlah = (data["cluster"] == c).sum()
    top_notes = (
        fitur_only[fitur_only["cluster"] == c][kolom_aroma]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    print(f"Cluster {c} ({jumlah} parfum): {list(top_notes.index)}")

# ============================================================
# 14. HEATMAP CO-OCCURRENCE FRAGRANCE NOTES
# ============================================================

import seaborn as sns

# Menggabungkan seluruh notes setiap parfum
# Setiap bahan aroma dihitung satu kali per parfum
note_sets = []

for _, row in data.iterrows():

    notes = (
        row["top_notes"] + " " +
        row["heart_notes"] + " " +
        row["base_notes"]
    ).split()

    note_sets.append(set(notes))


# Membuat daftar seluruh bahan aroma
all_notes = sorted(
    set().union(*note_sets)
)

# Membuat matriks multi-hot
multi_hot = pd.DataFrame(
    0,
    index=range(len(data)),
    columns=all_notes
)

for i, notes in enumerate(note_sets):
    multi_hot.loc[i, list(notes)] = 1


# Menghitung frekuensi setiap bahan aroma
note_frequency = multi_hot.sum().sort_values(
    ascending=False
)

# Mengambil 25 bahan aroma paling sering muncul
TOP_N = 25

selected_notes = note_frequency.head(TOP_N).index

multi_hot_selected = multi_hot[selected_notes]

# Menghitung co-occurrence
co_occurrence = multi_hot_selected.T @ multi_hot_selected

# Membuat heatmap
plt.figure(figsize=(15, 12))

sns.heatmap(
    co_occurrence,
    cmap="YlOrRd",
    linewidths=0.3,
    cbar_kws={
        "label": "Jumlah parfum dengan kedua notes"
    }
)

plt.title(
    "Heatmap Co-occurrence of Fragrance Notes"
)

plt.xlabel("Fragrance Notes")
plt.ylabel("Fragrance Notes")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "11_heatmap_cooccurrence.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Menyimpan matriks co-occurrence
co_occurrence.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "12_matriks_cooccurrence.csv"
    )
)

print("\nHeatmap co-occurrence berhasil dibuat.")

# ============================================================
# 15. VISUALISASI CLUSTERING 2D MENGGUNAKAN t-SNE
# ============================================================

# Menentukan perplexity secara otomatis
perplexity_value = min(
    30,
    max(2, (len(data) - 1) // 3)
)

if len(data) <= 2:
    raise ValueError(
        "Jumlah data terlalu sedikit untuk visualisasi t-SNE."
    )

# Reduksi dimensi menjadi 2D
tsne = TSNE(
    n_components=2,
    perplexity=perplexity_value,
    init="pca",
    learning_rate="auto",
    metric="euclidean",
    random_state=RANDOM_STATE
)

X_tsne = tsne.fit_transform(X_svd)


# Menyimpan koordinat hasil t-SNE
tsne_df = pd.DataFrame({
    "id": data["id"].values,
    "name": data["name"].values,
    "cluster": labels_final,
    "tsne_1": X_tsne[:, 0],
    "tsne_2": X_tsne[:, 1]
})

tsne_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "13_koordinat_tsne.csv"
    ),
    index=False
)


# Membuat scatter plot
plt.figure(figsize=(12, 9))

for cluster_id in sorted(
    np.unique(labels_final)
):

    mask = labels_final == cluster_id

    plt.scatter(
        X_tsne[mask, 0],
        X_tsne[mask, 1],
        label=f"Cluster {cluster_id}",
        alpha=0.7,
        s=20
    )


plt.title(
    "2D Visualization of Hierarchical Clustering using t-SNE"
)

plt.xlabel("t-SNE Dimension 1")
plt.ylabel("t-SNE Dimension 2")

plt.legend(
    title="Cluster",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "14_visualisasi_tsne.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nVisualisasi t-SNE berhasil dibuat.")

# ============================================================
# 16. VISUALISASI t-SNE DENGAN COVARIANCE ELLIPSE
# ============================================================

from matplotlib.patches import Ellipse
from scipy.stats import chi2


# Membuat figure
fig, ax = plt.subplots(figsize=(12, 9))

# Menentukan tingkat cakupan ellipse
confidence_level = 0.85

# Faktor skala berdasarkan distribusi Chi-Square
scale = np.sqrt(
    chi2.ppf(confidence_level, df=2)
)


for cluster_id in sorted(np.unique(labels_final)):

    # Mengambil data berdasarkan cluster
    mask = labels_final == cluster_id

    cluster_points = X_tsne[mask]

    # Mengambil koordinat X dan Y
    x = cluster_points[:, 0]
    y = cluster_points[:, 1]

    # Membuat scatter plot
    scatter = ax.scatter(
        x,
        y,
        label=f"Cluster {cluster_id}",
        alpha=0.7,
        s=20
    )

    # Mengambil warna cluster
    color = scatter.get_facecolor()[0][:3]

    # Ellipse membutuhkan minimal 3 titik
    if len(cluster_points) < 3:
        continue

    # Menghitung pusat cluster
    center = np.mean(
        cluster_points,
        axis=0
    )

    # Menghitung matriks covariance
    covariance = np.cov(
        cluster_points,
        rowvar=False
    )

    # Menghitung eigenvalue dan eigenvector
    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance
    )

    # Mengurutkan eigenvalue dari terbesar
    order = eigenvalues.argsort()[::-1]

    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Menghindari nilai negatif akibat pembulatan numerik
    eigenvalues = np.maximum(eigenvalues, 0)

    # Melewati cluster dengan sebaran yang degenerat
    if eigenvalues[1] <= 0:
        continue

    # Menghitung sudut kemiringan ellipse
    angle = np.degrees(
        np.arctan2(
            eigenvectors[1, 0],
            eigenvectors[0, 0]
        )
    )

    # Menghitung lebar dan tinggi ellipse
    width, height = (
        2 * scale * np.sqrt(eigenvalues)
    )

    # Membuat covariance ellipse
    ellipse = Ellipse(
        xy=center,
        width=width,
        height=height,
        angle=angle,
        edgecolor=color,
        facecolor=(*color, 0.10),
        linewidth=2,
        linestyle="--",
        zorder=1
    )

    # Menambahkan ellipse ke grafik
    ax.add_patch(ellipse)


# Judul visualisasi
ax.set_title(
    "2D t-SNE Visualization with Covariance Ellipses (85%)"
)

ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")

# Menampilkan legenda
ax.legend(
    title="Cluster",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

ax.grid(alpha=0.2)

plt.tight_layout()

# Menyimpan visualisasi
plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "15_visualisasi_tsne_ellipse.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "\nVisualisasi t-SNE dengan Covariance Ellipse berhasil dibuat."
)

# ============================================================
# 17. EVALUASI EKSTERNAL (VALIDASI KE KOLOM FAMILY & CHARACTER)
# ============================================================
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# Gabungkan hasil cluster dengan label asli berdasarkan 'id' (pastikan id unik)
df_ref = df[["id", "family", "character"]].drop_duplicates(subset=["id"])
df_eval_eks = data[["id", "cluster"]].merge(df_ref, on="id", how="left")

# Bersihkan string kosong pada family
valid_fam = df_eval_eks[
    df_eval_eks["family"].notna() & (df_eval_eks["family"].str.strip() != "")
].copy()

ari = adjusted_rand_score(valid_fam["family"], valid_fam["cluster"])
nmi = normalized_mutual_info_score(valid_fam["family"], valid_fam["cluster"])
jumlah_family_unik = valid_fam["family"].nunique()

print("\n" + "=" * 60)
print(f"VALIDASI EKSTERNAL TERHADAP LABEL DATASET (k={K_FINAL})")
print("=" * 60)
print(f"Jumlah kategori Family unik di dataset : {jumlah_family_unik} kategori (vs k={K_FINAL} cluster)")
print(f"Adjusted Rand Index (ARI) vs Family    : {ari:.4f}")
print(f"Normalized Mutual Info (NMI) vs Family : {nmi:.4f}")

# Ringkasan rapi per cluster (Notes + Family + Character + Persentase)
ringkasan_validasi = []

print("\n--- RINGKASAN PROFIL PER CLUSTER ---")
for c in sorted(df_eval_eks["cluster"].unique()):
    sub = df_eval_eks[df_eval_eks["cluster"] == c]
    n_total = len(sub)
    
    # 1. Top 5 Bahan Aroma (ambil dari fitur_only Bagian 13)
    top_notes_list = (
        fitur_only[fitur_only["cluster"] == c][kolom_aroma]
        .mean()
        .sort_values(ascending=False)
        .head(5)
        .index.tolist()
    )
    
    # 2. Top 3 Family + Persentase
    fam_counts = sub["family"].dropna().value_counts().head(3)
    fam_str = ", ".join([f"{k} ({v/n_total*100:.1f}%)" for k, v in fam_counts.items()])
    
    # 3. Top 3 Character + Persentase
    chars = sub["character"].dropna().str.split(";").explode().str.strip()
    char_counts = chars[chars != ""].value_counts().head(3)
    char_str = ", ".join([f"{k} ({v/n_total*100:.1f}%)" for k, v in char_counts.items()])
    
    print(f"\n[Cluster {c} — {n_total} parfum ({n_total/len(df_eval_eks)*100:.1f}%)]")
    print(f"  • Top 5 Notes     : {', '.join(top_notes_list)}")
    print(f"  • Top 3 Family    : {fam_str}")
    print(f"  • Top 3 Character : {char_str}")
    
    ringkasan_validasi.append({
        "cluster": c,
        "jumlah_parfum": n_total,
        "top_5_notes": ", ".join(top_notes_list),
        "top_3_family": fam_str,
        "top_3_character": char_str
    })

# Simpan ke CSV agar mudah dipindahkan ke tabel laporan/skripsi
pd.DataFrame(ringkasan_validasi).to_csv(
    os.path.join(OUTPUT_DIR, "16_validasi_eksternal.csv"),
    index=False
)
print(f"\nTabel validasi eksternal tersimpan di: {OUTPUT_DIR}/16_validasi_eksternal.csv")