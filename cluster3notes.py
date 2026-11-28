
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
from sklearn.metrics import silhouette_score, davies_bouldin_score

from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import euclidean


# ============================================================
# 1. KONFIGURASI
# ============================================================

INPUT_FILE = "perfumes.csv"
OUTPUT_DIR = "hasil_clustering"

# Jumlah cluster final yang ingin dihasilkan
K_FINAL = 5

# Rentang jumlah cluster untuk evaluasi
K_EVALUASI = range(2, 11)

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
    token_pattern=r"\S+",
    min_df=5  # Buang notes langka (< 5 parfum) agar tidak menjadi noise dimensi tinggi
)

X_tfidf = vectorizer.fit_transform(
    data["combined_notes"]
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
    X_dense,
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
    os.path.join(OUTPUT_DIR, "03_linkage_matrix.csv"),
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
    os.path.join(OUTPUT_DIR, "04_dendrogram.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. MEMBENTUK CLUSTER FINAL
# ============================================================

# Memotong dendrogram menjadi K_FINAL cluster
labels_final = fcluster(
    Z,
    t=K_FINAL,
    criterion="maxclust"
)

data["cluster"] = labels_final

# Menyimpan hasil clustering
data.to_csv(
    os.path.join(OUTPUT_DIR, "05_hasil_clustering.csv"),
    index=False
)


# ============================================================
# 9. EVALUASI BERBAGAI JUMLAH CLUSTER
# ============================================================

hasil_evaluasi = []

for k in K_EVALUASI:

    labels = fcluster(
        Z,
        t=k,
        criterion="maxclust"
    )

    jumlah_cluster_terbentuk = len(
        np.unique(labels)
    )

    # Inisialisasi nilai metrik
    silhouette = np.nan
    dbi = np.nan

    # Evaluasi hanya jika jumlah cluster valid
    if (
        jumlah_cluster_terbentuk >= 2
        and jumlah_cluster_terbentuk < len(data)
    ):

        # Silhouette Score
        silhouette = silhouette_score(
            X_dense,
            labels,
            metric="euclidean"
        )

        # Davies-Bouldin Index
        dbi = davies_bouldin_score(
            X_dense,
            labels
        )

    hasil_evaluasi.append({
        "k_target": k,
        "jumlah_cluster_terbentuk":
            jumlah_cluster_terbentuk,
        "silhouette_score": silhouette,
        "davies_bouldin_index": dbi
    })


evaluasi_df = pd.DataFrame(hasil_evaluasi)

evaluasi_df.to_csv(
    os.path.join(OUTPUT_DIR, "06_evaluasi_k.csv"),
    index=False
)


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
    os.path.join(OUTPUT_DIR, "07_distribusi_cluster.csv"),
    index=False
)


# ============================================================
# 11. SILHOUETTE CLUSTER FINAL
# ============================================================

# Silhouette Score
silhouette_final = silhouette_score(
    X_dense,
    labels_final,
    metric="euclidean"
)

# Davies-Bouldin Index
dbi_final = davies_bouldin_score(
    X_dense,
    labels_final
)

summary_final = pd.DataFrame([{
    "jumlah_data": len(data),
    "jumlah_cluster": len(np.unique(labels_final)),
    "k_target": K_FINAL,
    "silhouette_score": silhouette_final,
    "davies_bouldin_index": dbi_final,
    "representation": "TF-IDF",
    "linkage": "Ward",
    "distance": "Euclidean"
}])

summary_final.to_csv(
    os.path.join(OUTPUT_DIR, "08_ringkasan_final.csv"),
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
        .head(5)
    )
    print(f"Cluster {c} ({jumlah} parfum): {list(top_notes.index)}")


# ============================================================
# 14. EVALUASI EKSTERNAL (VALIDASI KE KOLOM FAMILY & CHARACTER)
# ============================================================
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

print(f"\n=== VALIDASI EKSTERNAL TERHADAP LABEL DATASET (k={K_FINAL}) ===")

# Ambil kolom family dan character dari df awal sesuai indeks yang lolos filter
df_valid = df.loc[data["id"].index].copy()
# Lebih aman merge berdasarkan 'id' agar urutan 100% akurat
df_eval_eks = data[["id", "cluster"]].merge(
    df[["id", "family", "character"]], on="id", how="left"
)

# 1. Hitung ARI & NMI terhadap 'family' (hanya baris yang family-nya tidak kosong)
valid_fam = df_eval_eks.dropna(subset=["family"])
ari = adjusted_rand_score(valid_fam["family"], valid_fam["cluster"])
nmi = normalized_mutual_info_score(valid_fam["family"], valid_fam["cluster"])
print(f"Adjusted Rand Index (ARI) vs Family : {ari:.4f}")
print(f"Normalized Mutual Info (NMI) vs Family: {nmi:.4f}")

# 2. Tampilkan Top 3 Family & Character dominan per Cluster
print("\n=== PROFIL FAMILY & CHARACTER DOMINAN PER CLUSTER ===")
for c in sorted(df_eval_eks["cluster"].unique()):
    sub = df_eval_eks[df_eval_eks["cluster"] == c]
    top_fam = sub["family"].dropna().value_counts().head(3).to_dict()
    
    # Pecah multi-label character
    chars = sub["character"].dropna().str.split(";").explode().str.strip()
    top_char = chars[chars != ""].value_counts().head(4).to_dict()
    
    print(f"Cluster {c} ({len(sub)} parfum):")
    print(f"  - Top Family   : {top_fam}")
    print(f"  - Top Character: {top_char}")