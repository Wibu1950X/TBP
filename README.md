# ScentFinder — revised methodology

Versi baru, terpisah dari file proyek lama. Python 3.11/3.12 disarankan. Dataset asli disertakan di `data/perfumes.csv`; laporan/PPT dan desain antarmuka lama belum diubah.

## Cara menjalankan

Ekstrak ZIP, buka folder `ScentFinder_415` di VS Code, buka Terminal:

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

Semua hasil masuk ke `results/`. Tahapan dapat dijalankan satu per satu sesuai urutan, misalnya `python experiments/01_eda_preprocessing.py`. Jika konfigurasi berubah, jalankan seluruh pipeline lagi agar artefak tidak bercampur dengan konfigurasi lama.

Opsional, prototipe aplikasi sederhana dengan fitur rekomendasi global/seklaster, perbandingan dua parfum dan eksplorasi hasil:

```bash
python -m pip install -r requirements-app.txt
python -m streamlit run app.py
```

App ini adalah prototipe pengganti sementara, bukan hasil refactor visual UI lama. Logika rekomendasinya menggunakan ruang fitur final yang sama dengan Ward, bukan cosine. App dapat dibuka setelah pipeline selesai.

## Tahapan dan keputusan

1. `01_eda_preprocessing.py`: cek ID unik, missing value, duplikasi; hanya pertahankan parfum dengan 3 lapisan nonkosong setelah cleaning. Case folding, pemisahan `;`/`,`, normalisasi Unicode, pertahankan angka dan huruf, frasa dengan underscore, hapus pengulangan dalam lapisan sama, gabungkan notes tanpa prefix per note; pertahankan tiga token penanda terpisah top, heart, base agar kompatibel dengan 415 fitur lama. Tidak menyamakan sinonim. Notes asli tetap disimpan untuk tampilan.
2. `02_feature_extraction.py`: TF-IDF unigram, `norm='l2'`. Tiga token penanda terpisah dipertahankan demi 415 fitur (412 notes + 3 penanda); unigram TF-IDF tidak mempertahankan posisi notes. Ketiga penanda konstan ikut memengaruhi geometri dan tidak ditampilkan dalam profil aroma. ID disimpan bersama setiap matriks.
3. `03_svd_experiment.py`: randomized SVD, iterasi default 5, seed 42. Uji dimensi 5,10,15,20,30,50,75,100,150,200,300,400. Hitung explained variance, Spearman rank correlation atas seluruh pasangan jarak Euclidean, top-10 neighbor overlap tanpa diri sendiri, serta relative distance error. Jarak dibulatkan 12 desimal saat ranking untuk menangani noise floating point; top-10 ties menggunakan urutan data. Banyak pasangan tanpa notes bersama dapat memiliki jarak identik (sqrt(2)), sehingga korelasi ranking harus ditafsirkan hati-hati. Pilih dimensi terkecil di antara kandidat yang memenuhi EV >=70%, korelasi >=0,90, overlap >=80%; jika tidak ada, gunakan TF-IDF asli. Ambang adalah kriteria operasional proyek, bukan standar universal. Baseline tanpa SVD memiliki skor preservasi 1 secara definisi, bukan hasil fitting. Tidak menormalisasi ulang hasil SVD.
4. `04_clustering_experiment.py`: Ward + Euclidean pada representasi terpilih. Uji k=2–30; perluas sampai 50 jika optimum salah satu metrik tepat di batas atas awal. `cut_tree` memberi tepat k kelompok, termasuk saat tinggi penggabungan berulang. Silhouette maksimum menjadi kriteria utama; DBI memecahkan tie persis dan menjadi diagnostik; jika masih tie, pilih k lebih kecil. Laporkan optimum DBI juga dan ukuran cluster. Bila optimum tetap di batas atas, catat bahwa pencarian belum menyeluruh. Tidak ada Calinski-Harabasz. Stability dihitung sebagai diagnostik setelah seleksi; tidak mengubah aturan pemilihan k. Pembanding tanpa SVD dievaluasi pada TF-IDF asli, dengan k yang sama dan k terbaik baseline. Jika representasi final tanpa SVD, perbandingan tersebut identik secara definisi.
5. `05_final_clustering.py`: simpan assignment, fitur, centroid, dan ringkasan; garis cut hanya ada bila tinggi yang bersebelahan berbeda.
6. `06_validation.py`: kohesi Euclidean ke centroid sendiri (lebih kecil lebih kompak), jarak ke centroid pesaing (lebih besar relatif lebih jauh), margin pesaing minus sendiri, silhouette individual; ARI/NMI hanya terhadap family setelah model dipilih. Family adalah label referensi katalog, bukan ground truth sensoris. Character multi-label untuk deskripsi; profil notes memakai rata-rata TF-IDF dan prevalensi secara terpisah.
7. `07_visualization.py`: missing value, frekuensi notes per tier, 3 kurva SVD, 2 kurva k, dendrogram, silhouette plot, co-occurrence pooled notes, family heatmap, t-SNE. t-SNE hanya visualisasi; covariance ellipse dimatikan secara default dan dapat diaktifkan lewat `config.py` (cakupan teoretis, bukan confidence interval centroid).

8. `08_stability.py`: 20 kali subsampling 80% tanpa pengembalian, clustering ulang pada representasi tetap, bandingkan dengan partisi penuh pada ID yang sama menggunakan ARI untuk semua k. Hasil berupa CSV dan grafik mean ± SD. Ini bukan uji stabilitas seluruh pipeline.

## Output utama

| Lokasi | Isi |
|---|---|
| `results/preprocessing/` | EDA, data bersih, data tereliminasi, distribusi notes |
| `results/features/` | TF-IDF CSV/NPZ, vocabulary, vectorizer |
| `results/svd_experiment/` | evaluasi SVD, selection.json, model, fitur terpilih |
| `results/clustering_experiment/` | evaluasi k, linkage, baseline dan selection.json |
| `results/final_model/` | cluster, centroid, fitur final, evaluasi internal/eksternal dan profil |
| `results/visualizations/` | grafik dan data visualisasi |
| `results/environment.json` | versi library hasil pengujian |

Tidak ada dimensi SVD maupun jumlah klaster final hardcoded. Perubahan angka/label antarversi library dapat terjadi; gunakan environment.json untuk reproduksi versi pengujian. File joblib hanya boleh dimuat dari sumber tepercaya.

## Interpretasi

Hasil seleksi adalah konfigurasi terbaik menurut kriteria yang ditetapkan, bukan jaminan bahwa data mempunyai klaster alami atau model menghasilkan dupe sensoris. Jika silhouette mendekati nol, laporkan pemisahan lemah. Jika DBI minimum di batas pencarian, pertimbangkan perluasan rentang; jangan memaksa k tertentu. Rekomendasi mencari jarak Euclidean terkecil, tanpa mengubahnya menjadi persentase kemiripan.
