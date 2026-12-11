"""
ScentFinder - Perfume Dupe & Scent Finder
Proyek Data Mining - Streamlit App (Dark Encyclopedia UI)

Jalankan dengan:
    python -m streamlit run app.py

File yang dibutuhkan (satu folder dengan app.py):
    - perfumes.csv (dataset awal untuk metadata merek, konsentrasi, musim, deskripsi, URL)
    - hasil_clustering/07_hasil_clustering.csv (dihasilkan otomatis oleh cluster3notes.py)
    - hasil_clustering/02_matriks_tfidf.csv (dihasilkan otomatis oleh cluster3notes.py)
    - hasil_clustering/08_evaluasi_k.csv, 10_ringkasan_final.csv, 05_dendrogram.png,
      11_heatmap_cooccurrence.png, 14_visualisasi_tsne.png,
      15_visualisasi_tsne_ellipse.png (Modeling Overview)
    - hasil_clustering/17_label_semua_k.csv, 18_k_terpilih.csv (K Exploration)
"""
from __future__ import annotations

from pathlib import Path
from base64 import b64encode

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi Halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ScentFinder - Perfume Dupe & Clustering",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
RAW_PERFUMES_PATH = BASE_DIR / "perfumes.csv"
RESULT_DIR = BASE_DIR / "hasil_clustering"

CLUSTERED_PATH = RESULT_DIR / "07_hasil_clustering.csv"
TFIDF_PATH = RESULT_DIR / "02_matriks_tfidf.csv"
EVAL_K_PATH = RESULT_DIR / "08_evaluasi_k.csv"
SUMMARY_PATH = RESULT_DIR / "10_ringkasan_final.csv"
SVD_VAR_PATH = RESULT_DIR / "06_explained_variance_svd.csv"
EXT_VAL_PATH = RESULT_DIR / "16_validasi_eksternal.csv"

# Nomor cluster dinamis; nama aroma lama tidak berlaku setelah k utama berubah.
CLUSTER_LABELS = {}
CLUSTER_SHORT = {}

NON_FEATURE_COLUMNS = {
    "unnamed: 0", "index", "id", "name", "cluster_hc", "cluster",
    "cluster_km", "cluster_kmeans", "top", "heart", "base"
}

SMALL_WORDS = {
    "de", "du", "des", "la", "le", "et", "of", "and", "the", "a", "en", "da", "di", "del"
}

CONC_MAP = {
    "eau-de-parfum": "Eau de Parfum",
    "eau-de-toilette": "Eau de Toilette",
    "eau-de-cologne": "Eau de Cologne",
    "extrait": "Extrait de Parfum",
    "extrait-de-parfum": "Extrait de Parfum",
    "parfum": "Parfum",
    "tidak diketahui": "Tidak Diketahui",
}

TEAL = "#2DD4BF"
SLATE_BAR = "#475569"

# ---------------------------------------------------------------------------
# Custom CSS - Fragrantica-Inspired Dark Encyclopedia UI (Zero Emoji)
# ---------------------------------------------------------------------------
CSS = """
<style>
#MainMenu, footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stAppDeployButton"] {
    display: none !important;
    visibility: hidden !important;
}

header[data-testid="stHeader"] {
    background: transparent;
    height: 0.75rem;
}

.block-container {
    padding-top: 1.25rem;
    padding-bottom: 3.5rem;
    max-width: 1380px;
}

/* Top Navbar */
.fr-navbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    padding: 0.35rem 0 0.95rem 0;
    margin-bottom: 0.9rem;
    border-bottom: 1px solid #232A31;
    flex-wrap: wrap;
}
.fr-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}
.fr-mark {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: linear-gradient(135deg, #E11D48 0%, #9F1239 100%);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 0.95rem;
    letter-spacing: 0.02em;
    flex-shrink: 0;
}
.fr-wordmark {
    font-size: 1.32rem;
    font-weight: 300;
    letter-spacing: 0.22em;
    color: #F8FAFC;
    line-height: 1.1;
    text-transform: uppercase;
}
.fr-tagline {
    font-size: 0.65rem;
    letter-spacing: 0.16em;
    color: #94A3B8;
    text-transform: uppercase;
    margin-top: 0.18rem;
}
.fr-nav-stats {
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
}
.fr-nav-pill {
    font-size: 0.75rem;
    color: #CBD5E1;
    background: #1A1F24;
    border: 1px solid #2A3138;
    border-radius: 999px;
    padding: 0.28rem 0.75rem;
}
.fr-nav-pill strong {
    color: #2DD4BF;
    font-weight: 600;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.8rem;
    border-bottom: 1px solid #232A31;
    margin-bottom: 1.15rem;
}
.stTabs button[data-baseweb="tab"] {
    padding: 0.55rem 0.1rem;
    background: transparent;
}
.stTabs button[data-baseweb="tab"] p {
    font-size: 0.88rem;
    font-weight: 500;
    color: #94A3B8;
    letter-spacing: 0.02em;
}
.stTabs button[aria-selected="true"] p {
    color: #F8FAFC;
    font-weight: 600;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #2DD4BF;
    height: 2px;
}

/* Search & Widget Inputs */
[data-testid="stWidgetLabel"] p {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #94A3B8;
}
[data-baseweb="select"] > div {
    background-color: #1A1F24 !important;
    border-color: #2E3740 !important;
    border-radius: 8px !important;
}
[data-baseweb="select"] > div:focus-within {
    border-color: #2DD4BF !important;
    box-shadow: 0 0 0 1px rgba(45, 212, 191, 0.35) !important;
}

/* Native Metrics */
[data-testid="stMetric"] {
    background: #1A1F24;
    border: 1px solid #262D34;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
}
[data-testid="stMetricLabel"] p {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #94A3B8;
}
[data-testid="stMetricValue"] {
    font-size: 1.5rem;
    font-weight: 700;
    color: #F8FAFC;
}

/* Section Title */
.fr-sec-head {
    margin: 0.15rem 0 0.85rem 0;
}
.fr-sec-title {
    font-size: 1.06rem;
    font-weight: 600;
    color: #F8FAFC;
    margin: 0;
}
.fr-sec-line {
    height: 2px;
    width: 100%;
    background: #232A31;
    margin-top: 0.4rem;
    position: relative;
}
.fr-sec-line::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    width: 58px;
    height: 2px;
    background: #2DD4BF;
}
.fr-sec-sub {
    font-size: 0.82rem;
    color: #94A3B8;
    margin: 0.4rem 0 0 0;
}

/* Spotlight Hero Card (Replaces Main Bottle Image) */
.fr-spotlight {
    background: linear-gradient(145deg, #1D232A 0%, #171C21 62%, #132224 100%);
    border: 1px solid #2B343C;
    border-radius: 12px;
    padding: 1.45rem 1.55rem;
    margin-bottom: 1.15rem;
}
.fr-spot-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.75rem;
}
.fr-cluster-badge {
    display: inline-block;
    font-size: 0.74rem;
    font-weight: 600;
    color: #2DD4BF;
    background: rgba(45, 212, 191, 0.1);
    border: 1px solid rgba(45, 212, 191, 0.32);
    border-radius: 999px;
    padding: 0.24rem 0.75rem;
    letter-spacing: 0.02em;
}
.fr-spot-meta {
    font-size: 0.76rem;
    color: #94A3B8;
    font-weight: 500;
}
.fr-spot-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.02em;
    line-height: 1.18;
    margin: 0;
}
.fr-spot-house {
    font-size: 0.96rem;
    font-weight: 500;
    color: #2DD4BF;
    margin: 0.25rem 0 0.85rem 0;
}
.fr-spot-desc {
    font-size: 0.88rem;
    color: #CBD5E1;
    line-height: 1.6;
    margin: 0 0 1.15rem 0;
}

/* Fragrance Pyramid Box inside Spotlight */
.fr-pyramid {
    background: rgba(15, 19, 23, 0.55);
    border: 1px solid #262E36;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    margin-bottom: 1.05rem;
}
.fr-pyr-head {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94A3B8;
    margin-bottom: 0.7rem;
}
.fr-pyr-row {
    display: grid;
    grid-template-columns: 112px 1fr;
    align-items: start;
    gap: 0.65rem;
    padding: 0.45rem 0;
    border-top: 1px solid #20272E;
}
.fr-pyr-row:first-of-type {
    border-top: none;
    padding-top: 0;
}
.fr-pyr-tier {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding-top: 0.22rem;
}
.tier-top { color: #38BDF8; }
.tier-heart { color: #FBBF24; }
.tier-base { color: #FB7185; }
.tier-gen { color: #2DD4BF; }

.fr-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
}
.fr-pill {
    display: inline-block;
    font-size: 0.76rem;
    font-weight: 500;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    background: #232A32;
    color: #E2E8F0;
    border: 1px solid #323C46;
}
.fr-pill-top {
    background: rgba(56, 189, 248, 0.1);
    color: #BAE6FD;
    border-color: rgba(56, 189, 248, 0.28);
}
.fr-pill-heart {
    background: rgba(251, 191, 36, 0.1);
    color: #FDE68A;
    border-color: rgba(251, 191, 36, 0.28);
}
.fr-pill-base {
    background: rgba(251, 113, 133, 0.1);
    color: #FECDD3;
    border-color: rgba(251, 113, 133, 0.28);
}
.fr-pill-match {
    background: rgba(45, 212, 191, 0.14);
    color: #5EEAD4;
    border-color: rgba(45, 212, 191, 0.42);
    font-weight: 600;
}
.fr-pill-more {
    background: transparent;
    color: #94A3B8;
    border: 1px dashed #3B4652;
}

/* Spotlight Bottom Metadata Strip */
.fr-attr-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    padding-top: 0.9rem;
    border-top: 1px solid #262E36;
}
.fr-attr-k {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 0.18rem;
}
.fr-attr-v {
    font-size: 0.83rem;
    color: #E2E8F0;
    line-height: 1.38;
}

/* Right Sidebar Panel (Perfume Encyclopedia & Top Popular) */
.fr-side-panel {
    background: #1A1F24;
    border: 1px solid #262D34;
    border-radius: 12px;
    padding: 1.15rem 1.2rem;
    margin-bottom: 1rem;
}
.fr-side-title {
    font-size: 0.96rem;
    font-weight: 600;
    color: #F8FAFC;
    margin: 0;
}
.fr-side-rule {
    height: 2px;
    background: #252D35;
    margin: 0.45rem 0 0.95rem 0;
    position: relative;
}
.fr-side-rule::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    width: 72px;
    height: 2px;
    background: #E2E8F0;
}
.fr-kv-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    padding: 0.36rem 0;
    font-size: 0.84rem;
    border-bottom: 1px solid #222830;
}
.fr-kv-row:last-of-type {
    border-bottom: none;
}
.fr-kv-k {
    color: #94A3B8;
}
.fr-kv-v {
    color: #F8FAFC;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}

/* Mini Equalizer Bar Strip (Cluster Distribution) */
.fr-eq-wrap {
    margin-top: 0.85rem;
    padding-top: 0.7rem;
    border-top: 1px solid #222830;
}
.fr-eq-cap {
    font-size: 0.68rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 0.45rem;
}
.fr-eq-bars {
    display: flex;
    gap: 0.35rem;
    align-items: end;
    height: 54px;
}
.fr-eq-col {
    flex: 1;
    min-width: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    height: 100%;
    justify-content: flex-end;
    gap: 0.25rem;
}
.fr-eq-bar {
    width: 100%;
    border-radius: 3px 3px 1px 1px;
    background: #334155;
    min-height: 6px;
}
.fr-eq-bar-active {
    background: #2DD4BF;
}
.fr-eq-lbl {
    font-size: 0.66rem;
    color: #94A3B8;
}
.fr-eq-lbl-active {
    color: #2DD4BF;
    font-weight: 700;
}

/* Popular Feed Item */
.fr-pop-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.6rem;
    padding: 0.55rem 0;
    border-bottom: 1px solid #222830;
}
.fr-pop-item:last-child {
    border-bottom: none;
    padding-bottom: 0;
}
.fr-pop-name {
    font-size: 0.86rem;
    font-weight: 600;
    color: #2DD4BF;
    line-height: 1.25;
}
.fr-pop-house {
    font-size: 0.76rem;
    color: #94A3B8;
    margin-top: 0.1rem;
}
.fr-pop-right {
    text-align: right;
    flex-shrink: 0;
}
.fr-pop-rank {
    font-size: 0.72rem;
    font-weight: 600;
    color: #CBD5E1;
}
.fr-pop-sim {
    font-size: 0.7rem;
    color: #64748B;
}

/* Recommendation Card */
.fr-rec-card {
    background: #1A1F24;
    border: 1px solid #262D34;
    border-radius: 11px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    transition: border-color 0.15s ease;
}
.fr-rec-card:hover {
    border-color: #2DD4BF;
}
.fr-rec-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 0.9rem;
}
.fr-rec-rank {
    display: inline-block;
    font-size: 0.7rem;
    font-weight: 700;
    color: #94A3B8;
    background: #232A32;
    border: 1px solid #2E3740;
    border-radius: 4px;
    padding: 0.1rem 0.42rem;
    margin-right: 0.45rem;
    vertical-align: 2px;
}
.fr-rec-name {
    font-size: 1.02rem;
    font-weight: 700;
    color: #F8FAFC;
}
.fr-rec-sub {
    font-size: 0.82rem;
    color: #94A3B8;
    margin-top: 0.18rem;
}
.fr-rec-sub span {
    color: #2DD4BF;
    font-weight: 500;
}
.fr-rec-score-wrap {
    text-align: right;
    flex-shrink: 0;
}
.fr-rec-score {
    font-size: 1.22rem;
    font-weight: 700;
    color: #2DD4BF;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}
.fr-rec-match-lbl {
    font-size: 0.68rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #64748B;
}
.fr-bar-track {
    height: 4px;
    width: 100%;
    background: #232A32;
    border-radius: 99px;
    overflow: hidden;
    margin: 0.65rem 0 0.72rem 0;
}
.fr-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #14B8A6 0%, #2DD4BF 100%);
    border-radius: 99px;
}
.fr-rec-foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    padding-top: 0.6rem;
    margin-top: 0.65rem;
    border-top: 1px solid #222830;
    font-size: 0.78rem;
    color: #94A3B8;
    flex-wrap: wrap;
}
.fr-rec-foot strong {
    color: #CBD5E1;
}
.fr-link {
    font-size: 0.78rem;
    font-weight: 600;
    color: #2DD4BF !important;
    text-decoration: none;
}
.fr-link:hover {
    text-decoration: underline;
}

/* Signature Note Mini Bar */
.fr-sig-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.45rem;
    font-size: 0.78rem;
}
.fr-sig-name {
    width: 102px;
    color: #CBD5E1;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.fr-sig-track {
    flex: 1;
    height: 6px;
    background: #232A32;
    border-radius: 99px;
    overflow: hidden;
}
.fr-sig-fill {
    height: 100%;
    background: #2DD4BF;
    border-radius: 99px;
}
.fr-sig-val {
    width: 44px;
    text-align: right;
    color: #94A3B8;
    font-variant-numeric: tabular-nums;
}

/* Pipeline Step Card (Tab 4) */
.fr-step-card {
    background: #1A1F24;
    border: 1px solid #262D34;
    border-radius: 10px;
    padding: 1rem 1.1rem;
    min-height: 132px;
}
.fr-step-num {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2DD4BF;
}
.fr-step-title {
    font-size: 0.94rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0.35rem 0 0.3rem 0;
}
.fr-step-body {
    font-size: 0.81rem;
    color: #94A3B8;
    line-height: 1.5;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Kompatibilitas Streamlit
# ---------------------------------------------------------------------------
cache_data = getattr(st, "cache_data", None) or st.cache


def safe_bar_chart(data: pd.DataFrame | pd.Series, color=None, horizontal: bool = False) -> None:
    kwargs = {}
    if color is not None:
        kwargs["color"] = color
    if horizontal:
        kwargs["horizontal"] = True
    try:
        st.bar_chart(data, use_container_width=True, **kwargs)
    except TypeError:
        try:
            st.bar_chart(data, use_container_width=True)
        except TypeError:
            st.bar_chart(data)


def safe_dataframe(data: pd.DataFrame, hide_index: bool = True) -> None:
    try:
        st.dataframe(data, use_container_width=True, hide_index=hide_index)
    except TypeError:
        st.dataframe(data)


def safe_image(path: Path, caption: str, width: int = 640) -> None:
    # Keep the original PNG bytes. CSS controls the displayed size only,
    # avoiding the server-side resize done by st.image(width=...).
    image_bytes = path.read_bytes()
    encoded = b64encode(image_bytes).decode("ascii")
    st.markdown(
        f'<div style="width:100%;max-width:{int(width)}px;margin:0 auto;">'
        f'<img src="data:image/png;base64,{encoded}" alt="{esc(caption)}" '
        'style="display:block;width:100%;height:auto;border-radius:8px;" />'
        '</div>',
        unsafe_allow_html=True,
    )
    st.caption(caption)
    st.download_button(
        "Unduh PNG resolusi asli",
        data=image_bytes,
        file_name=path.name,
        mime="image/png",
        key=f"original_png_{path.stem}",
    )


# ---------------------------------------------------------------------------
# Helper Teks & Format
# ---------------------------------------------------------------------------
def esc(value) -> str:
    s = "" if value is None else str(value)
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("$", "&#36;")
    )


def smart_title(text: str) -> str:
    words = str(text).split()
    out = []
    for i, w in enumerate(words):
        lw = w.lower()
        out.append(lw if (i > 0 and lw in SMALL_WORDS) else lw[:1].upper() + lw[1:])
    return " ".join(out)


def clean_conc(value) -> str:
    if pd.isna(value) or not str(value).strip():
        return "Tidak Diketahui"
    key = str(value).strip().lower()
    if key in CONC_MAP:
        return CONC_MAP[key]
    return smart_title(key.replace("-", " ").replace("_", " "))


def split_items(value) -> list[str]:
    if pd.isna(value):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for part in str(value).split(";"):
        clean = " ".join(part.strip().replace("_", " ").split())
        if not clean or clean.lower() == "nan":
            continue
        formatted = smart_title(clean)
        if formatted.lower() not in seen:
            seen.add(formatted.lower())
            out.append(formatted)
    return out


def pretty_feature(col: str) -> str:
    text = str(col).strip()
    for prefix in ("tfidf_", "note_", "notes_"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):]
            break
    return smart_title(text.replace("_", " ").replace("-", " "))


def cluster_label(cid: int) -> str:
    return CLUSTER_LABELS.get(int(cid), f"Klaster {int(cid)}") if cid >= 0 else "Tidak Berklaster"


def fmt_int(n: int | float) -> str:
    return f"{int(n):,}".replace(",", ".")


def shorten(text: str, max_len: int = 240) -> str:
    s = str(text).strip()
    if len(s) <= max_len:
        return s
    return s[:max_len].rsplit(" ", 1)[0] + "..."


def section_header(title: str, desc: str = "") -> None:
    desc_html = f'<p class="fr-sec-sub">{esc(desc)}</p>' if desc else ""
    st.markdown(
        f'<div class="fr-sec-head">'
        f'<h3 class="fr-sec-title">{esc(title)}</h3>'
        f'<div class="fr-sec-line"></div>'
        f'{desc_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pemuatan Data (Cached)
# ---------------------------------------------------------------------------
@cache_data(show_spinner="Memuat data parfum...")
def load_data():
    clust_df = pd.read_csv(CLUSTERED_PATH).reset_index(drop=True)
    tfidf_raw = pd.read_csv(TFIDF_PATH).reset_index(drop=True)

    # Gabungkan metadata lengkap dari perfumes.csv berdasarkan kolom 'id'
    if RAW_PERFUMES_PATH.exists():
        meta_df = pd.read_csv(RAW_PERFUMES_PATH)
        # Gunakan notes asli untuk tampilan piramida, bukan token hasil preprocessing.
        clust_df = clust_df.drop(columns=[c for c in ("top_notes", "heart_notes", "base_notes") if c in meta_df.columns], errors="ignore")
        meta_cols = [c for c in meta_df.columns if c not in clust_df.columns or c == "id"]
        df = clust_df.merge(meta_df[meta_cols], on="id", how="left", validate="one_to_one")
    else:
        df = clust_df.copy()

    # Ambil hanya kolom fitur TF-IDF numerik (tanpa id, name, top, heart, base)
    tfidf_raw = tfidf_raw.set_index("id", verify_integrity=True).loc[df["id"]].reset_index()
    feat_raw = tfidf_raw.select_dtypes(include=[np.number])
    keep_cols = [c for c in feat_raw.columns if str(c).strip().lower() not in NON_FEATURE_COLUMNS]
    feat_df = feat_raw[keep_cols].fillna(0.0).reset_index(drop=True)

    for col in ("name", "house", "family", "secondary_family", "description", "url"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()

    if "notes" not in df.columns:
        df["notes"] = (
            df.get("top_notes", pd.Series([""] * len(df))).fillna("") + ";" +
            df.get("heart_notes", pd.Series([""] * len(df))).fillna("") + ";" +
            df.get("base_notes", pd.Series([""] * len(df))).fillna("")
        )

    df["conc_clean"] = df.get("concentration", pd.Series([""] * len(df))).map(clean_conc)
    df["character_list"] = df.get("character", pd.Series([""] * len(df))).map(split_items)
    df["seasons_list"] = df.get("seasons", pd.Series([""] * len(df))).map(split_items)
    df["times_list"] = df.get("times_of_day", pd.Series([""] * len(df))).map(split_items)
    df["top_list"] = df.get("top_notes", pd.Series([""] * len(df))).map(split_items)
    df["heart_list"] = df.get("heart_notes", pd.Series([""] * len(df))).map(split_items)
    df["base_list"] = df.get("base_notes", pd.Series([""] * len(df))).map(split_items)
    df["notes_list"] = df["notes"].map(split_items)
    df["pop_rank"] = pd.to_numeric(df.get("popularity_rank"), errors="coerce")

    cluster_col = "cluster" if "cluster" in df.columns else "cluster_hc"
    df["cluster_hc"] = pd.to_numeric(df.get(cluster_col), errors="coerce").fillna(-1).astype(int)
    if "cluster_kmeans" in df.columns:
        df["cluster_kmeans"] = pd.to_numeric(df["cluster_kmeans"], errors="coerce").fillna(-1).astype(int)

    labels = df["name"] + " - " + df["house"]
    dup = labels.duplicated(keep=False)
    id_series = df["id"].astype(str) if "id" in df.columns else df.index.astype(str)
    df["display_label"] = labels.where(~dup, labels + " (#" + id_series + ")")

    X = feat_df.to_numpy(dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = np.divide(X, norms, out=np.zeros_like(X), where=norms > 0)
    feat_names = [pretty_feature(c) for c in feat_df.columns]
    return df, X, X_norm, feat_names


# ---------------------------------------------------------------------------
# Logika Perhitungan (NumPy Murni)
# ---------------------------------------------------------------------------
def get_recommendations(
    df: pd.DataFrame,
    X_norm: np.ndarray,
    ref_idx: int,
    top_n: int,
    seasons_filter: list[str],
    conc_filter: list[str],
) -> tuple[list[tuple[int, float]], int]:
    cid = int(df.at[ref_idx, "cluster_hc"])
    if cid < 0:
        return [], 0

    mask = (df["cluster_hc"].to_numpy() == cid)
    mask[ref_idx] = False

    if seasons_filter:
        wanted = set(seasons_filter)
        mask &= df["seasons_list"].map(lambda items: bool(wanted.intersection(items))).to_numpy()

    if conc_filter:
        wanted_conc = set(conc_filter)
        mask &= df["conc_clean"].isin(wanted_conc).to_numpy()

    candidates = np.flatnonzero(mask)
    if len(candidates) == 0:
        return [], 0

    scores = np.clip(X_norm[candidates] @ X_norm[ref_idx], 0.0, 1.0)
    order = np.argsort(-scores)[:top_n]
    return [(int(candidates[i]), float(scores[i])) for i in order], len(candidates)


def compute_centroid_similarity(X_norm: np.ndarray, clusters: np.ndarray, cluster_ids: list[int]) -> np.ndarray:
    centroids = np.vstack([X_norm[clusters == c].mean(axis=0) for c in cluster_ids])
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = np.divide(centroids, c_norms, out=np.zeros_like(centroids), where=c_norms > 0)
    return X_norm @ centroids.T


def count_distribution(series: pd.Series, is_list: bool, total: int, limit: int = 8) -> pd.Series:
    if is_list:
        s = series.explode().dropna()
    else:
        s = series.dropna().astype(str).str.strip()
        s = s[(s != "") & (s != "Tidak Diketahui")]
    vc = s.value_counts().head(limit)
    if total <= 0 or vc.empty:
        return pd.Series(dtype=float)
    return (vc / total * 100.0).round(1)


# ---------------------------------------------------------------------------
# Komponen HTML - Tab 1 (Spotlight, Rekomendasi, Right Encyclopedia Rail)
# ---------------------------------------------------------------------------
def build_pyramid_html(row: pd.Series) -> str:
    has_pyramid = bool(row["top_list"] or row["heart_list"] or row["base_list"])
    if has_pyramid:
        tiers = [
            ("Top Notes", "tier-top", "fr-pill-top", row["top_list"]),
            ("Heart Notes", "tier-heart", "fr-pill-heart", row["heart_list"]),
            ("Base Notes", "tier-base", "fr-pill-base", row["base_list"]),
        ]
        rows_html = []
        for label, t_cls, p_cls, items in tiers:
            pills = "".join(f'<span class="fr-pill {p_cls}">{esc(n)}</span>' for n in items)
            if not pills:
                pills = '<span style="color:#64748B;font-size:0.78rem;">-</span>'
            rows_html.append(
                f'<div class="fr-pyr-row">'
                f'<div class="fr-pyr-tier {t_cls}">{label}</div>'
                f'<div class="fr-pills">{pills}</div>'
                f'</div>'
            )
        inner = "".join(rows_html)
        header = "Fragrance Pyramid (Top | Heart | Base)"
    else:
        pills = "".join(f'<span class="fr-pill">{esc(n)}</span>' for n in row["notes_list"])
        if not pills:
            pills = '<span style="color:#64748B;font-size:0.78rem;">Data notes tidak tersedia.</span>'
        inner = (
            '<div class="fr-pyr-row">'
            '<div class="fr-pyr-tier tier-gen">Main Notes</div>'
            f'<div class="fr-pills">{pills}</div>'
            '</div>'
        )
        header = "Main Aroma Notes"

    return (
        '<div class="fr-pyramid">'
        f'<div class="fr-pyr-head">{header}</div>'
        f'{inner}'
        '</div>'
    )


def render_spotlight_card(row: pd.Series) -> None:
    fam = row["family"] or "-"
    sec_fam = row["secondary_family"]
    if sec_fam and sec_fam.lower() != "tidak diketahui":
        fam = f"{fam} / {sec_fam}"

    rank_str = f"Popularity #{int(row['pop_rank'])}" if pd.notna(row["pop_rank"]) else "Unranked"
    meta_top = f"{row['conc_clean']}  |  {rank_str}"
    char_str = ", ".join(row["character_list"]) if row["character_list"] else "-"
    season_str = ", ".join(row["seasons_list"]) if row["seasons_list"] else "-"
    time_str = ", ".join(row["times_list"]) if row["times_list"] else "-"

    desc_html = (
        f'<p class="fr-spot-desc">{esc(shorten(row["description"]))}</p>'
        if row["description"]
        else ""
    )

    url = row["url"]
    link_html = (
        f'<div style="margin-top:0.85rem;"><a class="fr-link" href="{esc(url)}" target="_blank" '
        f'rel="noopener noreferrer">Open Original Catalog &rarr;</a></div>'
        if url.startswith(("http://", "https://"))
        else ""
    )

    html = (
        '<div class="fr-spotlight">'
        '<div class="fr-spot-top">'
        f'<span class="fr-cluster-badge">{esc(cluster_label(row["cluster_hc"]))}</span>'
        f'<span class="fr-spot-meta">{esc(meta_top)}</span>'
        '</div>'
        f'<h2 class="fr-spot-title">{esc(row["name"])}</h2>'
        f'<div class="fr-spot-house">{esc(row["house"])}</div>'
        f'{desc_html}'
        f'{build_pyramid_html(row)}'
        '<div class="fr-attr-strip">'
        f'<div><div class="fr-attr-k">Family</div><div class="fr-attr-v">{esc(fam)}</div></div>'
        f'<div><div class="fr-attr-k">Character</div><div class="fr-attr-v">{esc(char_str)}</div></div>'
        f'<div><div class="fr-attr-k">Seasons</div><div class="fr-attr-v">{esc(season_str)}</div></div>'
        f'<div><div class="fr-attr-k">Time of Day</div><div class="fr-attr-v">{esc(time_str)}</div></div>'
        '</div>'
        f'{link_html}'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_rec_card(rank: int, row: pd.Series, sim: float, ref_notes: set[str]) -> None:
    pct = max(0.0, min(100.0, sim * 100.0))
    matched = [n for n in row["notes_list"] if n.lower() in ref_notes]
    others = [n for n in row["notes_list"] if n.lower() not in ref_notes]

    pills = [f'<span class="fr-pill fr-pill-match">{esc(n)}</span>' for n in matched]
    max_other = 6
    pills.extend(f'<span class="fr-pill">{esc(n)}</span>' for n in others[:max_other])
    if len(others) > max_other:
        pills.append(f'<span class="fr-pill fr-pill-more">+{len(others) - max_other} lainnya</span>')

    pills_html = "".join(pills) if pills else '<span style="color:#64748B;font-size:0.78rem;">-</span>'
    season_str = ", ".join(row["seasons_list"]) if row["seasons_list"] else "-"
    time_str = ", ".join(row["times_list"]) if row["times_list"] else "-"
    match_lbl = f"{len(matched)} notes cocok" if matched else "Satu klaster"

    url = row["url"]
    link_html = (
        f'<a class="fr-link" href="{esc(url)}" target="_blank" rel="noopener noreferrer">Detail Katalog &rarr;</a>'
        if url.startswith(("http://", "https://"))
        else ""
    )

    html = (
        '<div class="fr-rec-card">'
        '<div class="fr-rec-top">'
        '<div>'
        f'<span class="fr-rec-rank">{rank:02d}</span>'
        f'<span class="fr-rec-name">{esc(row["name"])}</span>'
        f'<div class="fr-rec-sub"><span>{esc(row["house"])}</span> &middot; {esc(row["conc_clean"])} &middot; {esc(row["family"] or "-")}</div>'
        '</div>'
        '<div class="fr-rec-score-wrap">'
        f'<div class="fr-rec-score">{pct:.1f}%</div>'
        f'<div class="fr-rec-match-lbl">{esc(match_lbl)}</div>'
        '</div>'
        '</div>'
        f'<div class="fr-bar-track"><div class="fr-bar-fill" style="width:{pct:.1f}%"></div></div>'
        f'<div class="fr-pills">{pills_html}</div>'
        '<div class="fr-rec-foot">'
        f'<div><strong>Musim:</strong> {esc(season_str)} &nbsp;&middot;&nbsp; <strong>Waktu:</strong> {esc(time_str)}</div>'
        f'{link_html}'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_right_rail(
    df: pd.DataFrame,
    X: np.ndarray,
    X_norm: np.ndarray,
    feat_names: list[str],
    ref_idx: int,
    active_cid: int,
) -> None:
    cl = df["cluster_hc"].to_numpy()
    cluster_ids = sorted(int(c) for c in np.unique(cl) if c >= 0)
    counts = {c: int((cl == c).sum()) for c in cluster_ids}
    max_cnt = max(counts.values()) if counts else 1
    active_cnt = counts.get(active_cid, 0)
    n_houses = int(df["house"].replace("", np.nan).nunique())

    # Panel 1: Dataset Encyclopedia + Mini Cluster Bar Strip
    eq_cols = []
    for c in cluster_ids:
        h_pct = max(14, int(round(counts[c] / max_cnt * 100)))
        bar_cls = "fr-eq-bar fr-eq-bar-active" if c == active_cid else "fr-eq-bar"
        lbl_cls = "fr-eq-lbl fr-eq-lbl-active" if c == active_cid else "fr-eq-lbl"
        eq_cols.append(
            f'<div class="fr-eq-col" title="{esc(cluster_label(c))}: {counts[c]} parfum">'
            f'<div class="{bar_cls}" style="height:{h_pct}%"></div>'
            f'<div class="{lbl_cls}">C{c}</div>'
            f'</div>'
        )

    enc_html = (
        '<div class="fr-side-panel">'
        '<div class="fr-side-title">Dataset Encyclopedia</div>'
        '<div class="fr-side-rule"></div>'
        f'<div class="fr-kv-row"><span class="fr-kv-k">Perfumes</span><span class="fr-kv-v">{fmt_int(len(df))}</span></div>'
        f'<div class="fr-kv-row"><span class="fr-kv-k">Fragrance Houses</span><span class="fr-kv-v">{fmt_int(n_houses)}</span></div>'
        f'<div class="fr-kv-row"><span class="fr-kv-k">TF-IDF Aroma Notes</span><span class="fr-kv-v">{fmt_int(len(feat_names))}</span></div>'
        f'<div class="fr-kv-row"><span class="fr-kv-k">Hierarchical Clusters</span><span class="fr-kv-v">{len(cluster_ids)}</span></div>'
        f'<div class="fr-kv-row"><span class="fr-kv-k">Active Cluster (C{active_cid})</span><span class="fr-kv-v">{fmt_int(active_cnt)} ({active_cnt / max(len(df), 1) * 100:.1f}%)</span></div>'
        '<div class="fr-eq-wrap">'
        '<div class="fr-eq-cap">Cluster Distribution (Active Highlighted)</div>'
        f'<div class="fr-eq-bars">{"".join(eq_cols)}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(enc_html, unsafe_allow_html=True)

    # Panel 2: Top Popular in Active Cluster
    same_cluster_df = df[(df["cluster_hc"] == active_cid) & (df.index != ref_idx)]
    ranked = same_cluster_df.dropna(subset=["pop_rank"]).sort_values("pop_rank").head(6)
    if ranked.empty:
        ranked = same_cluster_df.head(6)

    pop_items = []
    for idx, r in ranked.iterrows():
        sim_val = float(np.clip(X_norm[idx] @ X_norm[ref_idx], 0.0, 1.0)) * 100.0
        rk = f"#{int(r['pop_rank'])}" if pd.notna(r["pop_rank"]) else "-"
        pop_items.append(
            '<div class="fr-pop-item">'
            '<div>'
            f'<div class="fr-pop-name">{esc(r["name"])}</div>'
            f'<div class="fr-pop-house">{esc(r["house"])}</div>'
            '</div>'
            '<div class="fr-pop-right">'
            f'<div class="fr-pop-rank">Rank {rk}</div>'
            f'<div class="fr-pop-sim">{sim_val:.1f}% match</div>'
            '</div>'
            '</div>'
        )

    pop_html = (
        '<div class="fr-side-panel">'
        f'<div class="fr-side-title">Popular in {esc(CLUSTER_SHORT.get(active_cid, f"Cluster {active_cid}"))}</div>'
        '<div class="fr-side-rule"></div>'
        f'{"".join(pop_items) if pop_items else "<div style=color:#64748B;font-size:0.82rem;>Tidak ada data.</div>"}'
        '</div>'
    )
    st.markdown(pop_html, unsafe_allow_html=True)

    # Panel 3: Cluster Signature Notes (Top 6 TF-IDF diff)
    if active_cid >= 0 and (cl == active_cid).any():
        diff = X[cl == active_cid].mean(axis=0) - X.mean(axis=0)
        top_idx = np.argsort(-diff)[:6]
        max_d = max(float(diff[top_idx[0]]), 1e-6)
        sig_rows = []
        for i in top_idx:
            val = max(0.0, float(diff[i]))
            w = min(100.0, val / max_d * 100.0)
            sig_rows.append(
                '<div class="fr-sig-row">'
                f'<div class="fr-sig-name" title="{esc(feat_names[i])}">{esc(feat_names[i])}</div>'
                f'<div class="fr-sig-track"><div class="fr-sig-fill" style="width:{w:.1f}%"></div></div>'
                f'<div class="fr-sig-val">+{val:.3f}</div>'
                '</div>'
            )
        sig_html = (
            '<div class="fr-side-panel">'
            f'<div class="fr-side-title">Signature Notes (Klaster {active_cid})</div>'
            '<div class="fr-side-rule"></div>'
            f'{"".join(sig_rows)}'
            '</div>'
        )
        st.markdown(sig_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 1: Dupe Finder
# ---------------------------------------------------------------------------
def render_tab1(df: pd.DataFrame, X: np.ndarray, X_norm: np.ndarray, feat_names: list[str]) -> None:
    order_indices = (
        df.assign(_sort_name=df["name"].str.lower())
        .sort_values(["pop_rank", "_sort_name"], ascending=[True, True], na_position="last")
        .index.tolist()
    )
    display_map = df["display_label"].to_dict()

    season_order = ["Spring", "Summer", "Autumn", "Fall", "Winter"]
    all_seasons = sorted(
        {s for items in df["seasons_list"] for s in items},
        key=lambda x: (season_order.index(x) if x in season_order else 99, x),
    )
    all_concs = sorted(df["conc_clean"].unique().tolist())

    selected_idx = st.selectbox(
        "Search perfumes or fragrance houses",
        options=order_indices,
        format_func=lambda idx: display_map[idx],
        key="ref_perfume_select",
    )
    ref_row = df.iloc[selected_idx]
    active_cid = int(ref_row["cluster_hc"])

    main_col, rail_col = st.columns([2.15, 0.95], gap="large")

    with main_col:
        render_spotlight_card(ref_row)

        section_header(
            "Recommended Alternatives (Dupe Finder)",
            "Parfum dalam klaster hierarkis yang sama, diurutkan berdasarkan Cosine Similarity fitur TF-IDF.",
        )

        f1, f2, f3 = st.columns([1.0, 1.15, 1.15])
        with f1:
            top_n = st.slider("Jumlah hasil", min_value=5, max_value=15, value=8, step=1)
        with f2:
            f_seasons = st.multiselect("Filter musim", options=all_seasons, placeholder="Semua musim")
        with f3:
            f_concs = st.multiselect("Filter konsentrasi", options=all_concs, placeholder="Semua konsentrasi")

        if np.all(X_norm[selected_idx] == 0):
            st.info(
                "Parfum acuan ini hanya memakai bahan aroma sangat langka sehingga skor kemiripan terbaca 0.0%."
            )

        recs, total_cand = get_recommendations(df, X_norm, selected_idx, top_n, f_seasons, f_concs)
        if not recs:
            st.info("Tidak ada kandidat yang sesuai filter pada klaster ini. Coba longgarkan filter musim atau konsentrasi.")
        else:
            st.caption(
                f"Menampilkan {len(recs)} alternatif terbaik dari {fmt_int(total_cand)} kandidat pada "
                f"{cluster_label(active_cid)}. Pill berwarna teal menandakan notes yang cocok langsung."
            )
            ref_notes = {n.lower() for n in ref_row["notes_list"]}
            for rank, (cand_idx, sim) in enumerate(recs, start=1):
                render_rec_card(rank, df.iloc[cand_idx], sim, ref_notes)

    with rail_col:
        render_right_rail(df, X, X_norm, feat_names, selected_idx, active_cid)


# ---------------------------------------------------------------------------
# Tab 3: Cluster Insights
# ---------------------------------------------------------------------------
def render_tab2(df: pd.DataFrame, X: np.ndarray, X_norm: np.ndarray, feat_names: list[str]) -> None:
    cl = df["cluster_hc"].to_numpy()
    cluster_ids = sorted(int(c) for c in np.unique(cl) if c >= 0)
    if not cluster_ids:
        st.warning("Kolom cluster belum tersedia pada dataset.")
        return

    total_valid = int((cl >= 0).sum())
    counts = {c: int((cl == c).sum()) for c in cluster_ids}
    largest_c = max(counts, key=counts.get)

    section_header(
        "Ringkasan Segmentasi",
        f"Distribusi {len(cluster_ids)} klaster aroma hasil Hierarchical Clustering (Ward Linkage).",
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Parfum Berklaster", fmt_int(total_valid))
    m2.metric("Jumlah Klaster", len(cluster_ids))
    m3.metric("Fitur Notes TF-IDF", fmt_int(len(feat_names)))
    m4.metric("Klaster Terbesar", f"Klaster {largest_c} ({counts[largest_c] / total_valid * 100:.1f}%)")

    gmean = X.mean(axis=0)
    summary_rows = []
    for c in cluster_ids:
        sub = df[cl == c]
        diff = X[cl == c].mean(axis=0) - gmean
        top_khas = [feat_names[i] for i in np.argsort(-diff)[:4]]
        fam_mode = sub["family"].replace("", np.nan).dropna().mode()
        conc_mode = sub["conc_clean"].mode()
        seasons_top = sub["seasons_list"].explode().dropna().value_counts().head(2).index.tolist()
        summary_rows.append(
            {
                "Klaster": cluster_label(c),
                "Jumlah": counts[c],
                "Porsi (%)": round(counts[c] / total_valid * 100, 1),
                "Family Dominan": fam_mode.iloc[0] if not fam_mode.empty else "-",
                "Konsentrasi Utama": conc_mode.iloc[0] if not conc_mode.empty else "-",
                "Musim Teratas": ", ".join(seasons_top) if seasons_top else "-",
                "Notes Khas": ", ".join(top_khas),
            }
        )

    c_left, c_right = st.columns([1.0, 1.75], gap="large")
    with c_left:
        st.markdown("**Jumlah Parfum per Klaster**")
        bar_df = pd.DataFrame(
            {"Jumlah Parfum": [counts[c] for c in cluster_ids]},
            index=[f"Klaster {c}" for c in cluster_ids],
        )
        safe_bar_chart(bar_df, color=TEAL)
    with c_right:
        st.markdown("**Perbandingan Profil Klaster**")
        safe_dataframe(pd.DataFrame(summary_rows), hide_index=True)

    st.divider()
    section_header("Eksplorasi Detail Klaster", "Pilih satu klaster untuk meninjau profil notes dan parfum representatifnya.")

    top_sel, k1, k2, k3 = st.columns([1.5, 0.8, 0.8, 1.1])
    with top_sel:
        sel_c = st.selectbox(
            "Pilih klaster",
            options=cluster_ids,
            format_func=cluster_label,
            key="tab2_cluster_select",
        )

    mask = cl == sel_c
    sub = df[mask]
    Xc = X[mask]
    fam_top = sub["family"].replace("", np.nan).dropna().mode()

    k1.metric("Jumlah Parfum", fmt_int(len(sub)))
    k2.metric("Porsi Data", f"{len(sub) / total_valid * 100:.1f}%")
    k3.metric("Family Dominan", fam_top.iloc[0] if not fam_top.empty else "-")

    chart_l, chart_r = st.columns(2, gap="large")
    with chart_l:
        note_mode = st.radio(
            "Profil Notes (Top 10)",
            options=["Notes Khas (Selisih TF-IDF)", "Notes Dominan (Rata-rata TF-IDF)", "Frekuensi Muncul (%)"],
            horizontal=True,
            key="note_chart_mode",
        )
        if note_mode == "Notes Khas (Selisih TF-IDF)":
            diff = Xc.mean(axis=0) - gmean
            idx = np.argsort(-diff)[:10]
            s_notes = pd.Series([round(float(diff[i]), 4) for i in idx], index=[feat_names[i] for i in idx], name="Selisih TF-IDF")
        elif note_mode == "Notes Dominan (Rata-rata TF-IDF)":
            mean_c = Xc.mean(axis=0)
            idx = np.argsort(-mean_c)[:10]
            s_notes = pd.Series([round(float(mean_c[i]), 4) for i in idx], index=[feat_names[i] for i in idx], name="Rata-rata TF-IDF")
        else:
            freq = (Xc > 0).mean(axis=0) * 100.0
            idx = np.argsort(-freq)[:10]
            s_notes = pd.Series([round(float(freq[i]), 1) for i in idx], index=[feat_names[i] for i in idx], name="% Parfum")
        safe_bar_chart(s_notes, color=TEAL, horizontal=True)

    with chart_r:
        attr_mode = st.radio(
            "Distribusi Atribut (%)",
            options=["Family", "Konsentrasi", "Musim", "Waktu Pakai"],
            horizontal=True,
            key="attr_chart_mode",
        )
        if attr_mode == "Family":
            s_attr = count_distribution(sub["family"], is_list=False, total=len(sub), limit=8)
        elif attr_mode == "Konsentrasi":
            s_attr = count_distribution(sub["conc_clean"], is_list=False, total=len(sub), limit=8)
        elif attr_mode == "Musim":
            s_attr = count_distribution(sub["seasons_list"], is_list=True, total=len(sub), limit=6)
        else:
            s_attr = count_distribution(sub["times_list"], is_list=True, total=len(sub), limit=6)

        if s_attr.empty:
            st.info("Data atribut tidak tersedia pada klaster ini.")
        else:
            safe_bar_chart(s_attr.rename("% Parfum"), color="#38BDF8", horizontal=True)

    sim_mat = compute_centroid_similarity(X_norm, cl, cluster_ids)
    c_pos = cluster_ids.index(sel_c)
    mem_indices = np.flatnonzero(mask)
    c_scores = sim_mat[mem_indices, c_pos]
    top_rep = np.argsort(-c_scores)[:6]

    rep_df = pd.DataFrame(
        [
            {
                "No": rank,
                "Parfum": df.iloc[mem_indices[i]]["name"],
                "Merek": df.iloc[mem_indices[i]]["house"],
                "Konsentrasi": df.iloc[mem_indices[i]]["conc_clean"],
                "Family": df.iloc[mem_indices[i]]["family"] or "-",
                "Kedekatan Centroid": f"{c_scores[i] * 100:.1f}%",
            }
            for rank, i in enumerate(top_rep, start=1)
        ]
    )

    houses_vc = sub["house"].replace("", np.nan).dropna().value_counts().head(6)
    houses_df = pd.DataFrame(
        {
            "Merek": houses_vc.index,
            "Jumlah Parfum": houses_vc.values,
            "Porsi (%)": (houses_vc.values / max(len(sub), 1) * 100).round(1),
        }
    )

    t_left, t_right = st.columns([1.65, 1.0], gap="large")
    with t_left:
        st.markdown("**Parfum Paling Representatif (Terdekat ke Pusat Klaster)**")
        safe_dataframe(rep_df, hide_index=True)
    with t_right:
        st.markdown("**Merek Terbanyak di Klaster Ini**")
        safe_dataframe(houses_df, hide_index=True)


# ---------------------------------------------------------------------------
# Tab 4: Modeling Overview
# ---------------------------------------------------------------------------
def render_tab3(df: pd.DataFrame, X: np.ndarray, X_norm: np.ndarray, base_dir: Path) -> None:
    cl = df["cluster_hc"].to_numpy()
    cluster_ids = sorted(int(c) for c in np.unique(cl) if c >= 0)
    n_feat = X.shape[1]

    section_header("Alur Pemodelan", "Pipeline ekstraksi fitur, reduksi dimensi SVD, segmentasi klaster, dan sistem rekomendasi.")
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    # Cek total explained variance dari file SVD jika tersedia
    svd_info = "Reduksi dimensi matriks TF-IDF ke 15 komponen utama untuk kepadatan jarak."
    if SVD_VAR_PATH.exists():
        try:
            svd_var_df = pd.read_csv(SVD_VAR_PATH)
            if "cumulative_explained_variance" in svd_var_df.columns and not svd_var_df.empty:
                cum_var = float(svd_var_df["cumulative_explained_variance"].iloc[-1]) * 100
                svd_info = f"Reduksi dimensi ke {len(svd_var_df)} komponen utama (Explained Variance: {cum_var:.1f}%)."
        except Exception:
            pass

    steps = [
        ("Tahap 01", "Preprocessing & TF-IDF", f"Notes top/heart/base dibersihkan menjadi {n_feat} fitur aroma TF-IDF."),
        ("Tahap 02", "Truncated SVD", svd_info),
        ("Tahap 03", "Hierarchical Clustering", f"Agglomerative Ward Linkage (Euclidean) menghasilkan k={len(cluster_ids)} klaster."),
        ("Tahap 04", "Cosine Recommendation", "Kandidat dibatasi pada klaster sama lalu diurutkan berdasar Cosine Similarity."),
    ]
    step_cols = st.columns(4, gap="medium")
    for col, (num, title, body) in zip(step_cols, steps):
        with col:
            st.markdown(
                f'<div class="fr-step-card"><div class="fr-step-num">{num}</div>'
                f'<div class="fr-step-title">{esc(title)}</div>'
                f'<div class="fr-step-body">{esc(body)}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:0.85rem'></div>", unsafe_allow_html=True)

    section_header(
        "Kualitas Klaster Internal",
        "Kohesi mengukur kedekatan parfum ke pusat klasternya; Separasi mengukur kedekatan ke pusat klaster lain terdekat.",
    )
    sim_mat = compute_centroid_similarity(X_norm, cl, cluster_ids)

    q_rows = []
    coh_vals, sep_vals = [], []
    all_own, all_oth, all_match = [], [], []
    for pos, cid in enumerate(cluster_ids):
        m = np.flatnonzero(cl == cid)
        own = sim_mat[m, pos]
        oth = np.delete(sim_mat[m], pos, axis=1).max(axis=1) if len(cluster_ids) > 1 else np.zeros(len(m))
        match = sim_mat[m].argmax(axis=1) == pos
        all_own.append(own)
        all_oth.append(oth)
        all_match.append(match)
        coh_vals.append(round(float(own.mean()), 3))
        sep_vals.append(round(float(oth.mean()), 3))
        q_rows.append(
            {
                "Klaster": cluster_label(cid),
                "Jumlah": len(m),
                "Kohesi": round(float(own.mean()), 3),
                "Separasi": round(float(oth.mean()), 3),
                "Margin": round(float(own.mean() - oth.mean()), 3),
                "Cocok Pusat (%)": round(float(match.mean() * 100), 1),
            }
        )

    own_cat = np.concatenate(all_own)
    oth_cat = np.concatenate(all_oth)
    sparsity = float((X == 0).mean() * 100)

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Kohesi Rata-rata", f"{own_cat.mean():.3f}")
    q2.metric("Separasi Rata-rata", f"{oth_cat.mean():.3f}")
    q3.metric("Margin (Kohesi - Separasi)", f"{own_cat.mean() - oth_cat.mean():.3f}")
    q4.metric("Sparsity Matriks TF-IDF", f"{sparsity:.1f}%")

    qa, qb = st.columns([1.45, 1.0], gap="large")
    with qa:
        st.markdown("**Metrik per Klaster**")
        safe_dataframe(pd.DataFrame(q_rows), hide_index=True)
    with qb:
        st.markdown("**Kohesi vs Separasi**")
        cs_df = pd.DataFrame(
            {"Kohesi": coh_vals, "Separasi": sep_vals},
            index=[f"Klaster {c}" for c in cluster_ids],
        )
        safe_bar_chart(cs_df, color=[TEAL, SLATE_BAR])

    st.divider()
    n_comp_str = "15 komponen utama"
    if SVD_VAR_PATH.exists():
        try:
            svd_var_df = pd.read_csv(SVD_VAR_PATH)
            if not svd_var_df.empty:
                n_comp_str = f"{len(svd_var_df)} komponen utama"
        except Exception:
            pass

    st.markdown("**Konfigurasi Model**")
    params_df = pd.DataFrame(
        [
            {"Parameter": "Dataset Bersih", "Nilai": f"{fmt_int(len(df))} parfum"},
            {"Parameter": "Ekstraksi Fitur", "Nilai": f"TF-IDF (gabungan top/heart/base notes -> {fmt_int(n_feat)} fitur)"},
            {"Parameter": "Reduksi Dimensi", "Nilai": f"Truncated SVD ({n_comp_str})"},
            {"Parameter": "Algoritma Utama", "Nilai": "Hierarchical Clustering (Ward Linkage, Euclidean Distance)"},
            {"Parameter": "Jumlah Klaster", "Nilai": f"k = {len(cluster_ids)}"},
            {"Parameter": "Metrik Rekomendasi", "Nilai": "Cosine Similarity (NumPy)"},
        ]
    )
    safe_dataframe(params_df, hide_index=True)
    st.divider()
    section_header(
        "Evaluasi & Visualisasi Hasil Clustering (cluster3notes.py)",
    )

    if SUMMARY_PATH.exists():
        try:
            sum_df = pd.read_csv(SUMMARY_PATH)
            st.markdown("**Ringkasan Model Final**")
            safe_dataframe(sum_df, hide_index=True)
        except Exception:
            st.warning("File 10_ringkasan_final.csv ditemukan tetapi gagal dibaca.")

    if EVAL_K_PATH.exists():
        try:
            ev_df = pd.read_csv(EVAL_K_PATH)
            st.markdown("**Evaluasi Rentang Jumlah Klaster**")
            safe_dataframe(ev_df, hide_index=True)

            if {"k_target", "silhouette_score", "davies_bouldin_index"}.issubset(ev_df.columns):
                ev_indexed = ev_df.set_index("k_target")
                ev_indexed.index = [f"k={x}" for x in ev_indexed.index]
                ec1, ec2 = st.columns(2, gap="large")
                with ec1:
                    st.markdown("**Silhouette Score per k**")
                    safe_bar_chart(ev_indexed[["silhouette_score"]], color=TEAL)
                with ec2:
                    st.markdown("**Davies-Bouldin Index per k**")
                    safe_bar_chart(ev_indexed[["davies_bouldin_index"]], color="#38BDF8")
        except Exception:
            st.warning("File 08_evaluasi_k.csv ditemukan tetapi gagal dibaca.")
    else:
        st.info("File hasil_clustering/08_evaluasi_k.csv belum ditemukan. Jalankan `python cluster3notes.py` terlebih dahulu.")

    st.divider()
    section_header(
        "Evaluasi Eksternal (Validasi terhadap Label Asli Dataset)",
        "Membandingkan hasil klaster berbasis notes dengan label kategori 'family' dan 'character' asli.",
    )

    valid_fam = df[(df["cluster_hc"] >= 0) & (df["family"].str.strip() != "")]
    if not valid_fam.empty:
        ari_val = adjusted_rand_score(valid_fam["family"], valid_fam["cluster_hc"])
        nmi_val = normalized_mutual_info_score(valid_fam["family"], valid_fam["cluster_hc"])
        n_fam = valid_fam["family"].nunique()

        e1, e2, e3 = st.columns(3)
        e1.metric("Adjusted Rand Index (ARI)", f"{ari_val:.4f}")
        e2.metric("Normalized Mutual Info (NMI)", f"{nmi_val:.4f}")
        e3.metric("Kategori Family Unik", f"{n_fam} kategori (vs {len(cluster_ids)} klaster)")

    if EXT_VAL_PATH.exists():
        try:
            ext_df = pd.read_csv(EXT_VAL_PATH)
            st.markdown("**Profil Validasi Eksternal per Klaster (`hasil_clustering/16_validasi_eksternal.csv`)**")
            safe_dataframe(ext_df, hide_index=True)
        except Exception:
            st.warning("File 16_validasi_eksternal.csv ditemukan tetapi gagal dibaca.")
    else:
        st.info("File hasil_clustering/16_validasi_eksternal.csv belum ditemukan.")

    st.divider()
    section_header(
        "Visualisasi Hasil Clustering",
        f"Perbandingan visualisasi t-SNE, dendrogram, dan heatmap pada model utama (k={len(cluster_ids)}).",
    )

    # Dua versi t-SNE memakai koordinat dan label cluster utama yang sama.
    # Ukuran gambar dibatasi agar tidak memenuhi seluruh lebar halaman.
    visualizations = [
        (
            "Visualisasi t-SNE (Tanpa Elips)",
            "14_visualisasi_tsne.png",
            "2D Visualization of Hierarchical Clustering using t-SNE",
        ),
        (
            "Visualisasi t-SNE (Dengan Elips)",
            "15_visualisasi_tsne_ellipse.png",
            "2D t-SNE Visualization with Covariance Ellipses",
        ),
        (
            "Visualisasi Dendrogram (Hierarchical Clustering)",
            "05_dendrogram.png",
            "Dendrogram Hierarchical Clustering - Ward Linkage",
        ),
        (
            "Heatmap Co-occurrence Fragrance Notes (Top 25)",
            "11_heatmap_cooccurrence.png",
            "Heatmap Co-occurrence of Fragrance Notes",
        ),
    ]

    for start in (0, 2):
        cols = st.columns(2, gap="large")
        for col, (title, filename, caption) in zip(cols, visualizations[start:start + 2]):
            with col:
                st.markdown(f"**{title}**")
                image_path = RESULT_DIR / filename
                if image_path.exists():
                    safe_image(image_path, caption=caption, width=640)
                else:
                    st.info(f"Gambar hasil_clustering/{filename} belum ditemukan. Jalankan cluster3notes.py.")


# ---------------------------------------------------------------------------
# Tab 5: Compare Perfumes (Side-by-Side Comparison Tool)
# ---------------------------------------------------------------------------
def render_tab4(df: pd.DataFrame, X_norm: np.ndarray) -> None:
    section_header(
        "Compare Two Perfumes",
        "Bandingkan kemiripan vektor TF-IDF, kesamaan klaster, dan irisan komposisi notes antara dua parfum.",
    )

    order_indices = (
        df.assign(_sort_name=df["name"].str.lower())
        .sort_values(["pop_rank", "_sort_name"], ascending=[True, True], na_position="last")
        .index.tolist()
    )
    display_map = df["display_label"].to_dict()

    c_sel1, c_sel2 = st.columns(2, gap="large")
    with c_sel1:
        idx_a = st.selectbox(
            "Parfum A",
            options=order_indices,
            index=0,
            format_func=lambda idx: display_map[idx],
            key="cmp_perfume_a",
        )
    with c_sel2:
        default_b = 1 if len(order_indices) > 1 else 0
        idx_b = st.selectbox(
            "Parfum B",
            options=order_indices,
            index=default_b,
            format_func=lambda idx: display_map[idx],
            key="cmp_perfume_b",
        )

    row_a = df.iloc[idx_a]
    row_b = df.iloc[idx_b]

    sim_score = float(np.clip(X_norm[idx_a] @ X_norm[idx_b], 0.0, 1.0)) * 100.0
    same_cluster = int(row_a["cluster_hc"]) == int(row_b["cluster_hc"])

    notes_a_map = {n.lower(): n for n in row_a["notes_list"]}
    notes_b_map = {n.lower(): n for n in row_b["notes_list"]}
    shared_keys = [k for k in notes_a_map if k in notes_b_map]
    only_a = [notes_a_map[k] for k in notes_a_map if k not in notes_b_map]
    only_b = [notes_b_map[k] for k in notes_b_map if k not in notes_a_map]
    shared_notes = [notes_a_map[k] for k in shared_keys]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cosine Similarity", f"{sim_score:.1f}%")
    m2.metric("Status Klaster", "Satu Klaster" if same_cluster else "Berbeda Klaster")
    m3.metric("Notes Beririsan", f"{len(shared_notes)} bahan")
    m4.metric("Total Notes Unik", f"{len(notes_a_map) + len(only_b)} bahan")

    shared_pills = (
        "".join(f'<span class="fr-pill fr-pill-match">{esc(n)}</span>' for n in shared_notes)
        if shared_notes
        else '<span style="color:#64748B;font-size:0.84rem;">Tidak ada bahan aroma yang beririsan langsung.</span>'
    )
    st.markdown(
        '<div class="fr-side-panel" style="margin-top:0.85rem;">'
        '<div class="fr-side-title">Shared Aroma Notes</div>'
        '<div class="fr-side-rule"></div>'
        f'<div class="fr-pills">{shared_pills}</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        render_spotlight_card(row_a)
        only_a_pills = "".join(f'<span class="fr-pill">{esc(n)}</span>' for n in only_a) or '<span style="color:#64748B;font-size:0.82rem;">-</span>'
        st.markdown(
            f'<div class="fr-side-panel"><div class="fr-side-title">Unik di {esc(row_a["name"])} ({len(only_a)})</div>'
            f'<div class="fr-side-rule"></div><div class="fr-pills">{only_a_pills}</div></div>',
            unsafe_allow_html=True,
        )
    with col_b:
        render_spotlight_card(row_b)
        only_b_pills = "".join(f'<span class="fr-pill">{esc(n)}</span>' for n in only_b) or '<span style="color:#64748B;font-size:0.82rem;">-</span>'
        st.markdown(
            f'<div class="fr-side-panel"><div class="fr-side-title">Unik di {esc(row_b["name"])} ({len(only_b)})</div>'
            f'<div class="fr-side-rule"></div><div class="fr-pills">{only_b_pills}</div></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Tab 2: K Exploration (independen dari model final)
# ---------------------------------------------------------------------------
@cache_data(show_spinner=False)
def load_k_exploration():
    evaluations = pd.read_csv(EVAL_K_PATH)
    selected = pd.read_csv(RESULT_DIR / "18_k_terpilih.csv")
    all_labels = pd.read_csv(RESULT_DIR / "17_label_semua_k.csv").set_index("id", verify_integrity=True)
    coords = pd.read_csv(RESULT_DIR / "13_koordinat_tsne.csv").set_index("id", verify_integrity=True)
    z = pd.read_csv(RESULT_DIR / "04_linkage_matrix.csv").to_numpy(dtype=float)
    return evaluations, selected, all_labels, coords, z


def plot_k_tsne(ax, xy, labels, title):
    import matplotlib.pyplot as plt
    colors = plt.get_cmap("tab20")
    for i, c in enumerate(sorted(np.unique(labels))):
        mask = labels == c
        ax.scatter(xy[mask, 0], xy[mask, 1], s=11, alpha=0.65,
                   color=colors(i), label=f"C{c}")
    ax.set_title(title)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(loc="best", fontsize=7, ncol=2 if len(np.unique(labels)) > 7 else 1)
    ax.grid(alpha=0.15)


def render_k_exploration(df, X, feat_names):
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram, fcluster
    section_header("K Exploration", "Eksplorasi k = 2-14")
    try:
        ev, chosen, all_labels, coords, z = load_k_exploration()
        # Semua label dan koordinat diurutkan menurut id yang sama dengan matriks fitur.
        if not all_labels.index.equals(coords.index) or len(z) != len(all_labels) - 1:
            raise ValueError("Urutan ID atau ukuran linkage tidak konsisten.")
        if len(df) != len(all_labels) or not df["id"].is_unique:
            raise ValueError("Jumlah atau ID parfum tidak sesuai.")
        labels_aligned = all_labels.loc[df["id"]]
        xy = coords.loc[df["id"], ["tsne_1", "tsne_2"]].to_numpy()
        main_k = int(chosen.loc[chosen["role"] == "Main Cluster", "k_target"].iloc[0])
        if not np.array_equal(labels_aligned[f"k_{main_k}"].to_numpy(), df["cluster_hc"].to_numpy()):
            raise ValueError("Label utama tidak konsisten. Regenerasi semua output bersama-sama.")
    except (OSError, ValueError, KeyError, IndexError) as exc:
        st.warning(f"Data K Exploration belum siap: {exc}. Jalankan python cluster3notes.py, lalu mulai ulang Streamlit.")
        return

    cards = st.columns(3)
    for col, (_, r) in zip(cards, chosen.iterrows()):
        with col:
            st.metric(str(r["role"]), f"k = {int(r['k_target'])}")
            st.caption(f"Silhouette: {r['silhouette_score']:.5f} | DBI: {r['davies_bouldin_index']:.5f}")
            st.caption(f"Porsi cluster terkecil - terbesar: {r['min_cluster_pct']:.1f} - {r['max_cluster_pct']:.1f}%")
    st.info("K utama: 4-7 cluster yang masing-masing berisi 5-40% data. Pada penelitian ini, satu representasi klaster dipilih berdasarkan jumlah peringkat Silhouette (tinggi) dan DBI (rendah). Jika ada beberapa k dengan peringkat yang sama, dipilih k terkecil.")
    st.caption("Silhouette dan DBI dihitung pada ruang SVD 15 dimensi.")
    with st.expander("Hasil evaluasi seluruh k", expanded=False):
        safe_dataframe(ev.round(5), hide_index=True)
        e1, e2 = st.columns(2)
        with e1:
            st.markdown("**Silhouette Score per k (lebih tinggi lebih baik)**")
            st.line_chart(ev.set_index("k_target")[["silhouette_score"]])
        with e2:
            st.markdown("**Davies-Bouldin Index per k (lebih rendah lebih baik)**")
            st.line_chart(ev.set_index("k_target")[["davies_bouldin_index"]])
        st.download_button("Unduh evaluasi k", ev.to_csv(index=False).encode("utf-8"), "evaluasi_k_2_14.csv", "text/csv")

    if st.checkbox("Bandingkan t-SNE ketiga kandidat", key="k_compare_tsne"):
        fig, axes = plt.subplots(1, len(chosen), figsize=(16, 5), sharex=True, sharey=True)
        for ax, (_, r) in zip(np.atleast_1d(axes), chosen.iterrows()):
            kk = int(r["k_target"])
            plot_k_tsne(ax, xy, labels_aligned[f"k_{kk}"].to_numpy(), f"{r['role']} (k={kk})")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Koordinat t-SNE identik; hanya label dan warna yang berubah. Nomor/warna cluster tidak selalu menunjukkan identitas yang sama antar-k.")

    st.divider()
    options = ev["k_target"].astype(int).tolist()
    k = st.selectbox("Pilih jumlah cluster (k)", options, index=options.index(main_k), key="k_explore_value")
    labels = labels_aligned[f"k_{k}"].to_numpy(dtype=int)
    row = ev.loc[ev["k_target"] == k].iloc[0]
    ids, counts = np.unique(labels, return_counts=True)
    a, b, c, d = st.columns(4)
    a.metric("Cluster terbentuk", len(ids))
    b.metric("Silhouette Score", f"{row['silhouette_score']:.5f}")
    c.metric("Davies-Bouldin Index", f"{row['davies_bouldin_index']:.5f}")
    d.metric("Total parfum", fmt_int(len(labels)))
    dist = pd.DataFrame({"Cluster": [f"Cluster {i}" for i in ids], "Jumlah": counts, "Porsi (%)": (counts / len(labels) * 100).round(2)})
    section_header("Distribusi dan profil cluster", f"Hasil eksplorasi k={k}")
    left, right = st.columns([1, 2])
    with left:
        safe_bar_chart(dist.set_index("Cluster")[["Jumlah"]], color=TEAL)
    profiles = []
    for cid, n in zip(ids, counts):
        mask = labels == cid
        sub = df.loc[mask]
        means = X[mask].mean(axis=0)
        ix = np.argsort(-means)[:5]
        top_notes = ", ".join(feat_names[i] for i in ix if means[i] > 0)
        fam = count_distribution(sub["family"], False, len(sub), 3)
        chars = count_distribution(sub["character_list"], True, len(sub), 3)
        profiles.append({"Cluster": int(cid), "Jumlah": int(n), "Porsi (%)": round(n / len(labels) * 100, 2),
                         "Top 5 notes (TF-IDF)": top_notes,
                         "Top family": ", ".join(f"{v} ({p:.1f}%)" for v, p in fam.items()),
                         "Top character": ", ".join(f"{v} ({p:.1f}%)" for v, p in chars.items())})
    with right:
        safe_dataframe(pd.DataFrame(profiles), hide_index=True)
    st.divider()
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("**Visualisasi t-SNE**")
        fig, ax = plt.subplots(figsize=(7, 5))
        plot_k_tsne(ax, xy, labels, f"k={k} | {len(ids)} cluster")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    with p2:
        st.markdown("**Dendrogram dan batas pemotongan**")
        fig, ax = plt.subplots(figsize=(9, 5))
        lower, upper = z[-k, 2], z[-k+1, 2]
        threshold = (lower + upper) / 2
        dendrogram(z, ax=ax, truncate_mode="lastp", p=30, leaf_rotation=90,
                   leaf_font_size=7, color_threshold=threshold, above_threshold_color="#64748B")
        ax.axhline(threshold, color="#E11D48", linestyle="--", label=f"Cut = {threshold:.3f}")
        ax.set_ylabel("Ward distance")
        ax.set_title(f"Dendrogram k={k}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        if lower == upper:
            st.caption("Jarak penggabungan seri: garis potong dapat tidak mewakili target k secara unik.")
        else:
            st.caption("Dendrogram diringkas menjadi 30 daun. Warna dendrogram tidak dipetakan ke nomor cluster t-SNE.")
    st.divider()
    section_header("Anggota cluster", "Cari parfum dan unduh daftar anggota hasil eksplorasi.")
    sel = st.selectbox("Pilih cluster", [int(i) for i in ids], format_func=lambda i: f"Cluster {i}", key="k_explore_cluster")
    members = df.loc[labels == sel, ["id", "name", "house", "family", "conc_clean", "notes"]].copy()
    query = st.text_input("Cari nama parfum atau merek", key="k_explore_search").strip()
    if query:
        members = members[members["name"].str.contains(query, case=False, regex=False) | members["house"].str.contains(query, case=False, regex=False)]
    st.caption(f"{len(members)} parfum ditampilkan")
    safe_dataframe(members, hide_index=True)
    st.download_button("Unduh daftar anggota", members.to_csv(index=False).encode("utf-8"), f"anggota_k{k}_cluster{sel}.csv", "text/csv")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    missing = [str(p.relative_to(BASE_DIR)) for p in (CLUSTERED_PATH, TFIDF_PATH) if not p.exists()]
    if missing:
        st.error(
            f"File hasil clustering tidak ditemukan: {', '.join(missing)}. "
            "Jalankan `python cluster3notes.py` terlebih dahulu agar folder `hasil_clustering` terbentuk."
        )
        st.stop()

    df, X, X_norm, feat_names = load_data()
    if len(df) != X.shape[0]:
        st.error(
            f"Jumlah baris tidak sejajar: 07_hasil_clustering.csv ({len(df)}) != "
            f"02_matriks_tfidf.csv ({X.shape[0]})."
        )
        st.stop()

    n_clusters = int(df["cluster_hc"][df["cluster_hc"] >= 0].nunique())
    n_houses = int(df["house"].replace("", np.nan).nunique())

    st.markdown(
        '<div class="fr-navbar">'
        '<div class="fr-brand">'
        '<div class="fr-mark">S</div>'
        '<div>'
        '<div class="fr-wordmark">SCENTFINDER</div>'
        '<div class="fr-tagline">Perfume Clustering &amp; Dupe Encyclopedia</div>'
        '</div>'
        '</div>'
        '<div class="fr-nav-stats">'
        f'<span class="fr-nav-pill"><strong>{fmt_int(len(df))}</strong> Perfumes</span>'
        f'<span class="fr-nav-pill"><strong>{fmt_int(n_houses)}</strong> Houses</span>'
        f'<span class="fr-nav-pill"><strong>{n_clusters}</strong> Clusters</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    tab1, tab_k, tab2, tab3, tab4 = st.tabs(
        ["Dupe Finder", "K Exploration", "Cluster Insights", "Modeling Overview", "Compare Perfumes"]
    )
    with tab1:
        render_tab1(df, X, X_norm, feat_names)
    with tab_k:
        render_k_exploration(df, X, feat_names)
    with tab2:
        render_tab2(df, X, X_norm, feat_names)
    with tab3:
        render_tab3(df, X, X_norm, BASE_DIR)
    with tab4:
        render_tab4(df, X_norm)


if __name__ == "__main__":
    main()