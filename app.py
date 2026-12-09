"""Optional Streamlit prototype for the revised pipeline (no old model files)."""
import json
import pandas as pd
import streamlit as st
from config import FINAL, SVD, CLUST, VIZ
from recommendation import load_catalog, recommend, compare

st.set_page_config(page_title='ScentFinder — Euclidean', layout='wide')
st.title('ScentFinder')
st.caption('Eksplorasi parfum berdasarkan kemiripan fragrance notes gabungan tanpa pembeda posisi. Bukan hasil uji sensoris.')

@st.cache_data
def catalog():
    return load_catalog()

try:
    data,x=catalog()
    summary=json.loads((FINAL/'summary.json').read_text(encoding='utf-8'))
    validation=json.loads((FINAL/'validation.json').read_text(encoding='utf-8'))
except (FileNotFoundError,ValueError) as exc:
    st.error(f'Jalankan python run_pipeline.py terlebih dahulu. {exc}')
    st.stop()

labels={r.id:f'{r.name} — {r.house} ({r.id})' for r in data.itertuples()}
ids=list(labels)

def show_perfume(pid):
    row=data.loc[data.id==pid].iloc[0]
    st.subheader(str(row['name']))
    st.write(f"{row['house']} · Klaster {row['cluster']} · {row['concentration'] or 'Tidak diketahui'}")
    for col,title in [('top_notes','Top notes'),('heart_notes','Heart notes'),('base_notes','Base notes')]:
        st.markdown(f'**{title}**: {row[col] or "—"}')
    st.caption(f"Family katalog: {row['family']}")

find,comparison,explore=st.tabs(['Rekomendasi','Bandingkan parfum','Eksplorasi model'])
with find:
    pid=st.selectbox('Parfum acuan',ids,format_func=labels.get)
    scope=st.radio('Cakupan kandidat',['Seluruh katalog','Klaster yang sama'],horizontal=True)
    concentrations=['Semua']+sorted(set(data.concentration)-{''})
    conc=st.selectbox('Konsentrasi kandidat',concentrations)
    limit=st.slider('Jumlah rekomendasi',1,30,10)
    show_perfume(pid)
    results=recommend(data,x,pid,limit,scope=='Klaster yang sama',None if conc=='Semua' else conc)
    if results.empty:st.info('Tidak ada kandidat yang memenuhi filter.')
    else:st.dataframe(results[['name','house','cluster','concentration','euclidean_distance']],hide_index=True,use_container_width=True)
    st.caption('Semakin kecil jarak Euclidean, semakin dekat representasi fitur. Jarak bukan persentase kemiripan aroma.')
with comparison:
    a=st.selectbox('Parfum A',ids,format_func=labels.get,key='a')
    b=st.selectbox('Parfum B',[p for p in ids if p!=a],format_func=labels.get,key='b')
    st.metric('Euclidean Distance',f'{compare(data,x,a,b):.6f}')
    left,right=st.columns(2)
    with left:show_perfume(a)
    with right:show_perfume(b)
with explore:
    cols=st.columns(4)
    for c,(title,value) in zip(cols,[('Parfum',summary['n_samples']),('Klaster',summary['k']),('Silhouette',f"{summary['silhouette_score']:.4f}"),('DBI',f"{summary['davies_bouldin_index']:.4f}")]): c.metric(title,value)
    st.write(f"Representasi: {summary['representation']} · {summary['n_features']} dimensi · Ward + Euclidean")
    st.write('Family merupakan label referensi katalog, bukan ground truth sensoris.')
    st.json(validation)
    for title,path in [('Eksperimen SVD',SVD/'svd_evaluation.csv'),('Eksperimen k',CLUST/'k_evaluation.csv'),('Stability (diagnostik)',CLUST/'stability_results.csv'),('Profil klaster',FINAL/'cluster_profiles.csv'),('Distribusi anggota',FINAL/'cluster_distribution.csv')]:
        st.subheader(title);st.dataframe(pd.read_csv(path),hide_index=True,use_container_width=True)
    for image in sorted(VIZ.glob('*.png')):
        st.image(str(image),caption=image.stem)
