
import os
import streamlit as st
import joblib
from train_model import clean

st.set_page_config(
    page_title="Deteksi Berita Palsu",
    page_icon="📰",
    layout="centered"
)

# Memuat model yang sudah dilatih
@st.cache_resource
def load_model():
    model_path = "model/model.joblib"

    if not os.path.exists(model_path):
        st.error("File model tidak ditemukan. Pastikan model/model.joblib tersedia.")
        st.stop()

    return joblib.load(model_path)


# Tampilan aplikasi
st.title("📰 Deteksi Berita Palsu (Fake News)")
st.caption("UAS Machine Learning | TF-IDF + Linear SVM | Akurasi uji ±94%")

st.write(
    "Masukkan judul dan isi berita berbahasa Inggris, "
    "kemudian klik tombol Prediksi."
)

# Input judul
judul = st.text_input("Judul Berita", placeholder="Masukkan judul berita...")

# Input isi berita
teks = st.text_area(
    "Isi Berita",
    placeholder="Tempel isi berita di sini...",
    height=250
)

# Proses prediksi
if st.button("Prediksi", type="primary"):
    if not judul.strip() or not teks.strip():
        st.warning("Mohon isi judul dan isi berita terlebih dahulu.")

    elif len(teks.split()) < 20:
        st.warning("Isi berita terlalu pendek. Masukkan minimal ±20 kata.")

    else:
        model = load_model()

        # Samakan format input dengan proses training
        berita = clean(judul + " " + teks)

        # Prediksi probabilitas
        probabilitas = model.predict_proba([berita])[0]

        # Cari posisi kelas FAKE berdasarkan label model
        posisi_fake = list(model.classes_).index(1)
        p_fake = probabilitas[posisi_fake]

        if p_fake >= 0.5:
            st.error(f"🚩 Diprediksi FAKE ({p_fake:.1%})")
        else:
            st.success(f"✅ Diprediksi REAL ({1-p_fake:.1%})")

        st.progress(float(p_fake), text=f"Probabilitas FAKE: {p_fake:.1%}")

st.divider()

st.caption(
    "⚠️ Model mempelajari pola penulisan dan topik berita, "
    "bukan memverifikasi kebenaran fakta. Model ini dibuat untuk "
    "keperluan demonstrasi akademik."
)
