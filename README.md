# UAS Machine Learning: Klasifikasi Biner Deteksi Berita Palsu (Fake News)

Proyek UAS Machine Learning, Program Studi Sistem Informasi, UIN Imam Bonjol Padang.

**Topik:** Klasifikasi biner (REAL vs FAKE)
**Dataset:** `data/news.csv` (6.335 berita; 6.060 setelah duplikat dihapus)
**Anggota:** Hari Akbar Ramadhani, Alfi Sukri, Kasfu Khabir

## Metode
- Preprocessing: gabung judul + teks, huruf kecil, hapus URL/angka/simbol
- Fitur: TF-IDF (unigram + bigram, 30.000 fitur)
- Model: Naive Bayes, Logistic Regression, Linear SVM, Random Forest
- Evaluasi: Accuracy, Precision, Recall, F1, 5-fold CV, confusion matrix, ROC-AUC
- Pembagian data: 80% latih / 20% uji (stratified, `random_state=42`)

## Hasil (data uji)
| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Naive Bayes | 0,9183 | 0,9187 | 0,9202 | 0,9194 | 0,9711 |
| Logistic Regression | 0,9414 | 0,9358 | 0,9495 | 0,9426 | 0,9860 |
| **Linear SVM** | **0,9431** | **0,9417** | **0,9463** | **0,9439** | **0,9866** |
| Random Forest | 0,8936 | 0,9035 | 0,8844 | 0,8938 | 0,9604 |

![Perbandingan model](images/compare.png)

## Coba Aplikasi (Demo Web)
Aplikasi Streamlit: tempel teks berita berbahasa Inggris, lalu model memprediksi REAL atau FAKE.
```bash
streamlit run app.py
```
Demo online: [isi link Streamlit setelah deploy]

## Struktur Folder
```
├── app.py                # aplikasi web Streamlit
├── train_model.py        # melatih & menyimpan model
├── model/model.joblib    # model Linear SVM terlatih
├── data/news.csv
├── notebook/UAS_ML_Fake_News_Classification.ipynb
├── laporan/Laporan_UAS_ML_Fake_News.docx
├── images/
├── requirements.txt
└── README.md
```

## Cara Menjalankan
```bash
git clone https://github.com/<username>/uas-ml-fake-news.git
cd uas-ml-fake-news
pip install -r requirements.txt
jupyter notebook notebook/UAS_ML_Fake_News_Classification.ipynb
```
Jalankan notebook dari folder utama repo agar path `data/news.csv` terbaca. Atau buka di Google Colab dan upload `news.csv`.

## Keterbatasan
Model sebagian mempelajari gaya penulisan dan topik (pemilu AS 2016), bukan memverifikasi fakta, sehingga performa pada berita dari sumber lain bisa lebih rendah. Detail lengkap ada di laporan.
