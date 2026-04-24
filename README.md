# Klasifikasi Sampah Organik/Anorganik (Python Sederhana)

Proyek ini berisi implementasi sederhana untuk klasifikasi jenis sampah menggunakan:
- **Fitur warna**: histogram HSV
- **Fitur tekstur**: Local Binary Pattern (LBP)
- **Model**: SVM (probability enabled)

## Dataset Gratis yang Dipakai
Contoh dataset: **TrashNet**
- Repo: https://github.com/garythung/trashnet
- Struktur yang diharapkan:

```text
data/trashnet/
  cardboard/
  glass/
  metal/
  paper/
  plastic/
  trash/
```

## Struktur Kode

```text
.
├── train.py
├── predict.py
├── waste_classifier/
│   ├── config.py
│   └── services/
│       ├── data_service.py
│       ├── feature_service.py
│       └── model_service.py
└── artifacts/
```

## Instalasi

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy scikit-learn scikit-image opencv-python joblib
```

## Training Model

```bash
python train.py
```

Output:
- Menampilkan accuracy + classification report
- Menyimpan model ke `artifacts/waste_svm.joblib`

## Prediksi Satu Gambar

```bash
python predict.py --image path/ke/gambar.jpg
```

Output:
- Label jenis sampah
- Confidence score (probabilitas tertinggi)

## Catatan Best Practice yang Diterapkan
- Konfigurasi terpusat di `config.py`.
- Logika reusable dipisah ke layer `services` agar tidak ada duplikasi fungsi.
- Script `train.py` dan `predict.py` hanya sebagai entry point.
