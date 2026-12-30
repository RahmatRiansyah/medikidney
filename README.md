# Medikidney

Aplikasi web untuk skrining awal batu ginjal dari citra CT scan, memakai deep learning.

Proyek kelompok di ITESA Muhammadiyah Semarang (Oktober 2025 – Januari 2026). Peran saya: **Founder & AI Developer**. Proyek ini diliput Suara Muhammadiyah dan Suara 'Aisyiyah pada April 2026.

> ⚠️ Ini proyek mahasiswa untuk pembelajaran, **bukan alat diagnosis medis**. Hasilnya tidak menggantikan pemeriksaan dokter.

## Fitur

- Login pengguna
- Unggah citra CT scan, lalu dapatkan hasil **Batu Ginjal** atau **Normal** beserta tingkat kepercayaannya
- Riwayat pemeriksaan
- Ekspor riwayat ke PDF dan CSV

## Model

- Transfer learning dengan **DenseNet121** (bobot ImageNet), klasifikasi dua kelas
- Ukuran masukan 224 × 224 piksel, dengan augmentasi rotasi, zoom, dan flip horizontal
- Pembagian data 70% latih, 15% validasi, 15% uji
- Memakai 6.000 citra CT scan dari dataset publik, dengan akurasi 97–99%

Skrip untuk model kedua, yang memeriksa apakah gambar memang CT scan ginjal, ada di `model/train_validator.py`. Model ini belum dipasang di aplikasi.

## Teknologi

Python · TensorFlow/Keras · Flask · SQLite · ReportLab · Bootstrap

## Struktur

```
backend/           aplikasi Flask, autentikasi, dan database
frontend/          template HTML, CSS, dan gambar
model/             skrip pelatihan model
dataset_split.py   pembagian dataset
```

## Menjalankan

Dataset dan file model (`.h5`) tidak disertakan di repo, jadi model perlu dilatih dulu.

```bash
git clone https://github.com/RahmatRiansyah/medikidney.git
cd medikidney
pip install -r requirements.txt flask-login matplotlib scipy

# taruh citra di dataset/stone dan dataset/normal, lalu:
python dataset_split.py
cd model && python train_cnn.py && cd ..

python backend/app.py
```

Aplikasi berjalan di `http://localhost:8080`.
