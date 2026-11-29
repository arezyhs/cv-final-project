# Final Project VISKOM — Kelompok 2-2

Proyek ini mengimplementasikan deteksi objek jalan raya pada BDD100K dengan dua konfigurasi metode klasik: **Selective Search + HOG + Linear SVM** sebagai baseline dan **Selective Search + HOG-LBP + Linear SVM** sebagai model usulan.

## Ruang lingkup eksperimen

Eksperimen mencakup tiga kelas objek, yaitu `car`, `person`, dan `traffic sign`. Region yang tidak memiliki overlap berarti terhadap anotasi target diperlakukan sebagai `background`. Bounding box dengan lebar atau tinggi di bawah 24 px tidak digunakan.

Data training berasal dari maksimal 1.200 image official `train`. Sebanyak 600 image berlabel dari official `val` dibagi secara deterministik menjadi validation dan test, masing-masing 300 image, menggunakan seed 42. Official BDD100K `test` tidak digunakan karena ground truth tidak tersedia untuk publik.

Seluruh crop diubah ke ukuran 64×128 px. HOG menggunakan 9 orientation, cell 8×8, dan block 2×2. Model usulan menambahkan histogram uniform LBP dengan radius 1 dan 8 points. Positive crop diseimbangkan secara deterministik hingga 1.200 crop per class; kekurangan data pada class minoritas dipenuhi dengan horizontal flip. Background crop diambil dari proposal Selective Search ber-IoU kurang dari 0,2 agar distribusi training selaras dengan inference.

Pada inference, Selective Search mode `fast` berjalan pada image 0,5×; maksimum 400 proposal dipetakan kembali ke ukuran asli dan disaring dengan class-wise NMS 0,4. Nilai `C` dipilih dengan stratified crop holdout. Confidence threshold dipilih per class hanya dari validation, kemudian digunakan tanpa perubahan pada final test.

## Struktur proyek

```text
configs/        konfigurasi eksperimen
data/raw/       BDD100K hasil unduhan
data/interim/   manifest, crop, dan statistik data turunan
src/            implementasi pipeline
models/         model HOG dan HOG-LBP tersimpan
outputs/        hasil prediksi per image
reports/        EDA, metrik, grafik, dan log eksperimen
docs/           ringkasan metode dan referensi
notebooks/      notebook eksekusi eksperimen
```

## Reproduksi eksperimen

Konfigurasi saat ini memerlukan subset baru berisi 1.200 image `train` dan 600 image official `val`.

```powershell
python -m src.run_pipeline --download
```

Setelah subset tersebut tersedia, eksperimen berikutnya menggunakan:

```powershell
python -m src.run_pipeline
```

Evaluasi pada test dilakukan setelah pemilihan parameter dari validation selesai:

```powershell
python -m src.run_pipeline --run-test
```

Artefak hasil dicatat pada [reports/README.md](reports/README.md). Notebook yang menjalankan tahap yang sama secara terpisah tersedia pada [final_project_pipeline.ipynb](notebooks/final_project_pipeline.ipynb).
