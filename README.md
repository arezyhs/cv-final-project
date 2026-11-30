# Final Project VISKOM — Kelompok 2-2

Proyek ini mengimplementasikan deteksi objek jalan raya pada BDD100K dengan dua konfigurasi metode klasik: **Selective Search + HOG + Linear SVM** sebagai baseline dan **Selective Search + HOG-LBP + Linear SVM** sebagai model usulan.

## Ruang lingkup eksperimen

Eksperimen mencakup tiga kelas objek, yaitu `car`, `person`, dan `traffic sign`. Region yang tidak memiliki overlap berarti terhadap anotasi target diperlakukan sebagai `background`. Bounding box dengan lebar atau tinggi di bawah 24 px tidak digunakan.

Data training berasal dari maksimal `1.700` image official `train` (konfigurasi di [project_config.yaml](configs/project_config.yaml)). Sebanyak `600` image berlabel dari official `val` dibagi secara deterministik menjadi `validation` (`300` image) dan `test` (`300` image) menggunakan `random_seed: 42`. Official BDD100K `test` tidak digunakan karena ground truth tidak tersedia untuk publik.

Seluruh crop diberi *context padding* `10%` di sekitar bounding box lalu diubah ke ukuran `64×64` px. HOG menggunakan `9` orientation, cell `8×8`, block `2×2` (`L2-Hys`), serta L2-normalisasi (`1.764` dimensi). Model usulan menambahkan *spatial grid* uniform LBP `4×4` (`radius=1`, `8` points, L2-normalized `160` dimensi) yang digabung dengan bobot `lbp_weight = 0.75` (total `1.924` dimensi).

Positive crop diseimbangkan secara deterministik hingga `2.500` crop per class, menggabungkan anotasi ground truth, *proposal-jittered positives* (`IoU >= 0.65`), dan *horizontal flip* untuk class minoritas. Background crop awal diambil hingga `6.000` sampel dari proposal Selective Search (`IoU < 0.25`), lalu diperkuat dengan **1 putaran Hard Negative Mining (HNM)** (hingga `6.000` false positive ber-skor tertinggi dari `500` image training). `LinearSVC` (`class_weight=None`) dilatih langsung pada fitur ternormalisasi L2 dengan pemilihan `C` dari `[0.5, 1.0]` melalui stratified crop holdout.

Pada inference, Selective Search mode `fast` berjalan pada image `0,65×`; proposal disaring secara geometris (min `24×24` px, rasio area maks `0.45`, aspect ratio `0.20–4.00`, deduplikasi) hingga maksimum `1.000` proposal, disaring dengan *class-specific aspect ratio gating* serta *class-wise NMS* `0.4`. `AP@0.5` dan PR curve dihitung memakai interpolasi PASCAL VOC *monotonic precision envelope* dari seluruh kandidat post-NMS (`candidate_confidence_threshold = -0.5`), sedangkan `precision`, `recall`, `F1`, dan `TP/FP/FN` dihitung menggunakan confidence threshold per class yang dipilih hanya dari `validation`.

## Struktur proyek

```text
configs/        konfigurasi eksperimen (project_config.yaml)
data/raw/       BDD100K hasil unduhan
data/interim/   manifest, crop, dan statistik data turunan
src/            implementasi pipeline (Stage 1–8)
models/         model HOG dan HOG-LBP tersimpan
outputs/        hasil prediksi kandidat dan prediksi final per image
reports/        EDA, metrik, grafik, dan log eksperimen
docs/           ringkasan metode dan referensi
notebooks/      notebook eksekusi eksperimen
tests/          unit tests pytest
```

## Reproduksi eksperimen

Jika subset BDD100K belum tersedia di `data/raw/`, jalankan dengan `--download`:

```powershell
python -m src.run_pipeline --download
```

Jika subset sudah tersedia secara lokal, jalankan pipeline training dan evaluasi validation dari Stage 2:

```powershell
python -m src.run_pipeline --from-stage 2
```

Evaluasi akhir pada `test` set dilakukan **sekali saja** setelah pemilihan parameter pada `validation` selesai:

```powershell
python -m src.run_pipeline --from-stage 8 --run-test
```

Artefak hasil dicatat pada [reports/README.md](reports/README.md). Notebook modular tersedia pada [final_project_pipeline.ipynb](notebooks/final_project_pipeline.ipynb), sedangkan versi mandiri (*self-contained* untuk dikumpulkan / Google Colab tanpa folder `src/`) tersedia pada [Final_Project_VISKOM_Kelompok_2_2_Standalone.ipynb](notebooks/Final_Project_VISKOM_Kelompok_2_2_Standalone.ipynb).
