# Isi folder `src`

Implementasi script dilakukan secara bertahap sesuai urutan berikut agar setiap tahap dapat diverifikasi.

| Script | Status | Keterangan |
|---|---|---|
| `download_dataset.py` | ✅ Selesai | Download BDD100K subset via KaggleHub, copy ke `data/raw/` |
| `make_manifest.py` | ✅ Selesai | Parse BDD100K JSON, filter class & ukuran box, sampling reproducible, generate manifests ke `data/interim/` |
| `eda.py` | ✅ Selesai | EDA: class distribution, bbox geometry, brightness, crop verification, 4 figures ke `reports/figures/` |
| `build_training_data.py` | ✅ Selesai | Positive crop balanced (174/kelas, hflip aug untuk minoritas) + Selective Search negative crop (4800). Output ke `data/interim/crops/` dan `training_samples.csv` |
| `features.py` | ✅ Selesai | HOG baseline dan HOG-LBP feature fusion untuk crop 64×128 |
| `train_svm.py` | ✅ Selesai | Melatih dan menyimpan `linear_svm_hog.joblib` serta `linear_svm_hog_lbp.joblib` |
| `predict.py` | ✅ Selesai | Selective Search 0,5×, klasifikasi RoI, class-wise NMS, prediction JSON |
| `evaluate.py` | ✅ Selesai | AP/mAP@0.5, precision, recall, F1, TP/FP/FN dan waktu inference |
| `visualize_detections.py` | ✅ Selesai | Menyimpan image ground truth dan prediction untuk laporan/PPT |
| `summarize_results.py` | ✅ Selesai | Tabel CSV dan grafik perbandingan HOG vs HOG-LBP |
| `run_pipeline.py` | ✅ Selesai | Menjalankan seluruh pipeline dan mengumpulkan output report |

Setiap script membaca `configs/project_config.yaml` agar parameter tidak tersebar pada banyak file.

## Unit tests

| File | Tests | Status |
|---|---|---|
| `tests/test_make_manifest.py` | 2 | ✅ PASSED |
| `tests/test_build_training_data.py` | 3 | ✅ PASSED |
