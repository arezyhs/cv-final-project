# Isi folder `src`

Implementasi script dilakukan secara bertahap sesuai urutan berikut agar setiap tahap dapat diverifikasi.

| Script | Status | Keterangan |
|---|---|---|
| `download_dataset.py` | ✅ Selesai | Download BDD100K subset via KaggleHub, copy ke `data/raw/` |
| `make_manifest.py` | ✅ Selesai | Parse BDD100K JSON, filter class & ukuran box, sampling reproducible, generate manifests ke `data/interim/` |
| `eda.py` | ✅ Selesai | EDA: class distribution, bbox geometry, brightness, crop verification, 4 figures ke `reports/figures/` |
| `build_training_data.py` | ✅ Selesai | Positive crop balanced (174/kelas, hflip aug untuk minoritas) + Selective Search negative crop (4800). Output ke `data/interim/crops/` dan `training_samples.csv` |
| `train_svm.py` | ⏳ Belum | HOG feature extraction (96×96, 9 ori, 8px cell, 2 blk) + StandardScaler + LinearSVC + hard-negative mining |
| `predict.py` | ⏳ Belum | Selective Search pada full image, score per region proposal via SVM, NMS (IoU 0.4), simpan prediction JSON/CSV |
| `evaluate.py` | ⏳ Belum | mAP@0.5, precision, recall, inference time pada val split, visualisasi TP/FP/FN |

Setiap script membaca `configs/project_config.yaml` agar parameter tidak tersebar pada banyak file.

## Unit tests

| File | Tests | Status |
|---|---|---|
| `tests/test_make_manifest.py` | 2 | ✅ PASSED |
| `tests/test_build_training_data.py` | 3 | ✅ PASSED |
