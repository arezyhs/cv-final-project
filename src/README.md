# Isi folder `src`

Implementasi script dilakukan secara modular berdasarkan stage pada [run_pipeline.py](run_pipeline.py). Seluruh parameter dibaca dari [project_config.yaml](../configs/project_config.yaml).

| Script | Status | Keterangan |
|---|---|---|
| `download_dataset.py` | ✅ Selesai | Stage 01 — Download BDD100K subset via KaggleHub ke `data/raw/` |
| `make_manifest.py` | ✅ Selesai | Stage 02 — Parse BDD100K JSON, filter class & ukuran box (`>= 24 px`), split deterministik `train`/`validation`/`test` ke `data/interim/` |
| `build_training_data.py` | ✅ Selesai | Stage 03 — Positive crop seimbang (GT + proposal-jittered `IoU >= 0.65` + hflip, maks `2.500`/kelas) & background Selective Search (`IoU < 0.25`, maks `6.000`) dengan *context padding* `10%` |
| `eda.py` | ✅ Selesai | Stage 04 — EDA: distribusi class, geometri bbox, brightness, verifikasi crop, 4 grafik ke `reports/figures/` |
| `features.py` | ✅ Selesai | Ekstraksi fitur `64×64` dengan *context padding* `10%`: L2-normalized HOG (`1.764` dim) dan spatial grid `4×4` LBP (`160` dim, `lbp_weight = 0.75`, total `1.924` dim) |
| `train_svm.py` | ✅ Selesai | Stage 05 — Training `LinearSVC` (`class_weight=None`), seleksi `C` (`[0.5, 1.0, 2.0, 5.0]`), dan **Hard Negative Mining** (`500` train images, maks `6.000` hard negatives) |
| `predict.py` | ✅ Selesai | Stage 06 — Selective Search (`0,75×`, maks `1.500` proposal dengan pre-filter geometris), *class aspect ratio gating*, dan *class-wise NMS* |
| `tune_inference.py` | ✅ Selesai | Stage 07 — Optimasi confidence threshold per class berdasarkan `F1@0.5` hanya pada `validation` |
| `evaluate.py` | ✅ Selesai | Stage 07/08 — `AP@0.5` / `mAP@0.5` (VOC monotonic envelope pada full-ranking candidates) serta `precision`, `recall`, `F1`, `TP/FP/FN`, dan PR curve |
| `visualize_detections.py` | ✅ Selesai | Menyimpan visualisasi perbandingan ground truth vs prediction ke `reports/figures/` |
| `summarize_results.py` | ✅ Selesai | Tabel `model_comparison.csv` dan grafik perbandingan `HOG` vs `HOG-LBP` |
| `experiment_log.py` | ✅ Selesai | Mencatat riwayat eksperimen ke `reports/experiment_log.md` dan `reports/experiment_history.jsonl` |
| `run_pipeline.py` | ✅ Selesai | Orkestrator Stage 01–08 melalui CLI (`--from-stage`, `--download`, `--run-test`) |

## Unit tests

Jalankan seluruh unit test dengan `pytest -q`:

| File | Cakupan | Status |
|---|---|---|
| `tests/test_make_manifest.py` | Parsing box, filtering ukuran, pemisahan split | ✅ PASSED |
| `tests/test_build_training_data.py` | IoU, `crop_and_resize`, `context_padding`, `allow_hflip_augment` | ✅ PASSED |
| `tests/test_features_and_eval.py` | Dimensi HOG/HOG-LBP (`1764`/`1924`), normalisasi L2, VOC AP, NMS skor negatif | ✅ PASSED |
| `tests/test_experiment_log.py` | Penulisan `experiment_log.md` dan `experiment_history.jsonl` | ✅ PASSED |
