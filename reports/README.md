# Output Eksperimen

Folder ini memuat artefak hasil `python -m src.run_pipeline`. Nilai numerik pada laporan dan presentasi bersumber dari file hasil pipeline berikut.

| Kebutuhan laporan/PPT | File output |
|---|---|
| Statistik data, resolusi, brightness, distribusi class | `eda_summary.json` dan `figures/eda_*.png` |
| Jumlah crop training, Hflip, proposal positives, rasio background | `../data/interim/training_data_stats.json` |
| Ringkasan training, dimensi fitur (`1764` vs `1924`), hard negatives, nilai `C` | `../models/training_summary.json` |
| Metrik per class: `AP@0.5` (full-ranking candidates) serta `precision`, `recall`, `F1`, `TP/FP/FN` (thresholded) | `validation_hog_metrics.json/.csv` dan `validation_hog_lbp_metrics.json/.csv` |
| Threshold per class yang dipilih dari validation | `validation_thresholds.json` |
| Perbandingan baseline (`hog`) dan proposed model (`hog_lbp`) | `model_comparison.csv` dan `figures/model_comparison.png` |
| Precision-Recall curve per model (dari full-ranking candidates) | `figures/validation_*_metrics_pr_curve.png` |
| Contoh ground truth vs prediction | `figures/detections_hog/` dan `figures/detections_hog_lbp/` |
| Hasil akhir pada test set setelah parameter dikunci | `test_hog_lbp_metrics.json/.csv` dan `figures/detections_test_hog_lbp/` dari `--run-test` |
| Riwayat tiap validation/test run | `experiment_log.md` dan `experiment_history.jsonl` |

Konvensi warna visualisasi: ground truth hijau, prediction oranye. Folder visualisasi dibersihkan sebelum setiap run sehingga hanya memuat 12 image dari eksperimen terakhir.

Setiap Stage 7 dan Stage 8 menambahkan satu record otomatis untuk setiap model ke `experiment_log.md` dan `experiment_history.jsonl`. Kedua file tidak diabaikan oleh Git, sehingga perubahan eksperimen akan muncul pada `git status` dan dapat disertakan pada commit.
