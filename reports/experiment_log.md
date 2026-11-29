# Experiment Log

Setiap perubahan parameter atau data dicatat pada baris baru. Hasil sebelumnya tidak ditimpa agar pengaruh setiap perubahan dapat dianalisis.

| Date | Experiment ID | Class | Train/val | HOG | SVM C | Region proposals | Threshold/NMS | Hard negatives | mAP@0.5 | Precision | Recall | Seconds/image | Notes |
|---|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---|
| 2026-11-29 | prep-01 | car, truck, bus, person | 600/150 (seed 42) | 96x96, 9, (8,8), (2,2) | 0.01 | fast, max 600 | 0.0 / 0.4 | 5/img | - | - | - | - | Multi-class config: 4 kelas (car, truck, bus, person). Dataset diunduh via KaggleHub (`solesensei/solesensei_bdd100k`). Manifest train_manifest.csv & val_manifest.csv terbentuk di `data/interim/`. |
| 2026-11-29 | prep-02 | car, truck, bus, person | 600/150 (seed 42) | - | - | fast, max 600, IoU neg ≤ 0.2 | - | 8/img (init neg) | - | - | - | - | Build training data: pos crops balanced 174/kelas (hflip aug untuk bus: 87→174). Total 696 pos + 4800 neg crops (96×96). Rasio neg/pos = 6.9:1. SS (fast) ±6.6 s/img single-core, 32.9 menit untuk 600 imgs dengan 10 workers. |
| 2026-11-29 | eda-01 | car, truck, bus, person | 600/150 (seed 42) | - | - | - | - | - | - | - | - | - | EDA: semua 1280×720, 5496 crops valid, 231/600 train (38.5%) & 63/150 val (42%) gelap (<60 brightness). Median obj/img=6. Person paling vertikal (AR 0.46), car melebar (AR 1.29). Figures tersimpan di reports/figures/. |

## Perangkat yang dipakai

- CPU: 12 core (berdasarkan `os.cpu_count()`)
- RAM: (belum dicatat)
- GPU (jika tersedia): (belum dicatat)
- OS: Windows 11
- Python: 3.11.9 | numpy 2.4.6, opencv-contrib-python 5.1.0, scikit-image 0.26.0, scikit-learn 1.9.1, pandas 3.1.1, joblib 1.6.0, pycocotools 2.0.11, matplotlib 3.11.2, tqdm 4.70.1, PyYAML 6.0.4, kagglehub 1.0.3
