# Experiment Log

Log ini merekam eksperimen Selective Search + HOG-LBP + Linear SVM. Nilai pada setiap baris diambil dari artefak hasil pipeline.

| Date | Experiment ID | Model | Split | mAP@0.5 | Precision | Recall | F1 | Seconds/image | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 2026-11-29 14:49 WIB | validation-20261129-144925-449703 | hog | validation | 0.0053 | 0.0124 | 0.1514 | 0.0221 | 1.841 | images=300; cfg=a50c6ffe5047; reports\validation_hog_metrics.json |
| 2026-11-29 14:49 WIB | validation-20261129-144925-449703 | hog_lbp | validation | 0.0042 | 0.0146 | 0.1358 | 0.0256 | 2.252 | images=300; cfg=a50c6ffe5047; reports\validation_hog_lbp_metrics.json |
