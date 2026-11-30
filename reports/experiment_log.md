# Experiment Log

Log ini merekam eksperimen Selective Search + HOG-LBP + Linear SVM. Nilai pada setiap baris diambil dari artefak hasil pipeline.

| Date | Experiment ID | Model | Split | mAP@0.5 | Precision | Recall | F1 | Seconds/image | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 2026-11-29 14:49 WIB | validation-20261129-144925-449703 | hog | validation | 0.0053 | 0.0124 | 0.1514 | 0.0221 | 1.841 | images=300; cfg=a50c6ffe5047; reports\validation_hog_metrics.json |
| 2026-11-29 14:49 WIB | validation-20261129-144925-449703 | hog_lbp | validation | 0.0042 | 0.0146 | 0.1358 | 0.0256 | 2.252 | images=300; cfg=a50c6ffe5047; reports\validation_hog_lbp_metrics.json |
| 2026-11-29 16:44 WIB | validation-20261129-164441-167122 | hog | validation | 0.0122 | 0.0412 | 0.0950 | 0.0561 | 2.110 | images=300; cfg=6f59dd95bf3a; reports\validation_hog_metrics.json |
| 2026-11-29 16:44 WIB | validation-20261129-164441-167122 | hog_lbp | validation | 0.0079 | 0.0422 | 0.0692 | 0.0507 | 2.744 | images=300; cfg=6f59dd95bf3a; reports\validation_hog_lbp_metrics.json |
| 2026-11-30 12:22 WIB | validation-20261130-122231-844059 | hog | validation | 0.0654 | 0.1811 | 0.1135 | 0.1389 | 4.149 | images=300; cfg=b7e77401786b; reports\validation_hog_metrics.json |
| 2026-11-30 12:22 WIB | validation-20261130-122231-844059 | hog_lbp | validation | 0.0874 | 0.2358 | 0.1299 | 0.1650 | 5.746 | images=300; cfg=b7e77401786b; reports\validation_hog_lbp_metrics.json |
| 2026-11-30 14:45 WIB | validation-20261130-144519-111007 | hog | validation | 0.0673 | 0.2092 | 0.1013 | 0.1353 | 5.189 | images=300; cfg=60893aa4f73c; reports\validation_hog_metrics.json |
| 2026-11-30 14:45 WIB | validation-20261130-144519-111007 | hog_lbp | validation | 0.0694 | 0.1629 | 0.1136 | 0.1336 | 7.041 | images=300; cfg=60893aa4f73c; reports\validation_hog_lbp_metrics.json |
| 2026-11-30 16:44 WIB | validation-20261130-164442-019643 | hog | validation | 0.0572 | 0.1600 | 0.1064 | 0.1278 | 4.399 | images=300; cfg=8990ea9b8276; reports\validation_hog_metrics.json |
| 2026-11-30 16:44 WIB | validation-20261130-164442-019643 | hog_lbp | validation | 0.0826 | 0.2057 | 0.1357 | 0.1631 | 5.213 | images=300; cfg=8990ea9b8276; reports\validation_hog_lbp_metrics.json |
| 2026-11-30 17:15 WIB | test-20261130-171521-760969 | hog_lbp | test | 0.0700 | 0.1779 | 0.1212 | 0.1421 | 4.249 | images=300; cfg=8990ea9b8276; reports\test_hog_lbp_metrics.json |
