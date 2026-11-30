# Ringkasan Metode — Kelompok 2-2

Sistem melakukan multi-class object detection pada dataset BDD100K (`car`, `person`, `traffic sign`) menggunakan pendekatan klasik 100% (*handcrafted features* + *classical ML*). Selective Search berperan sebagai pembentuk *region proposal*. Baseline merepresentasikan setiap region menggunakan HOG (`1.764` dimensi), sedangkan model usulan menggunakan fusi berbobot HOG dan spatial grid LBP (`1.924` dimensi). Kedua *feature vector* diklasifikasikan oleh `LinearSVC`.

## Training & Feature Extraction

1. **Positive Sampling:** Mengambil ground-truth crop (`box2d >= 24×24` px) ditambah *proposal-jittered positives* (`IoU >= 0.65`) agar model adaptif terhadap proposal Selective Search yang tidak presisi penuh. Jumlah sampel diseimbangkan hingga `2.500` per class melalui *horizontal flip* deterministik untuk class minoritas (`person`).
2. **Negative Sampling & Hard Negative Mining (HNM):** Mengambil hingga `6.000` background crop awal dari proposal Selective Search (`IoU < 0.25`) pada `350` image training. Setelah Round 1 `LinearSVC` dilatih, dilakukan **1 putaran Hard Negative Mining** pada `500` image training untuk mengumpulkan hingga `6.000` *false positive* ber-skor tertinggi, lalu model dilatih ulang (Round 2).
3. **Standardisasi & Fusi Fitur:** Seluruh crop diberi *context padding* `10%` di sekitar box dan di-resize ke `64×64` px. Vektor HOG (`9` orientasi, cell `8×8`, block `2×2`, `L2-Hys`) dinormalisasi L2. Pada model usulan, LBP (`radius=1`, `n_points=8`, `uniform`) dihitung pada grid spasial `4×4` (`160` dimensi), dinormalisasi L2, dan digabungkan dengan bobot `lbp_weight = 0.75`.
4. **Klasifikasi:** `LinearSVC` (`class_weight=None`) dilatih langsung pada fitur ternormalisasi L2 tanpa `StandardScaler` agar normalisasi blok HOG tetap terjaga. Nilai `C` dipilih dari `[0.5, 1.0, 2.0, 5.0]` menggunakan stratified crop holdout.

## Inference & Evaluasi

Pada inference, image di-*downscale* menjadi `0,75×` sebelum Selective Search mode `fast` dijalankan. Proposal disaring secara geometris (lebar/tinggi min `24` px, rasio area maks `0.45`, aspect ratio `0.20–4.00`, dan deduplikasi) hingga maksimum `1.500` proposal. Setiap RoI diekstrak dengan *context padding* `10%`, diprediksi skornya, disaring dengan *class-specific aspect ratio gating*, dan dirapikan dengan *class-wise NMS* (`IoU = 0.4`).

`Validation` (`300` image) digunakan untuk memilih nilai `C` dan *confidence threshold* per class (berdasarkan `F1@0.5` dari kandidat ber-floor `-0.5`). `Test` (`300` image) dijaga bebas kebocoran (*zero leakage*) dan hanya dievaluasi sekali memakai threshold yang sudah dikunci. `AP@0.5` dan `mAP@0.5` dihitung menggunakan interpolasi PASCAL VOC *monotonic precision envelope* pada daftar kandidat post-NMS lengkap, sedangkan `precision`, `recall`, `F1`, `TP`, `FP`, dan `FN` dihitung pada operating point hasil threshold.

Lokasi setiap artefak laporan, grafik, dan tabel dicatat dalam [reports/README.md](../reports/README.md).
