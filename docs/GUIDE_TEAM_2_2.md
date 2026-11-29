# Ringkasan Metode — Kelompok 2-2

Sistem melakukan multi-class object detection dengan Selective Search sebagai pembentuk region proposal. Baseline merepresentasikan setiap region menggunakan HOG, sedangkan model usulan menggunakan concatenation HOG dan LBP. Kedua feature vector diklasifikasikan oleh Linear SVM.

Training memanfaatkan ground-truth crop dari `car`, `person`, dan `traffic sign`, serta background proposal Selective Search dengan IoU di bawah 0,2 terhadap seluruh ground truth dalam image yang sama. Positive crop diseimbangkan hingga 1.200 per class melalui horizontal flip yang deterministik untuk class minoritas; background dibatasi hingga 3.000 crop. Nilai `C` Linear SVM dipilih dari kandidat konfigurasi menggunakan stratified crop holdout.

Pada inference, image diperkecil menjadi 0,5× sebelum Selective Search mode `fast` dijalankan. Proposal dengan ukuran kurang dari 24 px dibuang. Proposal yang lolos diklasifikasikan pada ukuran 64×128 px dan hasilnya disaring dengan NMS per class.

## Evaluasi

Validation digunakan untuk memilih nilai `C` dan confidence threshold per class. Candidate detection disimpan terlebih dahulu, lalu threshold dipilih berdasarkan F1@0.5 pada validation. Test disimpan untuk pengukuran akhir dan hanya memakai threshold yang telah dikunci. Metrik yang dicatat terdiri atas AP per class, mAP@0.5, precision, recall, F1, TP, FP, FN, serta seconds/image.

Ringkasan numerik, grafik EDA, Precision-Recall curve, tabel perbandingan model, dan visualisasi detection dihasilkan otomatis oleh pipeline. Lokasi setiap artefak dicatat dalam [reports/README.md](../reports/README.md).
