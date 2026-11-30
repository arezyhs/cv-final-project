# Referensi Inti

Referensi berikut digunakan langsung untuk menjelaskan metode, studi ablasi, dan dataset proyek.

1. **Wang, X., Wang, S., et al. (2022).** *Vehicle detection in severe weather based on pseudo-visual search and HOG–LBP feature fusion*. *Proceedings of the Institution of Mechanical Engineers, Part D: Journal of Automobile Engineering*, 236(7), 1607–1618. https://doi.org/10.1177/09544070211036311  
   Rujukan utama arsitektur ekstraksi fitur **HOG–LBP feature fusion + Linear SVM** yang diadaptasi dalam proyek ini dengan mengganti *pseudo-visual search* menjadi Selective Search untuk deteksi multi-kelas objek jalan raya.

2. **Uijlings, J. R. R., van de Sande, K. E. A., Gevers, T., & Smeulders, A. W. M. (2013).** *Selective search for object recognition*. *International Journal of Computer Vision*, 104(2), 154–171. https://doi.org/10.1007/s11263-013-0620-5  
   Dasar metode Selective Search untuk menghasilkan kandidat *region proposal* secara hierarkis (*bottom-up grouping*).

3. **Dalal, N., & Triggs, B. (2005).** *Histograms of oriented gradients for human detection*. *Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, 886–893. https://doi.org/10.1109/CVPR.2005.177  
   Referensi foundational deskriptor HOG (`9` orientasi, cell `8×8`, block `2×2`, normalisasi `L2-Hys`) dan *Hard Negative Mining* dengan Linear SVM.

4. **Nguyen, D. T., Li, W., & Ogunbona, P. O. (2016).** *Human detection from images and videos: A survey*. *Pattern Recognition*, 51, 148–175. https://doi.org/10.1016/j.patcog.2015.08.027  
   Dasar formulasi dan analisis penggabungan fitur gradien HOG dan tekstur mikro LBP (*HOG-LBP feature fusion*) dengan klasifikator Linear SVM.

5. **Lashkov, I., Yuan, R., & Zhang, G. (2025).** *Machine learning-based vehicle detection and tracking based on headlight extraction and GMM clustering under low illumination conditions*. *Expert Systems with Applications*, 267, 126240. https://doi.org/10.1016/j.eswa.2024.126240  
   Pendukung terkini (2025): penerapan gabungan fitur HOG dan LBP dengan Linear SVM untuk menekan *false positive* deteksi kendaraan pada kondisi pencahayaan jalan yang bervariasi.

6. **Yu, F., Chen, H., Wang, X., Xian, W., Chen, Y., Liu, F., Madhavan, V., & Darrell, T. (2020).** *BDD100K: A diverse driving dataset for heterogeneous multitask learning*. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2636–2645. https://doi.org/10.1109/CVPR42600.2020.00193  
   Referensi resmi dataset BDD100K (PDF Open Access: https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_BDD100K_A_Diverse_Driving_Dataset_for_Heterogeneous_Multitask_Learning_CVPR_2020_paper.pdf).
