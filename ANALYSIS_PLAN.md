# Rencana Analisis Machine Learning

Repository: `biharjunay/ai-training`
Branch pengerjaan: `analysis/ml-notebook-improvements`

## Tujuan

Menyempurnakan dua notebook yang dapat direproduksi dan dapat dipertanggungjawabkan secara akademik:

- `main.ipynb`: classification hasil pertandingan Mobile Legends.
- `clustering.ipynb`: clustering hero dan tim.

Sasaran eksperimen classification adalah accuracy minimal 70%. Angka ini merupakan target, bukan jaminan. Keberhasilan hanya boleh dinyatakan berdasarkan validasi yang tidak mengalami data leakage.

## Status fase

| Fase | Status | Artefak |
|---|---|---|
| 1. Audit dataset dan notebook | Selesai (audit awal dari source dan output tersimpan) | `DATASET_AUDIT.md` |
| 2. Feature engineering dan preprocessing | Implementasi awal selesai; perlu eksekusi dan evaluasi | `main.ipynb`, `DATASET_AUDIT.md` |
| 3. Classification optimization | Implementasi nested tuning dan audit tanggal ditambahkan; menunggu eksekusi | `main.ipynb`, `DATASET_AUDIT.md` |
| 4. Clustering optimization | Baseline tersedia; review pemilihan K belum diterapkan | `clustering.ipynb` |
| 5. Dokumentasi akademik dan visualisasi | Sebagian sudah ada; akan dilengkapi dengan hasil aktual | Kedua notebook + Markdown |
| 6. Final validation dan QA | Belum dimulai | Kedua notebook |

## Fase 1 — Audit dataset dan notebook

Audit awal menemukan:

- Classification: 442 pertandingan, 28 kolom; target 213 Red menang dan 229 Blue menang.
- Pemeriksaan notebook yang tersimpan melaporkan 0 baris duplikat dan tidak menunjukkan missing values.
- `win` konsisten dengan `win_team` pada pemeriksaan tersimpan.
- Fitur pra-pertandingan yang digunakan adalah identitas tim, pick, dan ban.
- `win`, `win_team`, `mvp`, dan `time(minutes)` harus dikeluarkan dari fitur; `date` dan `game` saat ini juga tidak digunakan sebagai fitur.
- Classification baseline: outer-CV accuracy terbaik 55,53% (SVM RBF); holdout accuracy 59,55%, ROC-AUC 0,6011.
- SVM menunjukkan indikasi overfitting (outer-CV train accuracy 99,79% vs validation accuracy 55,53%).
- Hero clustering menganalisis 89 hero aktif; K=10 menghasilkan cluster terkecil berisi 2 hero sehingga harus dibandingkan ulang dengan K=4/5.
- Team clustering menganalisis 22 tim; K=4 menghasilkan cluster berukuran 5, 7, 5, 5 dan menjadi kandidat awal yang wajar.

Detail temuan, angka, interpretasi, dan keterbatasan ada di [DATASET_AUDIT.md](DATASET_AUDIT.md).

**Peringatan reproduksibilitas:** angka audit diambil dari output yang sudah tersimpan pada notebook. Audit belum menjalankan ulang CSV dan notebook dari clean kernel, dan belum memiliki hasil time-based validation.

## Fase 2 — Feature engineering dan preprocessing

**Status implementasi:** selesai untuk representasi draft kanonis dan ablation study; belum dieksekusi ulang pada runtime data.

### Classification

Bandingkan tiga kelompok fitur (sudah ditambahkan ke notebook sebagai ablation study):
1. Team-only.
2. Draft-only.
3. Team + draft.

Eksperimen fitur:
- One-hot encoding untuk baseline.
- Representasi pick/ban sebagai himpunan hero agar model tidak terlalu bergantung pada urutan slot.
- Jumlah pick dan ban serta fitur komposisi draft yang valid.
- Historical hero/team win rate hanya jika tanggal/urutan data valid; statistik historis wajib dihitung dari pertandingan sebelumnya dan dibangun di dalam setiap training fold.

Semua imputasi, encoding, scaling, dan pemilihan fitur harus dipelajari hanya dari data training dalam pipeline/fold terkait.

Representasi pick/ban sekarang dikanonicalisasi dengan mengurutkan hero per sisi dan jenis aksi agar tidak bergantung pada urutan slot input. Ablation membandingkan Team-only, Draft-only, dan Team + Draft dengan Logistic Regression, KNN baseline, dan SVM RBF. Hasil aktual belum tersedia sampai notebook dijalankan ulang. Historical statistics ditunda sampai tanggal dan urutan pertandingan tervalidasi.

### Clustering

Periksa distribusi dan skala fitur hero/tim. StandardScaler tetap menjadi baseline; transformasi tambahan hanya dilakukan bila distribusi fitur mendukung dan alasannya dijelaskan.

## Fase 3 — Classification optimization

Model kandidat:
- DummyClassifier.
- Logistic Regression.
- KNN (wajib sebagai materi supervised learning).
- Decision Tree.
- Random Forest.
- Extra Trees.
- SVM.
- Model boosting tambahan hanya jika dependency dan ukuran data mendukung.

Strategi:
1. Pertahankan test set sebagai evaluasi akhir, bukan untuk tuning.
2. Gunakan Stratified CV pada training set untuk estimasi stabilitas.
3. Tambahkan time-based validation bila tanggal dapat diurutkan dan data cukup mendukung.
4. Bandingkan ablation fitur sebelum tuning mendalam.
5. Tuning hyperparameter melalui inner CV atau pipeline CV yang terpisah.
6. Laporkan accuracy sebagai target tugas, serta balanced accuracy, precision, recall, F1, ROC-AUC, dan variasi antar-fold.
7. Analisis confusion matrix, calibration/threshold jika relevan, dan error cases.
8. Jangan memaksakan 70% dengan leakage, memilih test set berulang kali, atau menghapus observasi yang tidak disukai.

## Fase 4 — Clustering optimization

Algoritma utama tetap K-Means. KNN bukan algoritma clustering.

- Hero: bandingkan K=4, K=5, dan K=10; gunakan Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz, ukuran cluster, silhouette plot, dan interpretasi profil.
- Tim: bandingkan K=3, K=4, dan K=5; perhatikan cluster singleton/kecil.
- Tambahkan visualisasi PCA dan heatmap profil.
- Outlier detector hanya menandai observasi untuk pemeriksaan; jangan otomatis menghapusnya.
- Jelaskan bahwa nomor cluster tidak memiliki makna peringkat.

## Fase 5 — Dokumentasi akademik dan visualisasi

Setiap bagian notebook perlu menjelaskan:
- Tujuan dan teori.
- Cara kerja algoritma.
- Alasan pemilihan model/parameter.
- Preprocessing dan pencegahan leakage.
- Cara membaca grafik.
- Hasil aktual dan interpretasinya.
- Kelebihan, kekurangan, dan keterbatasan.

Angka pada dokumentasi harus berasal dari eksekusi notebook yang terbaru. Jangan menuliskan hasil yang belum dijalankan sebagai hasil aktual.

## Fase 6 — Final validation dan QA

- Jalankan kedua notebook dari clean kernel secara berurutan.
- Pastikan tidak ada variabel tersembunyi dari eksekusi sebelumnya.
- Pastikan preprocessing dan feature engineering tidak melihat validation/test fold.
- Pastikan pemilihan model tidak menggunakan test set.
- Pastikan grafik, tabel, dan kesimpulan cocok.
- Pastikan CSV output berhasil dibuat dan kolomnya benar.
- Catat versi dependency, random seed, split, dan konfigurasi eksperimen.

## Prinsip validitas

1. KNN adalah supervised classification; K-Means adalah unsupervised clustering.
2. Target dan informasi pasca-pertandingan tidak boleh masuk ke fitur prediksi pra-pertandingan.
3. Test set tidak boleh digunakan untuk memilih fitur, model, hyperparameter, atau threshold.
4. Historical features harus bersifat strictly prior dan fold-safe.
5. Stratified CV dan time-based validation menjawab pertanyaan generalisasi yang berbeda; hasilnya dilaporkan terpisah.
6. Accuracy 70% adalah sasaran, bukan angka yang boleh direkayasa.
7. Bila hasil validasi tetap di bawah 70%, dokumentasikan keterbatasan data dan rekomendasi penambahan data.


## Update implementasi Fase 3

- Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees, dan SVM RBF kini dituning melalui `GridSearchCV` pada inner folds.
- Outer stratified CV digunakan untuk estimasi proses pemilihan hyperparameter.
- Ruang pencarian dibatasi agar sebanding dengan dataset kecil.
- Generalization gap ditambahkan ke tabel perbandingan.
- Audit tanggal menampilkan parse success, jumlah tanggal unik, dan rentang tanggal; temporal split masih menunggu verifikasi.
- Output lama notebook dihapus agar tidak tercampur dengan hasil kode baru.
- Belum ada angka performa Fase 3 dan belum ada klaim target accuracy 70% tercapai.
