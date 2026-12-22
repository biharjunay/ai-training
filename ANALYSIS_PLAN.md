# Rencana Analisis Machine Learning

Repository: `biharjunay/ai-training`

## Tujuan
Menyusun dua notebook yang terpisah dan dapat direproduksi: klasifikasi hasil pertandingan dan clustering hero/tim. Penjelasan konsep, alasan pemilihan model/K, visualisasi, serta keterbatasan ditulis langsung dalam Markdown notebook.

## Notebook 1 — `main.ipynb` (Classification)
- Target: sisi pemenang Blue/Red dari `win_team`.
- Fitur: identitas tim, hero pick, hero ban.
- Mencegah leakage dengan mengecualikan `win`, `win_team`, `mvp`, `time(minutes)`, `date`, dan `game`.
- EDA: distribusi target, tim, hero pick, missing values, korelasi numerik, duplikasi.
- Preprocessing: normalisasi kategori, imputasi, One-Hot Encoding, scaling untuk KNN; semua berada di Pipeline.
- Kandidat: Dummy, Logistic Regression, KNN, Decision Tree, Random Forest, Extra Trees, SVM.
- KNN: uji K ganjil dengan cross-validation, visualisasi metrik terhadap K, dan decision boundary K=1/3/5/7 pada proyeksi PCA 2D.
- Perbandingan model: outer stratified CV; KNN menggunakan inner GridSearchCV agar tuning terpisah dari estimasi outer fold.
- Evaluasi final: holdout test satu kali, confusion matrix, ROC, precision-recall, baseline, permutation importance.
- Metrik: Accuracy, Balanced Accuracy, Precision, Recall, F1, ROC-AUC, dan variasi antar-fold.

## Notebook 2 — `clustering.ipynb` (Clustering)
- Algoritma clustering: K-Means.
- Dataset: `Heroes.csv` dan `Team.csv`, dianalisis terpisah.
- Scaling: StandardScaler.
- Pemilihan K: Elbow/Inertia, Silhouette, Davies-Bouldin, Calinski-Harabasz.
- Interpretasi: PCA untuk beberapa nilai K, ukuran cluster, profil cluster, heatmap z-score dan nilai asli, heatmap tingkat entitas.
- Diagnostik: Isolation Forest hanya untuk outlier; dendrogram Ward hanya visualisasi eksploratif, bukan algoritma clustering kedua.
- Output: assignment CSV dan tabel evaluasi K.

## Prinsip validitas
1. Jangan memasukkan informasi hasil pertandingan ke fitur prediksi.
2. Jangan memilih model berdasarkan test set.
3. Jangan menyamakan KNN dengan K-Means: KNN adalah supervised (K tetangga), K-Means adalah unsupervised (K cluster).
4. Jangan mengarang nilai akurasi atau nilai K sebelum notebook dijalankan.
5. Accuracy rendah harus dianalisis melalui baseline, cross-validation, ukuran data, kualitas fitur, dan variasi hasil; bukan ditutupi dengan manipulasi test set.
6. Visualisasi PCA 2D dan decision boundary adalah proyeksi untuk interpretasi, bukan pengganti evaluasi pada fitur penuh.

## Batasan yang harus dilaporkan
- Dataset pertandingan relatif kecil; estimasi performa dapat memiliki variasi besar.
- Draft hero dan identitas tim mungkin belum cukup menjelaskan hasil pertandingan.
- Random stratified split tidak otomatis mengukur generalisasi ke musim/periode masa depan.
- Clustering menunjukkan kemiripan berdasarkan fitur yang tersedia, bukan peringkat kekuatan hero atau tim.
- Notebook harus dijalankan ulang dari atas ke bawah pada environment dengan dependency yang sesuai sebelum angka aktual dimasukkan ke laporan.
