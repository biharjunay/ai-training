# Fase 1 — Audit Dataset dan Notebook

> Status: audit awal selesai berdasarkan isi dan output notebook yang tersimpan di branch `main`.
> Branch kerja perbaikan: `analysis/ml-notebook-improvements`.
> Catatan reproduksibilitas: angka di bawah adalah hasil eksekusi yang sudah tersimpan pada notebook saat diaudit, bukan hasil eksekusi ulang pada environment baru.

## 1. Ringkasan eksekutif

| Area | Temuan | Implikasi |
|---|---|---|
| Classification | 442 pertandingan, 28 kolom | Dataset relatif kecil; model kompleks mudah overfit. |
| Target | 213 Red menang (48,2%) dan 229 Blue menang (51,8%) | Kelas cukup seimbang; accuracy baseline sekitar 51,8%. |
| Label consistency | `win` dan `win_team` konsisten 100% pada pemeriksaan notebook | Target turunan dari `win_team` dapat digunakan setelah validasi label. |
| Duplicate | 0 baris duplikat pada pemeriksaan yang tersimpan | Tidak ada duplikasi baris identik yang terdeteksi. |
| Missing values | Output pemeriksaan kolom tidak menunjukkan nilai kosong | Pipeline imputasi tetap berguna untuk kategori baru/missing pada data mendatang. |
| Classification performance | Outer CV accuracy terbaik sekitar 55,5%; holdout accuracy 59,6% | Belum mencapai target 70%; peningkatan fitur perlu diprioritaskan. |
| Overfitting | SVM outer-CV train accuracy 99,8%, validation accuracy 55,5% | Kesenjangan besar menunjukkan overfitting. |
| Hero clustering | 89 hero aktif dianalisis; K=10 menghasilkan cluster terkecil berisi 2 hero | K=10 perlu ditinjau; ukuran cluster kecil dapat membuat interpretasi rapuh. |
| Team clustering | 22 tim; K=4 menghasilkan ukuran cluster 5, 7, 5, 5 | K=4 adalah kandidat yang masuk akal, tetapi hasil tetap eksploratif karena sampel entitas kecil. |

## 2. Audit classification

### 2.1 Struktur dan target

Notebook membaca `Match.csv` dengan ukuran **442 baris × 28 kolom**. Target biner dibentuk dari `win_team`:
- `0` = Red menang
- `1` = Blue menang

Pemeriksaan yang tersimpan menunjukkan konsistensi `win` terhadap `win_team` sebesar **100%**. Distribusi target:
- Red menang: **213 (48,2%)**
- Blue menang: **229 (51,8%)**

Distribusi ini tidak menunjukkan ketimpangan kelas yang berat. Oleh karena itu, accuracy tetap dapat dilaporkan, tetapi perlu didampingi balanced accuracy, F1, dan ROC-AUC.

### 2.2 Duplikasi dan missing values

- Baris duplikat identik: **0**.
- Tabel missing-value yang tersimpan menunjukkan tidak ada missing value pada kolom yang diperiksa.
- Normalisasi kategori mengubah string kosong/NA menjadi kategori `unknown`; imputasi dalam pipeline tetap dipertahankan sebagai perlindungan untuk input baru.

### 2.3 Risiko data leakage

Fitur prediksi yang digunakan saat ini adalah identitas tim, pick hero, dan ban hero. Ini sesuai dengan skenario prediksi sebelum pertandingan.

Kolom yang harus dikeluarkan dari fitur:
- `win` dan `win_team`: secara langsung mengungkap label hasil.
- `mvp`: diketahui setelah pertandingan.
- `time(minutes)`: durasi aktual pertandingan, bukan informasi pra-pertandingan.
- `date` dan `game`: saat ini dikeluarkan dari model; tanggal tetap perlu dipertahankan terpisah untuk validasi kronologis.

Target dibuat dari `win_team`, sehingga kolom tersebut tidak boleh masuk kembali ke matriks fitur. Pemeriksaan konsistensi label bukan alasan untuk memasukkan kolom `win` ke model.

### 2.4 Baseline dan performa tersimpan

Hasil outer stratified CV pada training set:

| Model | Accuracy mean | ROC-AUC mean | Train accuracy mean |
|---|---:|---:|---:|
| SVM (RBF) | 55,53% | 0,5447 | 99,79% |
| KNN (tuned) | 54,38% | 0,5133 | 63,18% |
| Extra Trees | 52,12% | 0,5321 | 100,00% |
| Random Forest | 52,12% | 0,5282 | 99,72% |
| Logistic Regression | 50,99% | 0,5172 | 100,00% |
| Decision Tree | 50,68% | 0,5017 | 89,23% |
| Dummy baseline | 51,84% | 0,5000 | 51,84% |

Model yang dipilih oleh notebook saat ini adalah SVM (RBF), karena outer-CV ROC-AUC tertinggi. Hasil holdout tersimpan:
- Accuracy: **59,55%**
- Balanced accuracy: **59,13%**
- Precision: **58,93%**
- Recall: **71,74%**
- F1-score: **64,71%**
- ROC-AUC: **0,6011**

SVM mengungguli dummy pada accuracy dan ROC-AUC holdout, tetapi peningkatannya masih terbatas. Train accuracy yang hampir 100% dan outer-CV accuracy sekitar 55,5% merupakan indikasi kuat bahwa model terlalu menyesuaikan data training.

### 2.5 Diagnostik KNN dan PCA

Eksperimen KNN satu putaran memilih K=25 berdasarkan mean ROC-AUC CV sebesar **0,5362**. Namun, KNN yang dituning di dalam nested CV memperoleh outer-CV ROC-AUC **0,5133**. Angka tersebut tidak identik karena prosedur evaluasinya berbeda: pencarian K manual memakai CV pada training set, sedangkan nested CV mengukur proses tuning pada outer folds yang terpisah. Untuk estimasi generalisasi, hasil nested CV lebih layak dijadikan acuan.

Decision boundary KNN menggunakan PCA 2D hanya menjelaskan **2,2% variansi**. Visual tersebut berguna sebagai ilustrasi konsep, tetapi tidak cukup merepresentasikan struktur fitur lengkap dan tidak boleh dipakai untuk menyimpulkan kualitas model.

## 3. Audit clustering

### 3.1 Hero

Notebook menganalisis **89 hero aktif**. Hasil yang tersimpan menunjukkan:
- K=5 memiliki Silhouette tertinggi (sekitar **0,3712**).
- K=10 memiliki Davies-Bouldin terendah (sekitar **0,8947**).
- K=2 memiliki Calinski-Harabasz tertinggi.
- K=10 yang saat ini dipilih menghasilkan cluster dengan anggota sekecil **2 hero**.

Tidak ada satu metrik yang secara universal menentukan K terbaik. Pemilihan K=10 hanya karena peringkat gabungan perlu ditinjau kembali bersama Elbow, ukuran cluster, PCA, dan kemudahan interpretasi. K=4 dan K=5 layak dibandingkan sebagai kandidat yang lebih ringkas; keputusan akhir harus didukung profil cluster, bukan ditetapkan hanya dari satu skor.

### 3.2 Tim

Notebook menganalisis **22 tim** dengan lima fitur numerik: win rate, average KDA, rata-rata durasi pertandingan, first blood rate, dan hero pool.

Hasil evaluasi K:
- K=4: Silhouette **0,2679**, Davies-Bouldin **1,0781**, Calinski-Harabasz **9,6563**.
- K=5: Davies-Bouldin terbaik (**0,9164**), tetapi menghasilkan cluster terkecil hanya **1 tim**.
- K=3: Calinski-Harabasz terbaik (**10,1415**).

K=4 dipilih oleh rata-rata peringkat metrik dan menghasilkan ukuran cluster **5, 7, 5, 5**. Ini kompromi awal yang cukup masuk akal dibanding K=5 yang memiliki singleton, tetapi clustering tim tetap eksploratif karena hanya ada 22 entitas.

### 3.3 Outlier

Isolation Forest digunakan sebagai penanda observasi yang tidak biasa, bukan untuk menghapus data otomatis. Outlier dapat merepresentasikan tim/hero dengan pola pemakaian atau statistik yang memang berbeda. Pemeriksaan domain dan visualisasi diperlukan sebelum memutuskan perlakuan khusus.

## 4. Keputusan perbaikan setelah audit

### Classification — prioritas berikutnya

1. Pertahankan holdout test yang belum digunakan untuk tuning.
2. Tambahkan validasi kronologis setelah memastikan format dan rentang `date` dapat diurutkan dengan benar. Bandingkan dengan stratified CV; jangan menggabungkan hasil keduanya seolah-olah metrik yang sama.
3. Uji ablation berdasarkan kelompok fitur: team-only, draft-only, dan team+draft.
4. Uji encoding draft yang lebih sesuai: representasi pick/ban sebagai kumpulan hero (mengurangi ketergantungan pada urutan slot), jumlah pick/ban, serta komposisi hero yang valid.
5. Historical win rate hero/tim hanya boleh dihitung dari pertandingan yang terjadi sebelum pertandingan target dan harus dibangun di dalam setiap training fold. Jika data tidak memiliki tanggal/urutan yang cukup andal, fitur historis tidak digunakan.
6. Tuning model harus dilakukan pada training data melalui cross-validation. Karena target proyek adalah accuracy minimal 70%, tampilkan accuracy sebagai metrik sasaran, namun tetap pantau balanced accuracy, F1, ROC-AUC, dan variasi fold.
7. Jangan mengklaim target 70% tercapai sebelum hasil evaluasi yang benar-benar independen mendukungnya.

### Clustering — prioritas berikutnya

1. Bandingkan K hero=4, 5, dan 10 menggunakan ukuran cluster, metrik internal, dan interpretasi profil.
2. Pertahankan K tim=4 sebagai kandidat, lalu bandingkan dengan K=3 dan K=5.
3. Tambahkan silhouette plot per cluster dan ringkasan ukuran cluster.
4. Pertahankan PCA sebagai visualisasi proyeksi, bukan bukti tunggal kualitas cluster.
5. Laporkan keterbatasan jumlah tim dan jangan menafsirkan nomor cluster sebagai peringkat kekuatan.

## 5. Batasan audit ini

- Audit ini menggunakan source code dan output yang sudah tersimpan di notebook pada saat pemeriksaan; notebook belum dijalankan ulang dari clean kernel dalam proses audit ini.
- File CSV sumber tidak dievaluasi ulang secara independen pada tahap ini.
- Belum ada hasil time-based validation yang dapat dilaporkan.
- Belum ada hasil eksperimen feature engineering baru; semua angka performa di atas adalah baseline dari notebook yang ada.
- Target accuracy 70% adalah sasaran eksperimen, bukan jaminan.

## 6. Checklist progres

- [x] Membaca struktur dan output kedua notebook.
- [x] Memeriksa jumlah data, distribusi target, duplikasi, dan missing-value report yang tersimpan.
- [x] Meninjau fitur dan risiko leakage.
- [x] Mencatat baseline classification dan hasil clustering saat ini.
- [ ] Memverifikasi distribusi tanggal dan kelayakan time-based split.
- [ ] Mengimplementasikan ablation dan feature engineering classification.
- [ ] Mengoptimalkan dan mengevaluasi classification.
- [ ] Meninjau ulang pemilihan K hero dan tim.
- [ ] Menjalankan ulang kedua notebook dari clean kernel.


---

# Fase 2 — Feature Engineering dan Preprocessing

> Status: implementasi awal ditambahkan ke `main.ipynb`; hasil numerik belum tersedia karena notebook belum dieksekusi ulang pada runtime yang memiliki file CSV sumber.

## 1. Perubahan yang diterapkan

### 1.1 Draft features dibuat tidak bergantung pada urutan slot

Sebelumnya, `pick_blue_1` dan `pick_blue_2` diperlakukan sebagai kategori berbeda berdasarkan posisi kolom. Jika angka slot hanya urutan pencatatan dan bukan urutan pick strategis yang bermakna, representasi itu dapat membuat model mempelajari perbedaan yang tidak relevan.

Implementasi baru:
- Menormalisasi nama hero dan alias.
- Mengurutkan lima pick untuk masing-masing sisi secara alfabetis per pertandingan.
- Mengurutkan lima ban untuk masing-masing sisi dengan cara yang sama.
- Mempertahankan identitas tim sebagai dua fitur terpisah.
- Menghasilkan tiga kelompok fitur: `Team-only`, `Draft-only`, dan `Team + Draft`.

Urutan alfabetis di sini bukan asumsi urutan draft dalam permainan; ini cara kanonis untuk merepresentasikan kumpulan hero. Dengan demikian, pertukaran slot input tidak mengubah representasi fitur.

### 1.2 Ablation study

Notebook sekarang membandingkan tiga kelompok fitur menggunakan:
- Logistic Regression.
- KNN dengan baseline K=25.
- SVM RBF.

Setiap eksperimen menggunakan stratified cross-validation pada training set dan melaporkan mean serta standard deviation accuracy, balanced accuracy, F1, dan ROC-AUC. Ablation ini mengukur kontribusi relatif kelompok fitur. KNN K=25 di sini adalah konfigurasi pembanding awal dari eksperimen sebelumnya, bukan klaim bahwa K=25 sudah optimal.

### 1.3 Pipeline preprocessing

Fungsi preprocessing kini menerima daftar fitur secara eksplisit. Imputasi, One-Hot Encoding, dan scaling tetap berada di dalam Pipeline sehingga setiap fold hanya mempelajari transformasi dari bagian training fold.

## 2. Mengapa historical statistics belum ditambahkan

Historical hero/team win rate dapat membantu prediksi, tetapi hanya jika tanggal pertandingan valid dan urutannya dapat dipercaya. Fitur historis harus menggunakan pertandingan yang benar-benar terjadi sebelum baris target. Selain itu, perhitungan perlu dilakukan secara fold-safe. Menghitung win rate dari keseluruhan dataset sebelum split akan membocorkan informasi target.

Karena itu, historical statistics sengaja ditunda sampai validasi kronologis diimplementasikan dan diuji.

## 3. Status hasil

Notebook telah diperbarui, tetapi seluruh output lama dihapus agar tidak menampilkan hasil yang berasal dari versi kode sebelumnya. Hasil ablation baru akan tersedia setelah `main.ipynb` dijalankan dari awal dengan `Match.csv` yang sesuai.

Belum ada klaim bahwa fitur baru meningkatkan accuracy atau bahwa target 70% telah tercapai.


---

# Fase 3 — Classification Optimization

> Status: strategi tuning nested CV dan audit tanggal telah ditambahkan ke notebook. Belum ada angka hasil baru karena notebook belum dijalankan ulang bersama `Match.csv`.

## 1. Tuning hyperparameter lintas model

Sebelumnya, pencarian hyperparameter mendalam terutama diterapkan pada KNN. Notebook sekarang menggunakan `GridSearchCV` di inner CV untuk seluruh kandidat:
- Logistic Regression: regularisasi `C`.
- KNN: jumlah tetangga, bobot tetangga, dan metrik jarak (`p=1/2`).
- Decision Tree: kedalaman maksimum, minimum sampel daun, dan pruning melalui `ccp_alpha`.
- Random Forest dan Extra Trees: kedalaman, ukuran minimum daun, dan jumlah fitur yang dipertimbangkan.
- SVM RBF: `C` dan `gamma`.

Outer stratified CV mengukur proses tuning pada fold yang tidak digunakan oleh inner search. Setelah kandidat dipilih berdasarkan outer-CV ROC-AUC, `GridSearchCV` ditrain ulang pada seluruh training set sebelum satu kali evaluasi holdout. Test set tidak dipakai dalam pencarian hyperparameter.

Ruang pencarian sengaja dibatasi karena dataset hanya memiliki 442 baris. Ini bukan jaminan bahwa parameter terbaik global telah ditemukan.

## 2. Diagnostik generalisasi

Tabel perbandingan outer CV tetap melaporkan metrik validation dan kini juga menghitung selisih train accuracy terhadap validation accuracy sebagai indikator generalization gap. Gap besar perlu ditinjau sebagai indikasi overfitting, bukan sebagai metrik kualitas tunggal.

## 3. Audit tanggal dan batas temporal validation

Jika kolom `date` tersedia, notebook sekarang memeriksa:
- Persentase nilai tanggal yang berhasil diparse.
- Jumlah tanggal unik.
- Rentang tanggal minimum–maksimum.
- Jumlah baris dengan tanggal yang tidak dapat diparse.

Audit tersebut bersifat diagnostik dan belum mengaktifkan temporal split. Format tanggal, urutan pertandingan, dan kecukupan data per periode belum diverifikasi melalui eksekusi baru. Random stratified CV dan temporal validation harus dilaporkan terpisah karena menguji skenario generalisasi yang berbeda.

## 4. Status hasil

Semua output notebook dibersihkan setelah perubahan kode agar angka dari versi sebelumnya tidak disalahartikan sebagai hasil tuning baru. Belum ada klaim bahwa model mencapai accuracy 70%, bahwa tuning meningkatkan performa, atau bahwa temporal validation telah berhasil.


---

# Perbaikan waktu eksekusi klasifikasi

Setelah laporan notebook tampak terus loading, beban komputasi ditinjau. Versi sebelumnya menjalankan ablation 9 kombinasi × 5 folds, K sweep hingga 16 kandidat × 5 folds, serta nested CV 6 model dengan 5 outer × 4 inner folds. Grid pencarian juga mencakup banyak konfigurasi pohon dan SVM.

Untuk mengurangi waktu eksekusi tanpa menghilangkan struktur evaluasi:
- Outer CV dikurangi menjadi 3 folds dan inner CV menjadi 3 folds.
- KNN search diringkas menjadi K = 5, 15, 25 dengan distance weights dan Euclidean distance.
- Eksperimen K terpisah menggunakan lima nilai: 5, 10, 15, 20, 25.
- Ruang pencarian Logistic Regression, Decision Tree, Random Forest, Extra Trees, dan SVM dipersempit.
- Jumlah pohon Random Forest dan Extra Trees dikurangi dari 300 menjadi 100.
- Ablation dan nested CV menggunakan `n_jobs=1` agar tidak memicu oversubscription proses pada lingkungan notebook.
- Progress print ditambahkan pada ablation, K sweep, dan setiap model nested CV.
- Permutation importance dikurangi menjadi 5 pengulangan.

Trade-off: 3×3 folds lebih cepat tetapi estimasi CV lebih kasar daripada 5×4. Ruang pencarian ringkas juga tidak menjamin parameter optimum global. Perubahan ini ditujukan agar notebook selesai dijalankan dan hasilnya dapat diperiksa secara iteratif.
