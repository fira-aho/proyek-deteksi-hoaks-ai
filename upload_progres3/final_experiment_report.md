# Laporan Lengkap Eksperimen Deteksi Berita Hoaks Berbahasa Indonesia

- **Waktu Generate Otomatis**: `2026-12-17 04:43:41`
- **Dataset Train-Dev (90%, 5-Fold CV)**: `21,839` artikel (`>512` token: `4` artikel)
- **Dataset Hold-Out Test Set (10%)**: `2,427` artikel (`Fakta=1,213`, `Hoaks=1,214`, `>512` token: `1` artikel)
- **Model Performa Terbaik (Hold-Out Test F1)**: **IndoBERT-base-p1** (`F1 = 0.9959`, `ROC-AUC = 0.9999`, `Inferensi = 3.2038 ms/teks`)
- **Best Fold Terpilih**: Bi-LSTM = Fold `0` | IndoBERT-base-p1 = Fold `4`

---

## 1. Perbandingan Komprehensif 3 Model

### 1.1 Hasil Stratified 5-Fold Cross-Validation (Mean ± Std, ddof=1)
| Model | CV_Accuracy | CV_Precision | CV_Recall | CV_F1 | CV_ROC_AUC | CV_Val_Loss | CV_Train_Time_Sec |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + Logistic Regression | 0.9824 ± 0.0025 | 0.9823 ± 0.0028 | 0.9825 ± 0.0029 | 0.9824 ± 0.0025 | 0.9984 ± 0.0006 | 0.1168 ± 0.0033 | 32.27 |
| Bi-LSTM | 0.9795 ± 0.0048 | 0.9856 ± 0.0033 | 0.9733 ± 0.0113 | 0.9793 ± 0.0049 | 0.9981 ± 0.0005 | 0.0625 ± 0.0119 | 579.45 |
| IndoBERT-base-p1 | 0.9946 ± 0.0020 | 0.9935 ± 0.0026 | 0.9958 ± 0.0025 | 0.9946 ± 0.0020 | 0.9998 ± 0.0001 | 0.0259 ± 0.0072 | 5044.72 |

### 1.2 Hasil Evaluasi Hold-Out Test Set (10%) & Efisiensi Inferensi
| Model | Test_Accuracy | Test_Precision | Test_Recall | Test_F1 | Test_ROC_AUC | Test_Log_Loss | Inference_ms_per_Text | Inference_Total_Sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + Logistic Regression | 0.9827 | 0.9819 | 0.9835 | 0.9827 | 0.9983 | 0.1086 | 0.1754 | 0.4258 |
| Bi-LSTM | 0.9778 | 0.9817 | 0.9736 | 0.9777 | 0.9978 | 0.0854 | 0.297 | 0.7207 |
| IndoBERT-base-p1 | 0.9959 | 0.9951 | 0.9967 | 0.9959 | 0.9999 | 0.0243 | 3.2038 | 7.7756 |

### 1.3 Rincian Metrik Per Fold (5-Fold CV)

#### A. Baseline TF-IDF + Logistic Regression
| Fold | Best_Epoch | Accuracy | Precision | Recall | F1 | ROC_AUC | Val_Loss | Train_Time_Sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | - | 0.9849 | 0.9840 | 0.9858 | 0.9849 | 0.9984 | 0.1153 | 6.92 |
| 1 | - | 0.9817 | 0.9830 | 0.9803 | 0.9817 | 0.9986 | 0.1196 | 7.41 |
| 2 | - | 0.9785 | 0.9780 | 0.9789 | 0.9785 | 0.9974 | 0.1195 | 5.68 |
| 3 | - | 0.9828 | 0.9813 | 0.9844 | 0.9829 | 0.9986 | 0.1180 | 6.46 |
| 4 | - | 0.9842 | 0.9853 | 0.9831 | 0.9842 | 0.9992 | 0.1118 | 5.81 |

#### B. Bi-LSTM (2-Layer + Masked Mean/Max Pooling)
| Fold | Best_Epoch | Accuracy | Precision | Recall | F1 | ROC_AUC | Val_Loss | Train_Time_Sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 8 | 0.9831 | 0.9875 | 0.9785 | 0.9830 | 0.9984 | 0.0661 | 166.48 |
| 1 | 4 | 0.9810 | 0.9875 | 0.9743 | 0.9809 | 0.9982 | 0.0575 | 105.91 |
| 2 | 3 | 0.9794 | 0.9812 | 0.9776 | 0.9794 | 0.9974 | 0.0698 | 91.45 |
| 3 | 3 | 0.9714 | 0.9886 | 0.9538 | 0.9709 | 0.9979 | 0.0747 | 92.30 |
| 4 | 5 | 0.9826 | 0.9830 | 0.9821 | 0.9826 | 0.9988 | 0.0446 | 123.30 |

#### C. IndoBERT-base-p1 (Full Fine-Tuning)
| Fold | Best_Epoch | Accuracy | Precision | Recall | F1 | ROC_AUC | Val_Loss | Train_Time_Sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2 | 0.9918 | 0.9922 | 0.9913 | 0.9918 | 0.9998 | 0.0328 | 858.71 |
| 1 | 3 | 0.9963 | 0.9959 | 0.9968 | 0.9963 | 0.9999 | 0.0193 | 1038.28 |
| 2 | 2 | 0.9940 | 0.9913 | 0.9968 | 0.9941 | 0.9996 | 0.0277 | 968.56 |
| 3 | 2 | 0.9943 | 0.9914 | 0.9973 | 0.9943 | 0.9997 | 0.0323 | 979.40 |
| 4 | 3 | 0.9968 | 0.9968 | 0.9968 | 0.9968 | 1.0000 | 0.0174 | 1199.77 |

---

## 2. Analisis Kurva Konvergensi & Overfitting (Loss per Epoch — Best Fold)

### 2.1 Bi-LSTM — Best Fold 0
| Epoch | Train_Loss | Val_Loss | Gap_(Val-Train) | Val_F1 | Catatan |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.2351 | 0.1130 | -0.1221 | 0.9578 |  |
| 2 | 0.0787 | 0.0769 | -0.0018 | 0.9724 |  |
| 3 | 0.0415 | 0.0809 | +0.0394 | 0.9770 |  |
| 4 | 0.0314 | 0.0767 | +0.0453 | 0.9790 |  |
| 5 | 0.0175 | 0.0755 | +0.0580 | 0.9826 |  |
| 6 | 0.0150 | 0.0735 | +0.0585 | 0.9800 |  |
| 7 | 0.0138 | 0.0964 | +0.0827 | 0.9776 |  |
| 8 | 0.0105 | 0.0661 | +0.0556 | 0.9830 | **Best Epoch** |
| 9 | 0.0084 | 0.0988 | +0.0903 | 0.9782 |  |
| 10 | 0.0043 | 0.0952 | +0.0909 | 0.9817 |  |
| 11 | 0.0033 | 0.0828 | +0.0795 | 0.9824 |  |

### 2.2 IndoBERT-base-p1 — Best Fold 4
| Epoch | Train_Loss | Val_Loss | Gap_(Val-Train) | Val_F1 | Catatan |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.1182 | 0.0236 | -0.0946 | 0.9936 |  |
| 2 | 0.0226 | 0.0306 | +0.0081 | 0.9931 |  |
| 3 | 0.0070 | 0.0174 | +0.0104 | 0.9968 | **Best Epoch** |
| 4 | 0.0015 | 0.0218 | +0.0203 | 0.9970 |  |
| 5 | 0.0001 | 0.0224 | +0.0223 | 0.9968 |  |

---

## 3. Analisis Confusion Matrix, False Positive (FP), & False Negative (FN)
| Model | TN | FP | FN | TP | Total_Error | Error_Rate_% | FP_%_Total | FN_%_Total | FPR_%_(FP/Fakta) | FNR_%_(FN/Hoaks) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + Logistic Regression | 1191 | 22 | 20 | 1194 | 42 | 1.73 | 0.91 | 0.82 | 1.81 | 1.65 |
| Bi-LSTM | 1191 | 22 | 32 | 1182 | 54 | 2.22 | 0.91 | 1.32 | 1.81 | 2.64 |
| IndoBERT-base-p1 | 1207 | 6 | 4 | 1210 | 10 | 0.41 | 0.25 | 0.16 | 0.49 | 0.33 |

---

## 4. Breakdown Akurasi & Error per Sumber Portal (Hold-Out Test Set)
| Portal | Kelas | N_Test | LR_Acc | LR_Err | BiLSTM_Acc | BiLSTM_Err | IndoBERT_Acc | IndoBERT_Err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| antaranews | Fakta (0) | 406 | 0.9975 | 1 | 0.9901 | 4 | 0.9951 | 2 |
| kompas | Fakta (0) | 450 | 1.0 | 0 | 0.9978 | 1 | 1.0 | 0 |
| detik | Fakta (0) | 357 | 0.9412 | 21 | 0.9524 | 17 | 0.9888 | 4 |
| turnbackhoax | Hoaks (1) | 607 | 0.9736 | 16 | 0.9753 | 15 | 0.9934 | 4 |
| komdigi | Hoaks (1) | 607 | 0.9934 | 4 | 0.972 | 17 | 1.0 | 0 |

---

## 5. Analisis Kasus Komparatif: Baseline TF-IDF+LR vs IndoBERT-base-p1

- **Keduanya BENAR**: `2,380` artikel
- **Baseline LR SALAH, IndoBERT BENAR (IndoBERT unggul)**: `37` artikel
- **Baseline LR BENAR, IndoBERT SALAH (Baseline LR unggul)**: `5` artikel
- **Keduanya SALAH**: `5` artikel

### 5.1 Contoh Konkret: Baseline LR SALAH → IndoBERT BENAR (Top 3)
| ID | Portal | Aktual | Token_Len | LR_Pred_(Prob) | IndoBERT_Pred_(Prob) | Cuplikan_Teks_(250_kar) |
| --- | --- | --- | --- | --- | --- | --- |
| 23838 | turnbackhoax | Hoaks (1) | 505 | 0 (0.0415) | 1 (0.9998) | berita terpopuler akhir pekan, gudang peluru armed di bantar gebang meledak hingga polisi ungkap motif pengasuh aniaya balita berusia 3 tahun. jakarta antara jacx - sejumlah berita unggulan akhir pekan yang menarik untuk disimak, gudang amunisi artil |
| 22654 | detik | Fakta (0) | 35 | 1 (0.8242) | 0 (0.0000) | video: menggendut cuma gara-gara kecap sesendok?. ya jelas, sesendok tapi nyendoknya nggak berhenti-berhenti. kecap gula |
| 7437 | turnbackhoax | Hoaks (1) | 83 | 0 (0.2109) | 1 (0.9999) | ! video verrell bramasta ditangkap terkait kasus narkoba. varrell tertangkap pada saat membawa barang terlarang seberat 1,72 gram dan varrell tengah kedapatan membawa barang terlarang pada saat dilakukan operasi pekat sekitar pukul 16.30 wib. pada sa |

### 5.2 Contoh Konkret: Baseline LR BENAR → IndoBERT SALAH (Top 3)
| ID | Portal | Aktual | Token_Len | LR_Pred_(Prob) | IndoBERT_Pred_(Prob) | Cuplikan_Teks_(250_kar) |
| --- | --- | --- | --- | --- | --- | --- |
| 12967 | antaranews | Fakta (0) | 132 | 0 (0.0591) | 1 (0.9327) | pendaftaran peserta program beasiswa gojek 2026 telah dibuka. yayasan goto merah putih ygmp telah membuka pendaftaran peserta program beasiswa gojek 2026 sejak 1 april 2026. menurut siaran pers perusahaan yang diterima di jakarta pada jumat, pendafta |
| 12473 | turnbackhoax | Hoaks (1) | 101 | 1 (0.6096) | 0 (0.0003) | menkeu purbaya diteror, rumahnya kini dijaga provos tni. provos kini jaga kediaman menku purbaya usai di teror jendral agus subiyanto merespon cepat, terkait teror yang di alami keluarga menku purbaya, pasalnya setelah purbaya menjabat menku baru den |
| 5081 | antaranews | Fakta (0) | 124 | 0 (0.3747) | 1 (0.9370) | akses bebas ruang udara untuk as, rumor yang tak terbukti. ruang publik kita kembali diuji oleh isu strategis yang bergerak lebih cepat daripada fakta resminya. dalam beberapa hari terakhir, beredar narasi bahwa indonesia telah memberi blanket overfl |

---

## 6. Analisis Dampak Pemotongan 512 Token

### 6.1 Error Rate per Kelompok Panjang Token (Hold-Out Test Set)
| Kelompok_Token | N_Artikel | LR_Err | LR_ErrRate_% | BiLSTM_Err | BiLSTM_ErrRate_% | IndoBERT_Err | IndoBERT_ErrRate_% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <=128 | 1281 | 28 | 2.19 | 43 | 3.36 | 6 | 0.47 |
| 129-256 | 1130 | 11 | 0.97 | 8 | 0.71 | 4 | 0.35 |
| 257-512 | 15 | 3 | 20.0 | 3 | 20.0 | 0 | 0.0 |
| >512 | 1 | 0 | 0.0 | 0 | 0.0 | 0 | 0.0 |

### 6.2 Inspeksi Khusus Artikel `token_len > 512` pada Hold-Out Test Set
- Total artikel `>512` token di Hold-Out Test Set: **1** | Error Bi-LSTM: **0/1** | Error IndoBERT: **0/1**

| ID | Portal | Aktual | Token_Len | Baseline_LR | Bi-LSTM | IndoBERT | Cuplikan_Teks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 15970 | turnbackhoax | Hoaks (1) | 844 | BENAR (pred=1, p=0.7779) | BENAR (pred=1, p=1.0000) | BENAR (pred=1, p=1.0000) | skenario china caplok indonesia tanpa perang. sultrakini.com sejumlah wa group di sulawesi tenggara menyebar narasi yang menyebut adanya upaya tiongkok menguasai indonesia lewat ibu kota nusantara ikn. narasi yang bereda |

### 6.3 Inspeksi Khusus Artikel `token_len > 512` pada Out-Of-Fold Train-Dev
- Total artikel `>512` token di Out-Of-Fold Train-Dev: **4** | Error Bi-LSTM OOF: **0/4** | Error IndoBERT OOF: **0/4**

| ID | Fold | Portal | Aktual | Token_Len | Bi-LSTM_OOF | IndoBERT_OOF | Cuplikan_Teks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 6768 | 1 | turnbackhoax | Hoaks (1) | 640 | BENAR (pred=1, p=0.7383) | BENAR (pred=1, p=1.0000) | megawati soekarno putri dalam video ini bicara nyeri lutut dan pengobatannya. halo semuanya, nama saya megawati soekarno putri dan saya telah menderita osteoartritis selama 10 tahun saya merekam video ini untuk orang-ora |
| 23966 | 1 | turnbackhoax | Hoaks (1) | 778 | BENAR (pred=1, p=0.9667) | BENAR (pred=1, p=1.0000) | tautan pendaftaran transmigrasi. assalamualaikum, warahmatullah wabarakatuh. halo sahabat, keluargaku bahagia dimanapun teman-teman berada selamat datang kembali di rumah transmigrasi di upt watu tinawa, kecamatan latoma |
| 23563 | 2 | turnbackhoax | Hoaks (1) | 544 | BENAR (pred=1, p=0.9435) | BENAR (pred=1, p=0.9991) | pesan berantai sebut ada penodongan di stasiun tegalluar. ini ada wa grup lain yg anaknya naik ka whossh. hati2 ya assalamualaikum ibu² mau berbagi crt u keselamatan kita dan anak² kita. mau share dikit kejadian yg menim |
| 14987 | 4 | turnbackhoax | Hoaks (1) | 560 | BENAR (pred=1, p=0.7022) | BENAR (pred=1, p=0.9999) | surat undangan bimtek mengatasnamakan bpk. nomor 319 s.simnas x 09 2024 jakarta, 02 september 2024 sifat segera lampiran satu berkas perihal undangan simposium nasional bimtek kepada yth,- direksi pt. indonesia asahan al |

---

## 7. Contoh Konkret Sampel Kesalahan Terparah (High-Confidence FP & FN)

### 7.1 Bi-LSTM — Top 5 False Positive Terparah (Aktual: Fakta, Prediksi: Hoaks)
| ID | Portal | Token_Len | Prob_Hoaks | Cuplikan_Teks_(250_kar) |
| --- | --- | --- | --- | --- |
| 20401 | detik | 35 | 1.0000 | gerak cepat petugas tangani atap jebol di bandara soetta. petugas bandara soekarno-hatta bergerak cepat menangani gangguan atap di terminal 3 yang terjadi saat hujan lebat disertai angin kencang. |
| 17535 | detik | 36 | 0.9999 | menuju indonesia maju, sandiaga uno dorong transformasi ekonomi hijau. ekonomi hijau kian menguat di indonesia. sandiaga uno menilai konsep ini berpotensi besar menjadi motor penggerak menuju indonesia maju yang berkelanjutan. |
| 11332 | detik | 56 | 0.9998 | video: arah tumbuh bulu mata kebalik, normal atau kelainan?. bulu mata yang mengarah ke atas dan menyentuh bola mata merupakan suatu kelainan dan jika tidak diobati akan berdampak bagi kesehatan mata. kalau kamu punya kondisi ini, segera periksakan k |
| 16557 | detik | 43 | 0.9998 | rapat di dpr, menkes beberkan penanganan klb campak. menkes budi gunadi sadikin membeberkan penanganan kejadian luar biasa klb campak di indonesia saat rapat dengan komisi ix dpr. salah satunya vaksinasi. |
| 10728 | detik | 36 | 0.9998 | sisik ikan disulap jadi kornea buatan untuk terapi mata. spanyol - peneliti mengembangkan kornea buatan dari sisik ikan. inovasi ini berpotensi jadi solusi murah untuk penyakit mata serius. |

### 7.2 Bi-LSTM — Top 5 False Negative Terparah (Aktual: Hoaks, Prediksi: Fakta)
| ID | Portal | Token_Len | Prob_Hoaks | Cuplikan_Teks_(250_kar) |
| --- | --- | --- | --- | --- |
| 23838 | turnbackhoax | 505 | 0.0001 | berita terpopuler akhir pekan, gudang peluru armed di bantar gebang meledak hingga polisi ungkap motif pengasuh aniaya balita berusia 3 tahun. jakarta antara jacx - sejumlah berita unggulan akhir pekan yang menarik untuk disimak, gudang amunisi artil |
| 6537 | komdigi | 28 | 0.0003 | rhoma irama meninggal dunia pada april 2026. penyanyi legendaris dan raja dangdut indonesia raden haji rhoma irama meninggal dunia pada april 2026. |
| 1895 | komdigi | 57 | 0.0003 | modus baru peredaran narkoba dalam tepung dan gorengan. terdapat modus baru peredaran narkoba yang dimasukkan ke dalam tepung dan gorengan. dalam videonya ditampilkan jajaran direktorat reserse narkoba polda metro jaya didampingi kepala bidang kabid |
| 23452 | komdigi | 29 | 0.0004 | pemadaman listrik global selama 9 hari mulai 18 juli 2026. akan terjadinya pemadaman listrik secara global di seluruh dunia mulai 18 juli 2026. |
| 16647 | komdigi | 41 | 0.0005 | rekaman cctv jakarta smartcity deteksi keberadaan simpatisan pki saat demo. keberadaan simpatisan partai komunis indonesia pki yang terekam kamera cctv jakarta smartcity saat demonstrasi penolakan uu cipta kerja di jakarta beberapa waktu lalu. |

### 7.3 IndoBERT-base-p1 — Top 5 False Positive Terparah (Aktual: Fakta, Prediksi: Hoaks)
| ID | Portal | Token_Len | Prob_Hoaks | Cuplikan_Teks_(250_kar) |
| --- | --- | --- | --- | --- |
| 22682 | detik | 62 | 0.9999 | video penampakan baby whip berisi gas tertawa ilegal sitaan bpom. bpom menyatakan n2o dalam baby whip tidak termasuk ke dalam kelompok bahan tambahan pangan, melainkan gas medis. berikut rincian barang bukti yang ditemukan. gas tertawa baby whip bpom |
| 17889 | detik | 35 | 0.9975 | citra satelit ungkap kebakaran tangki minyak di pelabuhan rusia. rusia - citra satelit menunjukkan kebakaran tangki minyak di pelabuhan rusia. serangan drone ukraina disebut berdampak pada ekspor energi negara itu. |
| 19190 | detik | 71 | 0.9826 | minum soda 3 liter sehari, dokter angkat 35 batu ginjal dari tubuh pria ini. para ahli menjelaskan bahwa konsumsi minuman bersoda secara berlebihan dapat meningkatkan risiko batu ginjal. kandungan seperti high fructose corn syrup, kafein, dan asam fo |
| 5081 | antaranews | 124 | 0.9370 | akses bebas ruang udara untuk as, rumor yang tak terbukti. ruang publik kita kembali diuji oleh isu strategis yang bergerak lebih cepat daripada fakta resminya. dalam beberapa hari terakhir, beredar narasi bahwa indonesia telah memberi blanket overfl |
| 12967 | antaranews | 132 | 0.9327 | pendaftaran peserta program beasiswa gojek 2026 telah dibuka. yayasan goto merah putih ygmp telah membuka pendaftaran peserta program beasiswa gojek 2026 sejak 1 april 2026. menurut siaran pers perusahaan yang diterima di jakarta pada jumat, pendafta |

### 7.4 IndoBERT-base-p1 — Top 5 False Negative Terparah (Aktual: Hoaks, Prediksi: Fakta)
| ID | Portal | Token_Len | Prob_Hoaks | Cuplikan_Teks_(250_kar) |
| --- | --- | --- | --- | --- |
| 3467 | turnbackhoax | 190 | 0.0000 | antisipasi serangan, tni jemput pekerja migran indonesia dari malaysia. tni siap jemput tki dari malaysia urus tki pulang dari malaysia, tni siapkan 20 ribu personil siap perang lawan malaysia. pemerintah sedang mempersiapkan penjemputan buruh migran |
| 13707 | turnbackhoax | 158 | 0.0001 | menko pangan zulkifli hasan sebut tugas rakyat hanya bayar pajak dan tidak campuri urusan pemerintah. zulhas menegaskan tugas rakyat hanya satu, yaitu bayar pajak! tidak seharusnya ikut campur urusan pemerintah. kaya kerjanya bener aja pemerintah seb |
| 12473 | turnbackhoax | 101 | 0.0003 | menkeu purbaya diteror, rumahnya kini dijaga provos tni. provos kini jaga kediaman menku purbaya usai di teror jendral agus subiyanto merespon cepat, terkait teror yang di alami keluarga menku purbaya, pasalnya setelah purbaya menjabat menku baru den |
| 1349 | turnbackhoax | 177 | 0.0099 | keponakan luhut pakai dana danantara untuk judi saham. gempar! publik dikejutkan laporan dari rmoi.id yang mengungkap bahwa danantara, lembaga pengelola investasi hasil kumpulan dividen bumn, justru mengalihkan dana triliunan rupiah untuk membeli obl |

---

## 8. Daftar Artefak Visualisasi (300 DPI) & File Output Siap BAB III

- `results/model_comparison_summary.csv` — Tabel ringkasan komparasi 3 model (CV + Hold-Out + Efisiensi)
- `results/final_experiment_report.md` — Laporan lengkap eksperimen ini
- `figures/cm_baseline_lr.png`, `figures/cm_bilstm.png`, `figures/cm_indobert.png` — Confusion matrix per model
- `figures/loss_curve_bilstm.png`, `figures/loss_curve_indobert.png` — Kurva loss masing-masing model neural
- `figures/comparison_confusion_matrices.png` — 3 Confusion matrix sejajar
- `figures/comparison_loss_curves.png` — 2 Kurva training vs validation loss sejajar
- `figures/comparison_metrics_bar.png` — Perbandingan F1-Score Hold-Out Test vs Waktu Inferensi (ms/teks)
