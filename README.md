# Tugas P10B: Deteksi Fraud Transaksi Kartu (MLP from Scratch)

**Mata Kuliah:** MITI.302 Machine Learning (Kelas TI-25)  
**Nama:** Dinda Nurhaliza Siregar  
**NIM:** 251552010017  

---

## 1. Konfigurasi Model (Sesuai Lembar Parameter NIM 251552010017)

| Parameter | Nilai |
| :--- | :--- |
| Arsitektur Hidden Layer | `8` (1 hidden layer, 8 neuron; total jaringan `19 - 8 - 1`) |
| Aktivasi Hidden Layer | `sigmoid` |
| Aktivasi Output | `sigmoid` |
| Loss Function | Weighted Binary Cross-Entropy (BCE) |
| Inisialisasi Bobot | Xavier / Glorot Uniform |
| Learning Rate ($\eta$) | `0.03` |
| Momentum ($\beta$) | `0.7` (pembanding: `0.0`) |
| Mini-batch / Max Epoch | `64` / `100` (early stopping patience `10` pada val loss) |
| Pembagian Data | Stratified 70% latih (7.000), 15% validasi (1.500), 15% uji (1.500), seed `42` |

---

## 2. Cara Menjalankan (Satu Perintah)

Pastikan Python 3.9+ terpasang, lalu instal dependensi dan jalankan program:

```bash
pip install -r requirements.txt && python fraud_mlp.py
```

*(Pastikan berkas `transaksi_fraud.csv` berada di folder root proyek; berkas ini sudah masuk `.gitignore` sehingga tidak ikut ter-commit ke GitHub.)*

Program secara otomatis akan:
1. Menjalankan uji **gradient checking numerik** pada jaringan kecil (`rel_error < 1e-5`).
2. Melakukan praproses (`drop transaction_id`, `log(1 + amount_idr)`, one-hot `merchant_category` & `channel`, dan standardisasi yang hanya di-fit pada data latih).
3. Melatih model dengan momentum ($\beta = 0.7$) dan model pembanding tanpa momentum ($\beta = 0.0$).
4. Memilih ambang keputusan (*threshold*) optimal pada data validasi berdasarkan skor F1 tertinggi, lalu mengevaluasi **satu kali** di data uji.
5. Menyimpan seluruh hasil ke folder `hasil/` (`metrik.json`, `loss_perbandingan.png`, dan `pr_curve.png`).

---

## 3. Hasil Eksperimen

* **Uji Gradient Checking Numerik:** Selisih relatif = `3.817e-10` (**PASS**, jauh di bawah batas `1e-5`).
* **Penanganan Data Tidak Seimbang (5,23% fraud):** Balanced class weight di loss ($w_{\text{pos}} = 9.5628$, $w_{\text{neg}} = 0.5276$).

| Metrik (Data Uji, $N = 1.500$) | Dengan Momentum ($\beta = 0.7$) | Tanpa Momentum ($\beta = 0.0$) |
| :--- | :---: | :---: |
| Epoch Terbaik (Early Stopping) | **9** (berhenti di epoch 19) | 39 (berhenti di epoch 49) |
| Validation Loss Terbaik | `0.2782` | `0.2782` |
| Threshold Optimal (Validasi) | `0.895` | `0.920` |
| Validation F1 | `0.7320` | `0.7297` |
| Confusion Matrix (`TN, FP / FN, TP`) | `TN=1398, FP=24, FN=29, TP=49` | `TN=1398, FP=24, FN=29, TP=49` |
| Test Precision | `0.6712` | `0.6712` |
| Test Recall | `0.6282` | `0.6282` |
| **Test F1-Score** | **`0.6490`** | **`0.6490`** |
| **Test PR-AUC** | **`0.7024`** | **`0.7023`** |

### Grafik Perbandingan Loss & Precision-Recall

![Kurva Loss Latih dan Validasi](hasil/loss_perbandingan.png)

![Kurva Precision-Recall Data Uji](hasil/pr_curve.png)

---

## 4. Analisis

### A. Penanganan Data Tidak Seimbang (*Class Weight*)
Dataset memiliki rasio kelas yang sangat timpang (94,77% sah vs 5,23% fraud). Dipilih metode **balanced class weight** ($w_{\text{pos}} = 9.5628$ untuk kelas fraud dan $w_{\text{neg}} = 0.5276$ untuk kelas sah) pada fungsi loss BCE dibandingkan *oversampling*. Kelebihannya, setiap transaksi fraud mendapat penalti gradien sekitar 18 kali lebih besar tanpa menduplikasi baris data latih, sehingga risiko *overfitting* pada sampel minoritas lebih rendah dan waktu komputasi per epoch tetap ringan. Karena bobot kelas menaikkan skala probabilitas keluaran sigmoid secara keseluruhan, pemilihan *threshold* dilakukan secara terpisah pada data validasi (menghasilkan ambang `0.895` untuk $\beta = 0.7$) agar keseimbangan *precision* dan *recall* optimal sebelum menyentuh data uji.

### B. Pengaruh Momentum ($\beta = 0.7$ vs $\beta = 0.0$)
Dari kurva loss terlihat jelas bahwa momentum memberikan percepatan konvergensi yang sangat signifikan. Model dengan momentum $\beta = 0.7$ mencapai *validation loss* minimum (`0.2782`) hanya pada **epoch ke-9** (dan berhenti di epoch ke-19 karena *early stopping*), sedangkan model tanpa momentum ($\beta = 0.0$) membutuhkan **39 epoch** untuk mencapai titik loss validasi yang sama (lebih dari **4 kali lebih lambat**). Akumulasi kecepatan gradien $v \leftarrow \beta v + g$ memperbesar langkah efektif di arah penurunan yang konsisten sekaligus meredam osilasi mini-batch. Meskipun performa akhir di data uji sama persis (`F1 = 0.6490`, `PR-AUC = 0.7024` vs `0.7023`), efisiensi pelatihan dengan momentum jauh lebih unggul.

### C. Pengaruh Arsitektur (`8` Neuron) dan Aktivasi (`sigmoid`)
Arsitektur satu hidden layer berisi 8 neuron dengan aktivasi sigmoid merupakan model berkapasitas kecil (169 parameter untuk 19 fitur input). Sifat ini membuat proses latih stabil dan tidak mengalami *overfitting* ekstrem — celah antara *train loss* dan *val loss* tetap terkendali hingga titik *early stopping*. Namun, kapasitas 8 neuron sigmoid juga membatasi kemampuan jaringan membentuk batas keputusan non-linear yang kompleks untuk pola fraud yang halus. Selain itu, kurva sigmoid cenderung jenuh (*saturate*) pada nilai ekstrem, yang tercermin dari nilai *recall* uji yang tertahan di `0.6282` dan *PR-AUC* di `0.7024`.

### D. Kesalahan Model yang Paling Sering (Analisis *False Negative*)
Dari 78 transaksi fraud pada data uji, model berhasil mendeteksi 49 kasus (*True Positive*) namun meloloskan **29 kasus sebagai *False Negative*** (FN), dibandingkan 24 *False Positive* (FP). Dalam kasus deteksi fraud, FN adalah kesalahan paling merugikan karena transaksi curang lolos tanpa diblokir.

Analisis terhadap ke-29 transaksi FN menunjukkan pola yang konsisten: model sangat bergantung pada lonjakan nominal transaksi (`amount_idr`) dan rasio belanja (`amount_to_avg_ratio`). Rata-rata nominal transaksi fraud yang berhasil tertangkap (TP) mencapai Rp2,29 juta dengan `amount_to_avg_ratio` sebesar 8,33x, sedangkan rata-rata FN hanya Rp617 ribu dengan rasio 2,55x — jauh lebih mirip profil transaksi sah (rata-rata Rp315 ribu, rasio 1,20x). Beberapa contoh transaksi FN di data uji:

| ID Transaksi | Nominal (Rp) | Jam | Kategori & Channel | Jarak (km) | Rasio Belanja | Sinyal Risiko Lain | Prob. Prediksi |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- | :---: |
| `TX002141` | 432.100 | 01 | `online_gaming` (`online`) | 2,2 | 0,821x | `new_device = 1` | `0.6141` |
| `TX006809` | 1.009.400 | 16 | `fuel` (`online`) | 522,1 | 3,213x | `is_foreign = 1` | `0.8702` |
| `TX006507` | 244.200 | 03 | `electronics` (`pos`) | 9,1 | 0,867x | `txn_count_24h = 9` | `0.2954` |
| `TX003446` | 1.236.800 | 17 | `travel` (`pos`) | 0,9 | 4,070x | - | `0.8662` |

Kasus seperti `TX006809` (probabilitas `0.8702`) dan `TX003446` (`0.8662`) sebenarnya sudah sangat dekat dengan ambang `0.895`, sementara `TX002141` (perangkat baru di jam 1 dini hari) dan `TX006507` (9 transaksi dalam 24 jam dengan nominal kecil) lolos karena model 8 neuron belum cukup tajam menangkap interaksi fitur non-nominal seperti frekuensi tinggi atau perangkat baru saat nominal transaksi tampak normal.
