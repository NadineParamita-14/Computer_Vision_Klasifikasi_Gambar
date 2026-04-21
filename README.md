# Proyek Klasifikasi Gambar: Animals10

> Proyek klasifikasi gambar hewan menggunakan Convolutional Neural Network (CNN) berbasis Transfer Learning dengan MobileNetV2, dibangun menggunakan TensorFlow/Keras.

---

## Identitas

| Field | Detail |
|---|---|
| **Nama** | Nadine Riskia Windi Paramita |
| **Email** | cacc223d6x1497@student.devacademy.id |
| **ID Dicoding** | CACC223D6X1497 |

---

## Dataset

- **Nama Dataset**: Animals10
- **Sumber**: [Kaggle — alessiocorrado99/animals10](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
- **Total Gambar**: ±26.179 gambar
- **Jumlah Kelas**: 10 kelas
- **Catatan**: Dataset asli menggunakan nama folder bahasa Italia. Mapping ke bahasa Inggris dilakukan secara programatik.

### Daftar Kelas

| Nama Folder (Italia) | Label (Inggris) |
|---|---|
| cane | dog |
| cavallo | horse |
| elefante | elephant |
| farfalla | butterfly |
| gallina | chicken |
| gatto | cat |
| mucca | cow |
| pecora | sheep |
| ragno | spider |
| scoiattolo | squirrel |

### Pembagian Dataset

| Split | Proporsi | Jumlah Gambar (±) |
|---|---|---|
| Train | 70% | ±18.325 |
| Validation | 15% | ±3.927 |
| Test | 15% | ±3.927 |

> Pembagian dilakukan menggunakan library `split-folders` dengan stratified split per kelas untuk menjaga proporsi yang seimbang antar split.

---

## Requirements

```
tensorflow==2.19.0
tensorflowjs==4.22.0
numpy==2.0.2
matplotlib==3.10.0
Pillow==11.3.0
scikit-learn==1.6.1
split-folders==0.6.1
seaborn==0.13.2
keras==3.13.2
```

> Versi lengkap dan akurat tersedia di file `requirements.txt` yang di-generate otomatis dari environment Google Colab saat training.

---

## Cara Menjalankan

### Prasyarat

- Akun Google (untuk Google Colab)
- Akun Kaggle (untuk mengunduh dataset)
- GPU aktif di Colab: `Runtime → Change runtime type → T4 GPU`

### Langkah 1 — Persiapan Kaggle API

1. Login ke [kaggle.com](https://www.kaggle.com)
2. Klik foto profil → **Settings**
3. Scroll ke bagian **API** → klik **Create New Token**
4. File `kaggle.json` akan otomatis terunduh ke komputer kamu

### Langkah 2 — Buka Notebook di Google Colab

1. Upload file `Klasifikasi_Gambar_Hewan10.ipynb` ke Google Colab
2. Aktifkan GPU: `Runtime → Change runtime type → T4 GPU`
3. Jalankan sel pertama untuk install dependencies

### Langkah 3 — Upload Kaggle API Key

Saat sel berikut dijalankan, dialog upload akan muncul. Upload file `kaggle.json` kamu:

```python
files.upload()  # Upload kaggle.json di sini
```

Dataset akan otomatis diunduh dan diekstrak ke `/content/animals10/`.

### Langkah 4 — Jalankan Notebook Secara Berurutan

Jalankan semua sel dari atas ke bawah sesuai urutan berikut:

```
1. Import Library
2. Data Loading (download dataset + konfigurasi path)
3. Eksplorasi Data (resolusi, distribusi kelas, sampel gambar)
4. Data Preprocessing (definisi augmentasi)
5. Split Dataset (splitfolders + flow_from_directory)
6. Visualisasi Augmentasi
7. Modelling (bangun model + training 2 tahap)
8. Evaluasi & Visualisasi
9. Konversi Model (SavedModel, TF-Lite, TFJS)
10. Inference
```

---

## Arsitektur Model

Model dibangun menggunakan **Keras Sequential API** dengan **Transfer Learning MobileNetV2**.

```
Model: Animals10_MobileNetV2
─────────────────────────────────────────────────
Layer                    Output Shape
─────────────────────────────────────────────────
MobileNetV2 (base)       (None, 7, 7, 1280)
Conv2D 64 filters        (None, 7, 7, 64)
BatchNormalization        (None, 7, 7, 64)
MaxPooling2D             (None, 3, 3, 64)
Conv2D 128 filters       (None, 3, 3, 128)
BatchNormalization        (None, 3, 3, 128)
MaxPooling2D             (None, 1, 1, 128)
GlobalAveragePooling2D   (None, 128)
Dense 256                (None, 256)
BatchNormalization        (None, 256)
Dropout 0.5              (None, 256)
Dense 10 (softmax)       (None, 10)
─────────────────────────────────────────────────
```

### Strategi Training — 2 Tahap

#### Tahap 1: Melatih Classifier Head
- **Base model**: Seluruh layer MobileNetV2 di-**freeze**
- **Yang dilatih**: Conv2D, MaxPooling, Dense head
- **Learning Rate**: `1e-3`
- **Epochs**: maksimal 20 (dengan EarlyStopping)
- **Tujuan**: Mengajarkan head mengenali fitur hewan tanpa merusak bobot ImageNet

#### Tahap 2: Fine-Tuning
- **Base model**: 20 layer **terakhir** di-unfreeze
- **Learning Rate**: `1e-4` (10× lebih kecil dari tahap 1)
- **Epochs**: maksimal 20 (dengan EarlyStopping)
- **Tujuan**: Fine-tune bobot pretrained secara bertahap tanpa catastrophic forgetting

### Hyperparameter

| Parameter | Nilai |
|---|---|
| Input size | 224 × 224 × 3 |
| Batch size | 32 |
| Optimizer | Adam |
| Loss function | Categorical Crossentropy |
| Pretrained weights | ImageNet |

---

## Data Preprocessing & Augmentasi

Augmentasi **hanya diterapkan pada data training** untuk mencegah data leakage. Validation dan test set hanya dinormalisasi.

| Teknik Augmentasi | Nilai |
|---|---|
| Rescale | 1/255 |
| Rotation range | 20° |
| Width shift | 0.15 |
| Height shift | 0.15 |
| Shear range | 0.10 |
| Zoom range | 0.15 |
| Horizontal flip | True |
| Brightness range | [0.8, 1.2] |
| Fill mode | nearest |

---

## Callbacks yang Digunakan

Digunakan di kedua tahap training:

| Callback | Monitor | Konfigurasi |
|---|---|---|
| `EarlyStopping` | val_loss | patience=5, restore_best_weights=True |
| `ModelCheckpoint` | val_accuracy | save_best_only=True |
| `ReduceLROnPlateau` | val_loss | factor=0.2, patience=3, min_lr=1e-7 |

---

## Hasil Evaluasi

### Target Kriteria

| Metrik | Target | Status |
|---|---|---|
| Test Accuracy | ≥ 95% | ✅ |
| Jumlah Kelas | ≥ 3 | ✅ (10 kelas) |
| Jumlah Gambar | ≥ 10.000 | ✅ (±26.179) |

### Plot Training

Plot akurasi dan loss mencakup **gabungan Tahap 1 dan Tahap 2**, dilengkapi garis vertikal penanda di mana fine-tuning dimulai dan garis horizontal target 95%.

---

## Konversi & Penyimpanan Model

Model disimpan dalam 3 format untuk mendukung berbagai platform:

### 1. SavedModel
Format standar TensorFlow untuk deployment di server atau cloud.
```
saved_model/
├── saved_model.pb
└── variables/
```

### 2. TF-Lite
Format teroptimasi untuk perangkat mobile dan embedded. Menggunakan quantization default untuk memperkecil ukuran model.
```
tflite/
├── model.tflite
└── label.txt
```

### 3. TensorFlow.js (TFJS)
Format untuk menjalankan model di browser menggunakan JavaScript.
```
tfjs_model/
├── model.json
└── group1-shard1of1.bin
```

---

## Inference

Tersedia dua mode inference menggunakan model TF-Lite:

### Mode 1 — Uji Gambar dari Test Set
Mengambil 2 gambar per kelas dari test set (total 20 gambar) dan menampilkan hasil prediksi beserta confidence score. Hasil disimpan ke `/content/inference_result.png`.

### Mode 2 — Upload Gambar Custom
Memungkinkan pengguna mengupload gambar hewan sendiri untuk dideteksi secara langsung. Menampilkan Top-3 prediksi beserta confidence score untuk setiap gambar.

```python
# Contoh penggunaan fungsi predict_tflite
pred_label, confidence, raw_output = predict_tflite(
    image_path='gambar_hewan.jpg',
    tflite_model_path='tflite/model.tflite',
    label_path='tflite/label.txt',
    img_size=(224, 224)
)
print(f'Prediksi: {pred_label} ({confidence:.1f}%)')
```

---

## Library yang Digunakan

| Library | Kegunaan |
|---|---|
| `tensorflow` / `keras` | Framework deep learning utama |
| `tensorflowjs` | Konversi model ke format TFJS |
| `numpy` | Operasi array dan numerik |
| `matplotlib` | Visualisasi plot dan gambar |
| `Pillow (PIL)` | Pemrosesan gambar |
| `scikit-learn` | Confusion matrix, class weight, classification report |
| `split-folders` | Pembagian dataset train/val/test |
| `seaborn` | Visualisasi heatmap confusion matrix |

---

## Catatan Penting

1. **Resolusi tidak seragam**: Dataset asli memiliki resolusi gambar yang bervariasi. Semua gambar di-resize ke `224×224` saat dimasukkan ke generator.
2. **Class imbalance**: Dataset tidak seimbang (dog: ±3.600 vs elephant: ±1.400). Ditangani dengan `compute_class_weight` yang menghasilkan bobot per kelas secara otomatis.
3. **Urutan training penting**: Tahap 1 harus selesai sebelum Tahap 2 dimulai. Jangan jalankan sel fine-tuning sebelum sel training tahap 1 selesai.
4. **Runtime reset**: Jika runtime Colab direset, jalankan ulang semua sel dari awal karena semua variabel dan file di `/content/` akan hilang.
