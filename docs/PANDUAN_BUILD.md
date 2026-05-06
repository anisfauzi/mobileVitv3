# AI Kasir Pintar - Panduan Build Aplikasi

Dokumentasi lengkap langkah kerja membangun aplikasi **AI Smart Cashier** untuk klasifikasi produk kopi menggunakan **MobileNetV3 (PyTorch)** dengan antarmuka **Streamlit**.

---

## Daftar Isi
1. [Gambaran Proyek](#1-gambaran-proyek)
2. [Struktur Folder](#2-struktur-folder)
3. [Persiapan Environment](#3-persiapan-environment)
4. [Instalasi Dependensi](#4-instalasi-dependensi)
5. [Pipeline Pelatihan Model](#5-pipeline-pelatihan-model)
6. [Pengujian Model](#6-pengujian-model)
7. [Menjalankan Aplikasi Streamlit](#7-menjalankan-aplikasi-streamlit)
8. [Daftar File Penting](#8-daftar-file-penting)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Gambaran Proyek

Aplikasi ini adalah **kasir pintar berbasis AI** yang dapat mengenali produk kopi dari kamera atau gambar yang diunggah, lalu menampilkan struk transaksi otomatis.

**Stack Teknologi:**
- **Model:** MobileNetV3 Large (transfer learning)
- **Framework:** PyTorch + Torchvision
- **UI:** Streamlit (kamera live & upload gambar)
- **Akselerasi:** OpenVINO (opsional, untuk Intel Iris Xe / GPU)
- **Image processing:** OpenCV + Pillow

**Kelas Produk (7 kelas):**
```
golda_dolce_late, kapal_api_150g, kapal_api_60g,
milku_coklat, milku_stroberi, top_avocado_22g, top_avocado_renceng
```

---

## 2. Struktur Folder

```
mobilevitv3/
├── data_mentah/              # Foto asli produk (sumber)
├── dataset_resize_512/       # Hasil resize 512x512 + padding
├── dataset_kopi/
│   ├── train/                # 75% data untuk training
│   └── val/                  # 25% data untuk validasi
├── data_tebakan/             # Foto untuk testing
├── docs/                     # Dokumentasi
├── venv/                     # Virtual environment Python
├── class_names.txt           # Daftar nama kelas produk
├── model_kopi_v1.pth         # Bobot model hasil training
├── resize.py                 # Script resize + padding
├── split_data.py             # Script split train/val
├── train.py                  # Script training model
├── test_kopi.py              # Script test prediksi via CLI
├── test_speed.py             # Benchmark kecepatan OpenVINO
├── cek_gpu.py                # Cek hardware (CPU/GPU)
├── app.py                    # UI Streamlit (versi sederhana)
└── app_kasir.py              # UI Streamlit (versi kasir lengkap)
```

---

## 3. Persiapan Environment

### a. Buat Virtual Environment Python
```powershell
python -m venv venv
```

### b. Aktifkan Virtual Environment
- **Windows (PowerShell):**
  ```powershell
  venv\Scripts\activate
  ```
- **Mac/Linux:**
  ```bash
  source venv/bin/activate
  ```

### c. Update pip
```powershell
python -m pip install --upgrade pip
```

---

## 4. Instalasi Dependensi

### a. PyTorch (CPU version)
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### b. OpenVINO (akselerasi Intel)
```powershell
pip install openvino openvino-dev
```

### c. OpenCV
```powershell
pip install opencv-python
```

> **Catatan konflik NumPy:** Jika terjadi konflik versi numpy antar library, install bersamaan:
> ```powershell
> pip install "numpy<2.0.0" "opencv-python<4.11" openvino
> ```

### d. Streamlit & Pillow (untuk UI)
```powershell
pip install streamlit torch torchvision pillow
```

### e. Cek Hardware (opsional)
```powershell
python cek_gpu.py
```
Akan menampilkan apakah GPU Intel terdeteksi untuk OpenVINO.

---

## 5. Pipeline Pelatihan Model

### Langkah 1 - Resize Foto Mentah
Mengubah semua gambar di `data_mentah/` menjadi 512x512 dengan padding (agar tidak gepeng).

```powershell
python resize.py
```
**Output:** `dataset_resize_512/`

### Langkah 2 - Split Train & Validasi
Membagi dataset 75% training dan 25% validasi.

```powershell
python split_data.py
```
**Output:** `dataset_kopi/train/` & `dataset_kopi/val/`

### Langkah 3 - Training Model
Menggunakan transfer learning dari **MobileNetV3 Large** pre-trained.

```powershell
python train.py
```

**Konfigurasi default (`train.py`):**
| Parameter | Nilai |
|-----------|-------|
| Batch size | 8 |
| Epochs | 15 |
| Learning rate | 0.00001 |
| Image size | 448x448 |
| Device | CPU |
| Augmentasi | Horizontal flip, rotation 10°, color jitter |

**Output:** `model_kopi_v1.pth`

### Langkah 4 - Test Cepat via CLI
```powershell
python test_kopi.py
```
Akan menjalankan prediksi pada beberapa foto di `data_tebakan/`.

---

## 6. Pengujian Model

### Test prediksi lewat terminal
```powershell
python test_kopi.py
```

### Benchmark kecepatan inferensi (OpenVINO)
```powershell
python test_speed.py
```
Menampilkan rata-rata waktu inferensi per gambar dan FPS pada GPU.

---

## 7. Menjalankan Aplikasi Streamlit

### a. Versi Sederhana (`app.py`)
- Membaca kelas dari `class_names.txt`
- Mendukung kamera live & upload gambar
- Menampilkan hasil prediksi + simulasi struk

```powershell
streamlit run app.py
```

### b. Versi Kasir Lengkap (`app_kasir.py`)
- Layout 2 kolom (kamera + struk)
- Threshold confidence > 70% baru masuk struk
- Tabel harga dengan tombol "Cetak Struk"

```powershell
streamlit run app_kasir.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

---

## 8. Daftar File Penting

| File | Fungsi |
|------|--------|
| `resize.py` | Resize gambar + padding ke 512x512 |
| `split_data.py` | Split dataset ke train/val (75/25) |
| `train.py` | Training MobileNetV3 Large |
| `test_kopi.py` | Prediksi CLI untuk testing |
| `test_speed.py` | Benchmark OpenVINO |
| `cek_gpu.py` | Cek device (CPU/GPU) |
| `app.py` | UI Streamlit dasar |
| `app_kasir.py` | UI Streamlit kasir lengkap |
| `class_names.txt` | Urutan label kelas (penting untuk konsistensi) |
| `model_kopi_v1.pth` | Bobot model hasil training |

---

## 9. Troubleshooting

### Konflik versi NumPy
```powershell
pip install "numpy<2.0.0" "opencv-python<4.11" openvino
```

### File `model_kopi_v1.pth` tidak ditemukan
Pastikan langkah training (`python train.py`) sudah selesai dan file `.pth` ada di root proyek.

### File `class_names.txt` tidak ditemukan
File ini harus ada di folder yang sama dengan `app.py`. Urutan kelas harus **sama persis** dengan urutan saat training (lihat output `class_to_idx` di `train.py`).

### Akurasi rendah / prediksi salah
- Cek apakah ukuran input transform di app sama dengan training (training: 448, app `app.py`: 512, app `app_kasir.py`/`test_kopi.py`: 224 — **samakan**!)
- Tambah jumlah data per kelas
- Naikkan epoch atau learning rate

### GPU Intel tidak terdeteksi
Update driver Intel Graphics terbaru dari situs resmi Intel, lalu jalankan ulang `python cek_gpu.py`.

---

## Alur Kerja Singkat (Quick Workflow)

```
1. Aktifkan venv          -> venv\Scripts\activate
2. Resize foto            -> python resize.py
3. Split data             -> python split_data.py
4. Training model         -> python train.py
5. Test CLI               -> python test_kopi.py
6. Jalankan UI            -> streamlit run app_kasir.py
```

---

**Selamat membangun!**
