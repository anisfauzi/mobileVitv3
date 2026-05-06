# AI Kasir Pintar - Coffee Product Classifier

Aplikasi kasir pintar berbasis AI untuk mengklasifikasi produk kopi secara otomatis melalui kamera atau upload gambar. Dibangun dengan **MobileNetV3 Large (PyTorch)** dan antarmuka **Streamlit**.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Fitur Utama

- Klasifikasi 7 produk kopi secara real-time
- Input via kamera live atau upload gambar
- Tampilan struk transaksi otomatis dengan threshold confidence
- Dukungan akselerasi Intel GPU via OpenVINO
- Pipeline lengkap: resize -> split -> train -> deploy

---

## Stack Teknologi

| Komponen | Teknologi |
|----------|-----------|
| Model | MobileNetV3 Large (transfer learning) |
| Framework | PyTorch + Torchvision |
| UI | Streamlit |
| Akselerasi | OpenVINO (opsional) |
| Image Processing | OpenCV + Pillow |

---

## Kelas Produk

Model dilatih untuk mengenali 7 kelas produk:

```
golda_dolce_late
kapal_api_150g
kapal_api_60g
milku_coklat
milku_stroberi
top_avocado_22g
top_avocado_renceng
```

---

## Persiapan

### 1. Clone Repository
```bash
git clone https://github.com/USERNAME/REPO_NAME.git
cd REPO_NAME
```

### 2. Buat Virtual Environment
```bash
python -m venv venv
```

Aktifkan:
- **Windows (PowerShell):** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 3. Update pip
```bash
python -m pip install --upgrade pip
```

### 4. Install Dependensi
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install openvino openvino-dev opencv-python streamlit pillow
```

> **Jika konflik NumPy:**
> ```bash
> pip install "numpy<2.0.0" "opencv-python<4.11" openvino
> ```

### 5. Cek Hardware (opsional)
```bash
python cek_gpu.py
```

---

## Penggunaan

### Training Model dari Awal

Siapkan foto produk di folder `data_mentah/<nama_produk>/` lalu jalankan:

```bash
# 1. Resize semua gambar ke 512x512 dengan padding
python resize.py

# 2. Split dataset 75% train / 25% validation
python split_data.py

# 3. Training MobileNetV3 Large
python train.py

# 4. Test prediksi via CLI
python test_kopi.py
```

Output: `model_kopi_v1.pth`

### Menjalankan Aplikasi

**Versi sederhana:**
```bash
streamlit run app.py
```

**Versi kasir lengkap (rekomendasi):**
```bash
streamlit run app_kasir.py
```

Aplikasi terbuka otomatis di `http://localhost:8501`.

---

## Struktur Proyek

```
mobilevitv3/
├── data_mentah/              # Foto asli produk (sumber)
├── dataset_resize_512/       # Hasil resize 512x512 + padding
├── dataset_kopi/
│   ├── train/                # Data training (75%)
│   └── val/                  # Data validasi (25%)
├── data_tebakan/             # Foto untuk testing
├── docs/                     # Dokumentasi lengkap
│   └── PANDUAN_BUILD.md
├── class_names.txt           # Daftar kelas produk
├── model_kopi_v1.pth         # Bobot model hasil training
├── resize.py                 # Resize + padding gambar
├── split_data.py             # Split train/validation
├── train.py                  # Script training
├── test_kopi.py              # Test prediksi CLI
├── test_speed.py             # Benchmark OpenVINO
├── cek_gpu.py                # Cek device CPU/GPU
├── app.py                    # UI Streamlit dasar
├── app_kasir.py              # UI Streamlit kasir lengkap
├── requirements.txt          # Daftar dependensi
└── README.md
```

---

## Konfigurasi Training

Default di `train.py`:

| Parameter | Nilai |
|-----------|-------|
| Batch size | 8 |
| Epochs | 15 |
| Learning rate | 0.00001 |
| Image size | 448x448 |
| Device | CPU |
| Optimizer | Adam |
| Loss | CrossEntropyLoss |
| Augmentasi | RandomHorizontalFlip, RandomRotation(10), ColorJitter |

---

## Benchmark

Jalankan benchmark kecepatan inferensi pada Intel GPU:

```bash
python test_speed.py
```

Menampilkan rata-rata waktu inferensi per gambar (ms) dan FPS.

---

## Dokumentasi Lengkap

Untuk panduan build & troubleshooting detail, lihat:
[docs/PANDUAN_BUILD.md](docs/PANDUAN_BUILD.md)

---

## Catatan Penting

- Urutan kelas pada `class_names.txt` **harus sama persis** dengan urutan saat training (lihat output `class_to_idx`).
- Pastikan ukuran transform di aplikasi (`app.py`, `app_kasir.py`) konsisten dengan resolusi training agar akurasi maksimal.
- File model (`*.pth`) dan dataset besar di-ignore oleh git. Lihat `.gitignore`.

---

## Roadmap

- [ ] Konversi model ke format ONNX / OpenVINO IR
- [ ] Multi-item detection dalam satu frame
- [ ] Database produk & history transaksi (SQLite)
- [ ] Export struk ke PDF
- [ ] Deploy ke Docker / cloud

---

## Kontribusi

Kontribusi terbuka. Silakan fork, buat branch fitur, lalu kirim Pull Request.

```bash
git checkout -b fitur-baru
git commit -m "Tambah fitur X"
git push origin fitur-baru
```

---

## Lisensi

MIT License - bebas digunakan untuk pembelajaran dan komersial.

---

## Kontak

Pertanyaan atau saran? Buka [Issue](../../issues) di repository ini.
