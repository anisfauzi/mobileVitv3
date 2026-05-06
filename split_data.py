import os
import shutil
import random
import math

def split_dataset(source_root, train_dir, val_dir, train_ratio=0.75):
    # Buat folder tujuan jika belum ada
    if not os.path.exists(train_dir): os.makedirs(train_dir)
    if not os.path.exists(val_dir): os.makedirs(val_dir)

    # List semua sub-folder (kategori produk)
    categories = [d for d in os.listdir(source_root) if os.path.isdir(os.path.join(source_root, d))]

    print(f"--- Memulai Pembagian Data (Rasio Latih: {train_ratio*100}%) ---")

    for cat in categories:
        cat_path = os.path.join(source_root, cat)
        files = [f for f in os.listdir(cat_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Acak urutan file
        random.shuffle(files)

        # Hitung jumlah untuk tiap bagian
        total_files = len(files)
        train_count = math.floor(total_files * train_ratio)
        val_count = total_files - train_count

        # Buat sub-folder di tujuan
        os.makedirs(os.path.join(train_dir, cat), exist_ok=True)
        os.makedirs(os.path.join(val_dir, cat), exist_ok=True)

        # Proses pemindahan (copy) agar data original di 'dataset_siap' tetap ada
        for i, file_name in enumerate(files):
            src_file = os.path.join(cat_path, file_name)
            if i < train_count:
                dst_file = os.path.join(train_dir, cat, file_name)
            else:
                dst_file = os.path.join(val_dir, cat, file_name)
            
            shutil.copy2(src_file, dst_file)

        print(f"📁 Produk: {cat:<20} | Total: {total_files:>3} | Latih: {train_count:>3} | Val: {val_count:>3}")

    print("\n✅ Pembagian selesai! Data siap digunakan untuk training.")

# --- KONFIGURASI ---
SOURCE = 'dataset_resize_512'     # Folder hasil resize tadi
TRAIN_TARGET = 'dataset_kopi/train'
VAL_TARGET = 'dataset_kopi/val'
RATIO = 0.75                # 75% Latih, 25% Validasi

# Jalankan
split_dataset(SOURCE, TRAIN_TARGET, VAL_TARGET, RATIO)