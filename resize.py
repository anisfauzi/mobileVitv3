import cv2
import numpy as np
import os

def resize_with_padding(image, target_size=512):
    """Mengubah gambar menjadi kotak dengan padding agar tidak gepeng."""
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Membuat background putih (255, 255, 255)
    canvas = np.full((target_size, target_size, 3), 255, dtype=np.uint8)
    
    # Menaruh gambar di tengah
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas

def process_dataset(input_root, output_root, target_size=512):
    if not os.path.exists(output_root):
        os.makedirs(output_root)

    count_new = 0
    count_skip = 0

    for subdir, dirs, files in os.walk(input_root):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                input_path = os.path.join(subdir, file)
                
                # Tentukan lokasi tujuan
                relative_path = os.path.relpath(subdir, input_root)
                save_dir = os.path.join(output_root, relative_path)
                save_path = os.path.join(save_dir, file)

                # --- LOGIKA PENGECEKAN CERDAS ---
                should_process = True
                
                if os.path.exists(save_path):
                    # Cek apakah ukurannya sudah benar 512x512
                    temp_img = cv2.imread(save_path)
                    if temp_img is not None and temp_img.shape[0] == target_size and temp_img.shape[1] == target_size:
                        should_process = False # Sudah benar, jangan diproses lagi
                
                if not should_process:
                    count_skip += 1
                    continue
                # -------------------------------

                # Proses hanya jika file baru atau ukuran salah
                if not os.path.exists(save_dir): os.makedirs(save_dir)
                
                img = cv2.imread(input_path)
                if img is not None:
                    # Gunakan fungsi resize_with_padding yang tadi
                    final_img = resize_with_padding(img, target_size)
                    cv2.imwrite(save_path, final_img)
                    count_new += 1
                    print(f"✅ PROSES BARU: {file}")

    print(f"\n--- RINGKASAN ---")
    print(f"File Baru Diproses: {count_new}")
    print(f"File Lama Dilewati: {count_skip}")

# Jalankan
process_dataset('data_mentah', 'dataset_resize_512')