import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import time

# --- SETUP HALAMAN ---
st.set_page_config(page_title="AI Kasir", layout="wide")

# --- 1. LOAD MODEL ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_class_names(file_path='class_names.txt'):
    with open(file_path, 'r') as f:
        return [line.strip() for line in f.readlines() if line.strip()]

class_names = get_class_names()

@st.cache_resource
def load_my_model():
    # Sesuaikan dengan arsitektur saat training
    model = models.mobilenet_v3_large()
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, len(class_names))

    # Load bobot (pastikan file .pth ada di folder yang sama)
    try:
        model.load_state_dict(torch.load('model_kopi_v1.pth', map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        return model
    except FileNotFoundError:
        st.error("File 'model_kopi_v1.pth' tidak ditemukan! Pastikan file ada di folder yang sama.")
        return None
    except Exception as e:
        st.error(f"Gagal load model: {type(e).__name__}: {e}")
        return None

model = load_my_model()

# --- 2. PREPROCESSING ---
transform = transforms.Compose([
    transforms.Resize((224, 224)), # MobileNet standar pakai 224
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- 3. UI INTERFACE ---
st.title("☕ AI Smart Cashier")
st.write(f"Running on: **{DEVICE}**")

col1, col2 = st.columns([2, 1])

label_detected = None
confidence = 0

with col1:
    st.subheader("📷 Scan Produk")
    img_file = st.camera_input("Arahkan kopi ke kamera")

    if img_file and model:
        # Proses Gambar
        image = Image.open(img_file).convert('RGB')
        img_t = transform(image).unsqueeze(0).to(DEVICE)
        
        # Prediksi
        with torch.no_grad():
            start_time = time.time()
            outputs = model(img_t)
            inference_time = time.time() - start_time
            
            prob = torch.nn.functional.softmax(outputs, dim=1)[0] * 100
            conf, pred = torch.max(prob, 0)
            
        label_detected = class_names[pred.item()]
        confidence = conf.item()

        # Tampilkan Hasil Scan
        st.metric(label="Produk Terdeteksi", value=label_detected)
        st.progress(confidence / 100)
        st.write(f"Confidence: {confidence:.2f}% | Speed: {inference_time:.3f}s")

with col2:
    st.subheader("🧾 Ringkasan Struk")
    if img_file and confidence > 70: # Hanya masuk struk jika yakin > 70%
        # Daftar Harga Sederhana
        daftar_harga = {
            'golda_dolce_late': 5000,
            'kapal_api_150g': 15500,
            'kapal_api_60g': 6500,
            'milku_coklat': 6000,
            'milku_stroberi': 6000,
            'top_avocado_22g': 2500,
            'top_avocado_renceng': 22000
        }
        
        harga_satuan = daftar_harga.get(label_detected, 0)
        
        st.markdown(f"""
        | Item | Harga |
        | :--- | :--- |
        | **{label_detected}** | Rp {harga_satuan:,} |
        | | |
        | **Total** | **Rp {harga_satuan:,}** |
        """)
        
        if st.button("Cetak Struk"):
            st.balloons()
            st.success("Transaksi Berhasil Disimpan!")
    else:
        st.info("Belum ada produk terdeteksi yang valid.")