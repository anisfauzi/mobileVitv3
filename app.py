import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# --- 1. DEFINISIKAN DEVICE (Tambahkan ini!) ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. FUNGSI UNTUK MEMBACA FILE TXT ---
def get_class_names(file_path):
    with open(file_path, 'r') as f:
        # Membaca tiap baris dan menghapus spasi/enter yang tidak perlu
        names = [line.strip() for line in f.readlines()]
    return names

# --- 3. LOAD DAFTAR NAMA DULU ---
# Pastikan file 'class_names.txt' ada di folder yang sama dengan app.py
try:
    class_names = get_class_names('class_names.txt')
except FileNotFoundError:
    st.error("File 'class_names.txt' tidak ditemukan!")
    class_names = []

def load_model():
    model = models.mobilenet_v3_large()
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, len(class_names))
    
    # Masukkan file bobot (.pth) Anda
    model.load_state_dict(torch.load('model_kopi_v1.pth', map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# --- PREPROCESSING ---
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- TAMPILAN INTERFACE ---
st.title("☕ AI Kasir Pintar")
st.write("Upload foto produk kopi untuk scan otomatis")

# uploaded_file = st.file_uploader("Pilih gambar kopi...", type=["jpg", "jpeg", "png"])
st.sidebar.header("Pengaturan Scan")
opsi_input = st.sidebar.radio("Pilih Metode Input:", ("Kamera Live", "Upload Gambar"))

img_file = None

if opsi_input == "Kamera Live":
    uploaded_file = st.camera_input("Arahkan kopi ke kamera")
else:
    uploaded_file = st.file_uploader("Pilih file gambar kopi...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Tampilkan Gambar
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Foto yang diupload', use_container_width=True)
    
    # Tombol Prediksi
    if st.button('Mulai Scan'):
        with st.spinner('Menganalisis...'):
            img_t = transform(image).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = model(img_t)
                prob = torch.nn.functional.softmax(outputs, dim=1)[0] * 100
                conf, pred = torch.max(prob, 0)
                
            # Hasil
            st.success(f"### Hasil: {class_names[pred.item()]}")
            st.write(f"**Tingkat Keyakinan:** {conf.item():.2f}%")
            
            # Simulasi Struk
            st.divider()
            st.subheader("Simulasi Struk")
            harga = 15000 if "150g" in class_names[pred.item()] else 5000
            st.text(f"Item: {class_names[pred.item()]}")
            st.text(f"Total Bayar: Rp {harga}")