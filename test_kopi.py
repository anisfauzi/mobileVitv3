import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

# 1. Setup yang sama dengan saat training
class_names = ['golda_dolce_late', 'kapal_api_150g', 'kapal_api_60g', 'milku_coklat', 'milku_stroberi', 'top_avocado_22g', 'top_avocado_renceng'] # SESUAIKAN URUTANNYA
device = torch.device("cpu")

# 2. Load Arsitektur Model
model = models.mobilenet_v3_large()
num_ftrs = model.classifier[3].in_features
model.classifier[3] = nn.Linear(num_ftrs, len(class_names))

# 3. Masukkan "Otak" hasil training tadi
model.load_state_dict(torch.load('model_kopi_v1.pth', map_location=torch.device('cpu')))
model.eval()

# 4. Fungsi Prediksi
def prediksi_kopi(image_path):
    img = Image.open(image_path).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_t = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_t)
        _, predicted = torch.max(outputs, 1)
        prob = torch.nn.functional.softmax(outputs, dim=1)[0] * 100
        
    hasil = class_names[predicted[0]]
    persentase = prob[predicted[0]].item()
    print(f"Hasil: {hasil} (Yakin: {persentase:.2f}%)")

# Coba tes dengan foto baru!
prediksi_kopi('data_tebakan\IMG_20260426_225325.jpg')
prediksi_kopi('data_tebakan\IMG_20260426_225345.jpg')
prediksi_kopi('data_tebakan\IMG_20260426_225359.jpg')
print('\n')
prediksi_kopi('data_tebakan\IMG_20260428_071607.jpg')
prediksi_kopi('data_tebakan\IMG_20260428_071617.jpg')
prediksi_kopi('data_tebakan\IMG_20260428_071629.jpg')
print("\n")
prediksi_kopi('data_tebakan\IMG_20260428_092031.jpg')
prediksi_kopi('data_tebakan\IMG_20260428_092040.jpg')
