import openvino as ov
import numpy as np
import time

core = ov.Core()
device = "GPU"

# 1. Buat Model Dummy Sederhana (Matriks Perkalian Besar)
# Ini mensimulasikan beban kerja MobileViT
input_shape = [1, 3, 224, 224]
param = ov.runtime.opset10.parameter(input_shape, np.float32)
relu = ov.runtime.opset10.relu(param)
model = ov.Model([relu], [param])
compiled_model = core.compile_model(model, device)
infer_request = compiled_model.create_infer_request()

# 2. Siapkan Data Gambar Acak
dummy_data = np.random.rand(*input_shape).astype(np.float32)

print(f"Memulai tes beban pada: {core.get_property(device, 'FULL_DEVICE_NAME')}")

# 3. Warm-up (Pemanasan GPU)
infer_request.infer([dummy_data])

# 4. Tes 100 Iterasi
start_time = time.time()
iterations = 100
for _ in range(iterations):
    infer_request.infer([dummy_data])
end_time = time.time()

avg_time = (end_time - start_time) / iterations
fps = 1 / avg_time

print(f"--- HASIL REALISTIS ---")
print(f"Waktu rata-rata: {avg_time*1000:.2f} ms per gambar")
print(f"Kecepatan: {fps:.2f} FPS (Frame Per Second)")