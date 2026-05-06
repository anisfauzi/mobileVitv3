import openvino as ov

core = ov.Core()
devices = core.available_devices

print("--- Laporan Hardware via OpenVINO ---")
for device in devices:
    device_name = core.get_property(device, "FULL_DEVICE_NAME")
    print(f"✅ Perangkat ditemukan: {device} ({device_name})")

if "GPU" in devices:
    print("\nMANTAP! GPU Intel Iris Xe Anda siap digunakan untuk akselerasi.")
else:
    print("\nWaduh, hanya CPU yang terlihat. Pastikan driver GPU Intel Anda sudah update.")