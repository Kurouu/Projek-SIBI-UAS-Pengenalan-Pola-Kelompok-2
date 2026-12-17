import os
import time
import numpy as np
import tensorflow as tf
import tf2onnx
import onnxruntime as ort
from keras.models import load_model

# 1. Muat model utama Keras (.h5) yang sudah dilatih
path_keras = os.path.join("models", "lstm_sibi.h5")
path_onnx = os.path.join("models", "lstm_sibi.onnx")
model_keras = load_model(path_keras)

# 2. Konversi model Keras menjadi file ringan ONNX (.onnx)
spec_input = [tf.TensorSpec(shape=(None, 30, 63), dtype=tf.float32, name="input")]

@tf.function(input_signature=spec_input)
def fungsi_model(x):
    return model_keras(x, training=False)

tf2onnx.convert.from_function(
    fungsi_model,
    input_signature=spec_input,
    opset=13,
    output_path=path_onnx
)

ukuran_onnx = os.path.getsize(path_onnx) / (1024 * 1024)
print(f"\nBerhasil! File ONNX tersimpan di: {path_onnx} (Ukuran: {ukuran_onnx:.2f} MB)")

# 3. Cek kesesuaian tebakan sebelum (Keras) dan sesudah (ONNX) ekspor
sesi_onnx = ort.InferenceSession(path_onnx, providers=["CPUExecutionProvider"])
data_uji_acak = np.random.randn(20, 30, 63).astype(np.float32)

pred_keras = np.argmax(model_keras(data_uji_acak, training=False).numpy(), axis=1)
pred_onnx = np.argmax(sesi_onnx.run(None, {"input": data_uji_acak})[0], axis=1)
kesesuaian = np.mean(pred_keras == pred_onnx) * 100
print(f"Kesesuaian prediksi Keras vs ONNX : {kesesuaian:.2f}% (Target proposal: 100%)")

# 4. Ukur kecepatan model ONNX (500 kali setelah 30x pemanasan)
satu_sampel = np.zeros((1, 30, 63), dtype=np.float32)
for _ in range(30):
    _ = sesi_onnx.run(None, {"input": satu_sampel})

waktu_ms = []
for _ in range(500):
    t0 = time.perf_counter()
    _ = sesi_onnx.run(None, {"input": satu_sampel})
    waktu_ms.append((time.perf_counter() - t0) * 1000.0)

print("\n==================================================")
print("KECEPATAN MODEL ONNX (500x PENGULANGAN)")
print("==================================================")
print(f"Latensi Median (p50) : {np.percentile(waktu_ms, 50):.2f} ms")
print(f"Latensi p95          : {np.percentile(waktu_ms, 95):.2f} ms (Target: <= 50.00 ms)")