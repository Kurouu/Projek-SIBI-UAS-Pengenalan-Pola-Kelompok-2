import os
import time
from collections import deque, Counter
import cv2
import h5py
import mediapipe as mp
import numpy as np

from preprocess import normalisasi_satu_frame


def muat_bobot_h5(path_h5):
    daftar_bobot = []
    with h5py.File(path_h5, "r") as f:
        grup_utama = f["model_weights"]
        nama_layer = grup_utama.attrs["layer_names"]
        for nama in nama_layer:
            if isinstance(nama, bytes):
                nama = nama.decode("utf-8")
            bobot = {}

            def kumpulkan(subnama, obj):
                if isinstance(obj, h5py.Dataset):
                    kunci = subnama.split("/")[-1].replace(":0", "")
                    bobot[kunci] = np.array(obj, dtype=np.float32)

            grup_utama[nama].visititems(kumpulkan)
            if "kernel" in bobot:
                daftar_bobot.append(bobot)
    return daftar_bobot[0], daftar_bobot[1], daftar_bobot[2]


def jalankan_lapisan_lstm(urutan_input, bobot, kembalikan_urutan=False):
    W = bobot["kernel"]
    U = bobot["recurrent_kernel"]
    b = bobot["bias"]
    unit = U.shape[0]

    X_proj = urutan_input @ W + b
    h = np.zeros(unit, dtype=np.float32)
    c = np.zeros(unit, dtype=np.float32)
    hasil_urutan = []

    for t in range(urutan_input.shape[0]):
        z = X_proj[t] + h @ U
        z_i, z_f, z_c, z_o = np.split(z, 4)

        gerbang = 1.0 / (1.0 + np.exp(-np.clip(np.concatenate([z_i, z_f, z_o]), -50.0, 50.0)))
        i, f, o = np.split(gerbang, 3)
        c = f * c + i * np.tanh(z_c)
        h = o * np.tanh(c)

        if kembalikan_urutan:
            hasil_urutan.append(h.copy())

    return np.array(hasil_urutan, dtype=np.float32) if kembalikan_urutan else h


# 1. Muat bobot model LSTM dan label kelas (tanpa TensorFlow)
lstm1, lstm2, dense = muat_bobot_h5("models/lstm_sibi.h5")
label_classes = np.load("models/label_classes.npy")


def prediksi_sibi(seq_30x63):
    out1 = jalankan_lapisan_lstm(seq_30x63, lstm1, kembalikan_urutan=True)
    out2 = jalankan_lapisan_lstm(out1, lstm2, kembalikan_urutan=False)
    logits = out2 @ dense["kernel"] + dense["bias"]
    exp_l = np.exp(logits - np.max(logits))
    return exp_l / np.sum(exp_l)


# Pemanasan (warmup)
dummy_input = np.zeros((30, 63), dtype=np.float32)
for _ in range(10):
    _ = prediksi_sibi(dummy_input)

# 2. Inisialisasi MediaPipe Hands mode ringan
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    model_complexity=0,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

buffer_frame = deque(maxlen=30)
riwayat_prediksi = deque(maxlen=5)
ambang_keyakinan = 0.60

# Variabel pembentuk kata (anti-dobel)
teks_kata = ""
huruf_kandidat = None
hitungan_tahan = 0
TARGET_TAHAN = 15
huruf_terkunci = None
frame_tanpa_tangan = 0
BATAS_RESET_TANGAN = 8  # Harus turunkan tangan ~0.5 detik untuk mengulang huruf yang sama

latensi_mp_ms = []
latensi_lstm_ms = []
latensi_inf_ms = []
latensi_total_ms = []
jumlah_frame_total = 0

cap = cv2.VideoCapture(0)
print("\n--- UJI WEBCAM PENGENALAN KATA SIBI ---")
print("1. Tahan pose huruf hingga bilah hijau penuh dan muncul status [Terkunci].")
print("2. Langsung ganti ke pose huruf berikutnya (atau turunkan tangan 0.5 detik jika ingin huruf kembar).")
print("3. Kontrol Keyboard: [Spasi] Spasi | [Backspace] Hapus 1 huruf | [C] Reset kata | [Q] Keluar\n")

while cap.isOpened():
    waktu_mulai_total = time.perf_counter()

    ret, frame = cap.read()
    if not ret:
        break

    # Tahap A: Ekstraksi fitur 21 titik tangan (MediaPipe)
    waktu_mulai_mp = time.perf_counter()
    frame = cv2.flip(frame, 1)
    tinggi_frame, lebar_frame, _ = frame.shape

    frame_kecil = cv2.resize(frame, (256, 192))
    rgb_frame = cv2.cvtColor(frame_kecil, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False
    results = hands.process(rgb_frame)

    tangan_terdeteksi = False
    hand_landmarks = None
    if results.multi_hand_landmarks:
        tangan_terdeteksi = True
        hand_landmarks = results.multi_hand_landmarks[0]
        keypoints = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
    else:
        keypoints = np.zeros(63)

    frame_norm = normalisasi_satu_frame(keypoints)
    buffer_frame.append(frame_norm)
    waktu_selesai_mp = time.perf_counter()

    # Tahap B: Inferensi klasifikasi urutan 30 frame (LSTM)
    waktu_mulai_lstm = time.perf_counter()
    teks_hasil = "Menunggu tangan..."
    warna_teks = (0, 255, 255)
    progres_kunci = 0.0

    if tangan_terdeteksi:
        frame_tanpa_tangan = 0
        if len(buffer_frame) == 30:
            input_seq = np.array(buffer_frame, dtype=np.float32)
            probabilitas = prediksi_sibi(input_seq)

            idx_tertinggi = int(np.argmax(probabilitas))
            skor_yakin = float(probabilitas[idx_tertinggi])

            if skor_yakin >= ambang_keyakinan:
                riwayat_prediksi.append(label_classes[idx_tertinggi])
                huruf_stabil = str(Counter(riwayat_prediksi).most_common(1)[0][0])

                # Jika huruf ini sudah masuk ke kata, kunci agar tidak tercetak dobel
                if huruf_stabil == huruf_terkunci:
                    teks_hasil = f"Huruf: {huruf_stabil} [Terkunci]"
                    warna_teks = (255, 220, 0)
                    progres_kunci = 1.0
                    hitungan_tahan = 0
                else:
                    teks_hasil = f"Huruf: {huruf_stabil} ({skor_yakin * 100:.1f}%)"
                    warna_teks = (0, 255, 0)

                    if huruf_stabil == huruf_kandidat:
                        hitungan_tahan += 1
                    else:
                        huruf_kandidat = huruf_stabil
                        hitungan_tahan = 1

                    progres_kunci = min(hitungan_tahan / TARGET_TAHAN, 1.0)

                    if hitungan_tahan >= TARGET_TAHAN:
                        teks_kata += huruf_stabil
                        huruf_terkunci = huruf_stabil
                        hitungan_tahan = 0
                        progres_kunci = 1.0
            else:
                teks_hasil = "Gerakan kurang jelas..."
                warna_teks = (0, 165, 255)
                hitungan_tahan = 0
    else:
        frame_tanpa_tangan += 1
        riwayat_prediksi.clear()
        huruf_kandidat = None
        hitungan_tahan = 0
        # Baru buka kunci jika tangan benar-benar diturunkan selama beberapa frame (anti-kedip)
        if frame_tanpa_tangan >= BATAS_RESET_TANGAN:
            huruf_terkunci = None

    waktu_selesai_lstm = time.perf_counter()

    # Tahap C: Gambar kerangka tangan & tampilan layar (rendering UI)
    if hand_landmarks is not None:
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    durasi_mp_ms = (waktu_selesai_mp - waktu_mulai_mp) * 1000.0
    durasi_lstm_ms = (waktu_selesai_lstm - waktu_mulai_lstm) * 1000.0
    durasi_inf_ms = durasi_mp_ms + durasi_lstm_ms
    durasi_total_ms = (time.perf_counter() - waktu_mulai_total) * 1000.0

    jumlah_frame_total += 1
    if jumlah_frame_total > 30:
        latensi_mp_ms.append(durasi_mp_ms)
        latensi_lstm_ms.append(durasi_lstm_ms)
        latensi_inf_ms.append(durasi_inf_ms)
        latensi_total_ms.append(durasi_total_ms)

    cv2.rectangle(frame, (10, 10), (610, 110), (0, 0, 0), -1)
    cv2.putText(frame, teks_hasil, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.85, warna_teks, 2)

    lebar_bar = int(190 * progres_kunci)
    warna_bar = (255, 220, 0) if huruf_terkunci and progres_kunci == 1.0 else (0, 255, 0)
    cv2.rectangle(frame, (400, 25), (590, 45), (80, 80, 80), -1)
    cv2.rectangle(frame, (400, 25), (400 + lebar_bar, 45), warna_bar, -1)

    status_latensi = f"Frame: {len(latensi_inf_ms)}/500 | Inferensi: {durasi_inf_ms:.1f} ms | Total: {durasi_total_ms:.1f} ms"
    cv2.putText(frame, status_latensi, (20, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)

    cv2.rectangle(frame, (10, tinggi_frame - 95), (lebar_frame - 10, tinggi_frame - 10), (0, 0, 0), -1)
    tampilan_kata = teks_kata if teks_kata else "(Peragakan huruf untuk menyusun kata)"
    warna_kata = (255, 255, 255) if teks_kata else (160, 160, 160)
    cv2.putText(frame, f"Kata: {tampilan_kata}", (20, tinggi_frame - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, warna_kata, 2)
    cv2.putText(frame, "[Spasi] Spasi | [Backspace] Hapus | [C] Reset | [Q] Keluar", (20, tinggi_frame - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)

    cv2.imshow("Pengenalan Kata SIBI Real-Time", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        break
    elif key == 32:
        teks_kata += " "
        huruf_terkunci = None
    elif key == 8:
        teks_kata = teks_kata[:-1]
        huruf_terkunci = None
    elif key == ord('c') or key == ord('C'):
        teks_kata = ""
        huruf_terkunci = None

cap.release()
cv2.destroyAllWindows()

if latensi_inf_ms:
    p50_mp = np.percentile(latensi_mp_ms, 50)
    p50_lstm = np.percentile(latensi_lstm_ms, 50)
    p50_inf = np.percentile(latensi_inf_ms, 50)
    p95_inf = np.percentile(latensi_inf_ms, 95)
    fps_inf = 1000.0 / np.mean(latensi_inf_ms)

    p50_tot = np.percentile(latensi_total_ms, 50)
    p95_tot = np.percentile(latensi_total_ms, 95)
    fps_tot = 1000.0 / np.mean(latensi_total_ms)

    print("\n========================================================")
    print(f"HASIL PENGUKURAN KECEPATAN ({len(latensi_inf_ms)} FRAME)")
    print("========================================================")
    print("1. KOMPUTASI PIPELINE (MediaPipe + LSTM):")
    print(f"   - Ekstraksi Fitur MediaPipe (p50) : {p50_mp:.2f} ms")
    print(f"   - Inferensi Model LSTM (p50)      : {p50_lstm:.2f} ms")
    print(f"   - Gabungan Pipeline (p50)         : {p50_inf:.2f} ms")
    print(f"   - Gabungan Pipeline (p95)         : {p95_inf:.2f} ms")
    print(f"   - Kecepatan Komputasi             : {fps_inf:.1f} FPS")
    print(f"   - Status Target                   : {'MEMENUHI TARGET' if p95_inf <= 50 else 'MELEBIHI BATAS'}")
    print("--------------------------------------------------------")
    print("2. WAKTU TOTAL END-TO-END (Kamera + Komputasi + UI):")
    print(f"   - Latensi Median (p50)            : {p50_tot:.2f} ms")
    print(f"   - Latensi p95                     : {p95_tot:.2f} ms")
    print(f"   - FPS Kamera Aktual               : {fps_tot:.1f} FPS")
    print("========================================================")
    if teks_kata.strip():
        print(f"Kata terakhir yang dieja: {teks_kata}")