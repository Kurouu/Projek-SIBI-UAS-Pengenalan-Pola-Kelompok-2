import cv2
import mediapipe as mp
import numpy as np
import os

# 1. Inisialisasi MediaPipe Hands (deteksi 1 tangan utama)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 2. Input identitas penanda (signer) dan huruf yang ingin direkam
signer_id = input("Masukkan ID Penanda (contoh: signer_01): ").strip()
huruf = input("Masukkan Huruf SIBI yang direkam (A-Z): ").strip().upper()

# Buat folder penyimpanan: dataset/signer_01/A/
save_dir = os.path.join("dataset", signer_id, huruf)
os.makedirs(save_dir, exist_ok=True)

# Cek sudah ada berapa file agar tidak menimpa data lama
sampel_ke = len([f for f in os.listdir(save_dir) if f.endswith('.npy')])
target_sampel = 10  # Sesuai proposal: 10 urutan per huruf per penanda
jumlah_frame = 30   # Sesuai proposal: 30 frame per urutan

cap = cv2.VideoCapture(0)
sedang_merekam = False
urutan_frame = []

print("\n--- PETUNJUK ---")
print("1. Posisikan tangan di depan kamera.")
print("2. Tekan SPASI untuk mulai merekam 1 gerakan (30 frame).")
print("3. Tekan Q untuk keluar.\n")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Gagal mengakses webcam.")
        break

    # Balik gambar seperti cermin agar mudah melihat gerakan sendiri
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    # Ambil 63 titik koordinat (21 titik x 3 sumbu)
    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        # Gambar kerangka titik jari di layar
        mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        keypoints = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
    else:
        # Jika tangan tidak terdeteksi di frame ini, isi dengan angka 0
        keypoints = np.zeros(63)

    # Logika perekaman 30 frame
    if sedang_merekam:
        urutan_frame.append(keypoints)
        cv2.putText(frame, f"MEREKAM... ({len(urutan_frame)}/{jumlah_frame})", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        if len(urutan_frame) == jumlah_frame:
            # Simpan hasil rekaman (ukuran 30 x 63) ke file .npy
            data_array = np.array(urutan_frame)
            nama_file = os.path.join(save_dir, f"{sampel_ke}.npy")
            np.save(nama_file, data_array)
            print(f"Tersimpan: {nama_file} | Bentuk data: {data_array.shape}")

            sampel_ke += 1
            urutan_frame = []
            sedang_merekam = False
    else:
        cv2.putText(frame, "Tekan SPASI untuk rekam", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Tampilkan informasi status di bagian atas layar
    status_text = f"Penanda: {signer_id} | Huruf: {huruf} | Sampel: {sampel_ke}/{target_sampel}"
    cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Rekam Dataset SIBI", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 32 and not sedang_merekam:  # Tombol SPASI ditekan
        sedang_merekam = True
        urutan_frame = []
    elif key == ord('q') or key == ord('Q'):  # Tombol Q ditekan
        break

cap.release()
cv2.destroyAllWindows()