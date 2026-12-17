import os
import numpy as np
from sklearn.model_selection import train_test_split

def normalisasi_satu_frame(frame_63):
    """Menormalisasi 1 frame (63 angka) agar berpusat di pergelangan tangan & bebas skala."""
    titik = frame_63.reshape(21, 3)
    # Jika tangan tidak terdeteksi (semua 0), biarkan tetap 0
    if np.all(titik == 0):
        return frame_63

    # 1. Geser pusat koordinat ke pergelangan tangan (titik indeks 0)
    pergelangan = titik[0]
    titik_relatif = titik - pergelangan

    # 2. Samakan skala berdasarkan jarak terjauh dari pergelangan tangan
    skala = np.max(np.linalg.norm(titik_relatif, axis=1))
    if skala > 1e-6:
        titik_relatif = titik_relatif / skala

    return titik_relatif.flatten()

def normalisasi_urutan(urutan_30x63):
    """Menerapkan normalisasi ke seluruh 30 frame dalam 1 sampel rekaman."""
    return np.array([normalisasi_satu_frame(frame) for frame in urutan_30x63])

def augmentasi_urutan(urutan_30x63):
    """Menambah variasi kecil (rotasi, skala, geseran) khusus untuk data latih."""
    data = urutan_30x63.reshape(30, 21, 3).copy()

    # Rotasi kecil acak antara -10 sampai +10 derajat pada bidang XY
    sudut = np.radians(np.random.uniform(-10, 10))
    cos_a, sin_a = np.cos(sudut), np.sin(sudut)
    rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    data[:, :, :2] = np.matmul(data[:, :, :2], rot_matrix)

    # Skala acak 0.9x - 1.1x dan sedikit noise (jitter)
    skala = np.random.uniform(0.9, 1.1)
    jitter = np.random.normal(0, 0.01, size=data.shape)
    data = (data * skala) + jitter

    return data.reshape(30, 63)

def muat_dataset(folder_dataset="dataset"):
    """Membaca semua folder signer & huruf, lalu membagi data latih/validasi/uji."""
    signer_list = sorted([
        d for d in os.listdir(folder_dataset)
        if os.path.isdir(os.path.join(folder_dataset, d))
    ])

    if not signer_list:
        raise ValueError("Folder dataset masih kosong! Rekam data terlebih dahulu.")

    # Deteksi otomatis huruf apa saja yang sudah direkam (misal A-I atau A-Z)
    huruf_set = set()
    for signer in signer_list:
        signer_path = os.path.join(folder_dataset, signer)
        for h in os.listdir(signer_path):
            if os.path.isdir(os.path.join(signer_path, h)):
                huruf_set.add(h)
    label_classes = sorted(list(huruf_set))
    label_to_idx = {huruf: idx for idx, huruf in enumerate(label_classes)}

    X_per_signer, y_per_signer = {}, {}
    for signer in signer_list:
        X_s, y_s = [], []
        for huruf in label_classes:
            folder_huruf = os.path.join(folder_dataset, signer, huruf)
            if not os.path.exists(folder_huruf):
                continue
            for file_npy in sorted(os.listdir(folder_huruf)):
                if file_npy.endswith(".npy"):
                    raw = np.load(os.path.join(folder_huruf, file_npy))
                    if raw.shape == (30, 63):
                        X_s.append(normalisasi_urutan(raw))
                        y_s.append(label_to_idx[huruf])
        if X_s:
            X_per_signer[signer] = np.array(X_s)
            y_per_signer[signer] = np.array(y_s)

    valid_signers = list(X_per_signer.keys())
    print(f"Penanda ditemukan ({len(valid_signers)} orang): {valid_signers}")
    print(f"Kelas huruf terdeteksi ({len(label_classes)} huruf): {label_classes}")

    # Pembagian data per penanda (subject-independent) sesuai proposal jika >= 3 orang
    if len(valid_signers) >= 3:
        n_test = max(1, round(0.2 * len(valid_signers)))
        n_val = max(1, round(0.2 * len(valid_signers)))
        train_signers = valid_signers[:-(n_val + n_test)]
        val_signers = valid_signers[-(n_val + n_test):-n_test]
        test_signers = valid_signers[-n_test:]

        print(f"Pembagian Subjek -> Latih: {train_signers} | Validasi: {val_signers} | Uji: {test_signers}")

        X_train = np.concatenate([X_per_signer[s] for s in train_signers])
        y_train = np.concatenate([y_per_signer[s] for s in train_signers])
        X_val = np.concatenate([X_per_signer[s] for s in val_signers])
        y_val = np.concatenate([y_per_signer[s] for s in val_signers])
        X_test = np.concatenate([X_per_signer[s] for s in test_signers])
        y_test = np.concatenate([y_per_signer[s] for s in test_signers])
    else:
        # Mode uji coba sementara jika baru ada 1-2 penanda
        print("[INFO] Penanda kurang dari 3 orang. Menggunakan pembagian acak 60/20/20 sementara untuk uji kode.")
        X_all = np.concatenate(list(X_per_signer.values()))
        y_all = np.concatenate(list(y_per_signer.values()))
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_all, y_all, test_size=0.4, random_state=42, stratify=y_all
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )

    return X_train, y_train, X_val, y_val, X_test, y_test, label_classes