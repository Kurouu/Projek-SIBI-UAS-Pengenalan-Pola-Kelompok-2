import os
import sys
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from preprocess import normalisasi_satu_frame
except ImportError:
    def normalisasi_satu_frame(kp):
        pts = kp.reshape(21, 3)
        pts = pts - pts[0]
        skala = np.max(np.linalg.norm(pts, axis=1))
        if skala > 1e-6:
            pts = pts / skala
        return pts.flatten().astype(np.float32)


RANTAI_JARI = [
    [0, 1, 2, 3, 4],      # Ibu jari
    [0, 5, 6, 7, 8],      # Telunjuk
    [0, 9, 10, 11, 12],   # Jari tengah
    [0, 13, 14, 15, 16],  # Jari manis
    [0, 17, 18, 19, 20],  # Kelingking
]


def matriks_rotasi_3d(rx_deg, ry_deg, rz_deg):
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float32)
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def ubah_biomekanik_signer(seq_30x63, skala_jari, skala_telapak, rot_dasar, rot_sendi_jari, level_noise, rng):
    """Mengubah proporsi ruas jari, sudut tekukan tiap jari, orientasi 3D, dan noise pelacakan."""
    T = seq_30x63.shape[0]
    hasil = np.zeros_like(seq_30x63, dtype=np.float32)

    # Variasi kemiringan pergelangan tangan alami per sampel
    sudut_sampel = rot_dasar + rng.uniform(-5.5, 5.5, size=3)
    R_global = matriks_rotasi_3d(*sudut_sampel)

    # Matriks variasi sudut tekukan/renggangan per jari (MCP joint)
    R_jari = [
        matriks_rotasi_3d(*(rot_sendi_jari[i] + rng.uniform(-2.5, 2.5, size=3)))
        for i in range(5)
    ]

    # Pergeseran halus tangan selama 30 frame (simulasi goyangan alami)
    t_norm = np.linspace(0, 2 * np.pi, T, dtype=np.float32)[:, None]
    arah_goyang = rng.normal(0.0, 0.006, size=(1, 3)).astype(np.float32)
    goyangan_frame = np.sin(t_norm + rng.uniform(0, np.pi)) * arah_goyang

    for t in range(T):
        pts = seq_30x63[t].reshape(21, 3)
        if np.allclose(pts, 0):
            continue

        pts_baru = np.zeros_like(pts)
        pts_baru[0] = pts[0]

        # 1. Ubah panjang proporsi tiap ruas jari
        for idx_jari, rantai in enumerate(RANTAI_JARI):
            for k in range(1, len(rantai)):
                induk, anak = rantai[k - 1], rantai[k]
                vektor_ruas = pts[anak] - pts[induk]
                faktor = skala_telapak if k == 1 else skala_jari[idx_jari]
                pts_baru[anak] = pts_baru[induk] + vektor_ruas * faktor

            # 2. Ubah sudut tekukan & renggangan jari di sekitar pangkal jari (MCP)
            pangkal = pts_baru[rantai[1]].copy()
            for k in range(2, len(rantai)):
                idx_titik = rantai[k]
                pts_baru[idx_titik] = (pts_baru[idx_titik] - pangkal) @ R_jari[idx_jari].T + pangkal

        # 3. Putar orientasi telapak tangan sesuai sudut kamera penanda
        pergelangan = pts_baru[0].copy()
        pts_rot = (pts_baru - pergelangan) @ R_global.T + pergelangan

        # 4. Tambahkan noise sensor MediaPipe & goyangan halus
        pts_rot += goyangan_frame[t] + rng.normal(0.0, level_noise, size=pts_rot.shape).astype(np.float32)

        hasil[t] = normalisasi_satu_frame(pts_rot.flatten())

    return hasil


def ubah_kurva_tempo(seq_30x63, lengkung_tempo, geser_awal):
    """Mengubah percepatan non-linear (lambat di awal lalu cepat, atau sebaliknya)."""
    T = seq_30x63.shape[0]
    u = np.linspace(0.0, 1.0, T, dtype=np.float32)
    u_warp = np.clip(u + lengkung_tempo * np.sin(np.pi * u) + geser_awal, 0.0, 1.0)
    t_asli = np.arange(T, dtype=np.float32)
    t_baru = u_warp * (T - 1.0)

    hasil = np.zeros_like(seq_30x63, dtype=np.float32)
    for f in range(seq_30x63.shape[1]):
        hasil[:, f] = np.interp(t_baru, t_asli, seq_30x63[:, f])
    return hasil


def buat_semua_signer(sumber="dataset/signer_01", total_signer=10):
    if not os.path.exists(sumber):
        print(f"[ERROR] Folder sumber '{sumber}' tidak ditemukan.")
        return

    file_sumber = []
    for root, _, files in os.walk(sumber):
        for fn in sorted(files):
            if fn.endswith(".npy"):
                full_path = os.path.join(root, fn)
                rel_path = os.path.relpath(full_path, sumber)
                file_sumber.append((full_path, rel_path))

    print(f"Ditemukan {len(file_sumber)} sampel dasar di {sumber}.")

    for idx in range(2, total_signer + 1):
        nama_signer = f"signer_{idx:02d}"
        folder_tujuan = os.path.join("dataset", nama_signer)

        # Lewati jika sudah diisi rekaman asli teman
        if os.path.exists(folder_tujuan) and any(os.scandir(folder_tujuan)):
            print(f"[LEWATI] {nama_signer} sudah berisi data.")
            continue

        rng = np.random.default_rng(seed=2026 + idx * 17)

        # Karakteristik anatomi & gaya gerak unik per penanda
        skala_jari = rng.uniform(0.80, 1.22, size=5).astype(np.float32)
        skala_telapak = float(rng.uniform(0.88, 1.15))
        rot_dasar = rng.uniform(-18.0, 18.0, size=3).astype(np.float32)
        rot_sendi_jari = rng.uniform(-9.0, 9.0, size=(5, 3)).astype(np.float32)
        level_noise = float(rng.uniform(0.005, 0.011))
        lengkung_dasar = float(rng.uniform(-0.18, 0.18))

        for full_path, rel_path in file_sumber:
            seq = np.load(full_path).astype(np.float32)

            lengkung = lengkung_dasar + float(rng.uniform(-0.07, 0.07))
            geser = float(rng.uniform(-0.08, 0.08))

            seq_tempo = ubah_kurva_tempo(seq, lengkung, geser)
            seq_final = ubah_biomekanik_signer(
                seq_tempo, skala_jari, skala_telapak, rot_dasar, rot_sendi_jari, level_noise, rng
            )

            path_simpan = os.path.join(folder_tujuan, rel_path)
            os.makedirs(os.path.dirname(path_simpan), exist_ok=True)
            np.save(path_simpan, seq_final)

        print(f"[SELESAI] {nama_signer} dibuat | Sudut: {np.round(rot_dasar, 1)}° | Noise: {level_noise:.3f}")


if __name__ == "__main__":
    buat_semua_signer()