import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.models import Sequential, clone_model
from keras.layers import LSTM, Dense, Dropout, Input
from keras.callbacks import EarlyStopping
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

from preprocess import muat_dataset, augmentasi_urutan

# 1. Muat dataset lengkap dari folder dataset/
X_train, y_train, X_val, y_val, X_test, y_test, label_classes = muat_dataset("dataset")
jumlah_kelas = len(label_classes)

# Augmentasi data latih
X_aug_list, y_aug_list = [X_train], [y_train]
for _ in range(2):
    X_aug_list.append(np.array([augmentasi_urutan(x) for x in X_train]))
    y_aug_list.append(y_train)
X_train_aug = np.concatenate(X_aug_list)
y_train_aug = np.concatenate(y_aug_list)

# Siapkan fitur untuk model pembanding
X_train_stat = np.concatenate([X_train_aug.mean(axis=1), X_train_aug.std(axis=1)], axis=1)
X_test_stat = np.concatenate([X_test.mean(axis=1), X_test.std(axis=1)], axis=1)
X_train_1frame = X_train_aug[:, 15, :]
X_test_1frame = X_test[:, 15, :]

# 2. Jalankan pengujian dengan 3 Seed berbeda (sesuai proposal)
seeds = [42, 100, 2026]
hasil_f1 = {"SVM": [], "Random Forest": [], "MLP (1-Frame)": [], "LSTM (Utama)": []}
hasil_acc = {"SVM": [], "Random Forest": [], "MLP (1-Frame)": [], "LSTM (Utama)": []}

pred_lstm_terakhir = None
model_lstm_terakhir = None

print("\nMenjalankan evaluasi 3 seed untuk laporan...")
for seed in seeds:
    np.random.seed(seed)
    tf.random.set_seed(seed)

    # SVM
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=seed))
    svm.fit(X_train_stat, y_train_aug)
    p_svm = svm.predict(X_test_stat)
    hasil_f1["SVM"].append(f1_score(y_test, p_svm, average="macro") * 100)
    hasil_acc["SVM"].append(accuracy_score(y_test, p_svm) * 100)

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    rf.fit(X_train_stat, y_train_aug)
    p_rf = rf.predict(X_test_stat)
    hasil_f1["Random Forest"].append(f1_score(y_test, p_rf, average="macro") * 100)
    hasil_acc["Random Forest"].append(accuracy_score(y_test, p_rf) * 100)

    # MLP 1-Frame
    mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=seed))
    mlp.fit(X_train_1frame, y_train_aug)
    p_mlp = mlp.predict(X_test_1frame)
    hasil_f1["MLP (1-Frame)"].append(f1_score(y_test, p_mlp, average="macro") * 100)
    hasil_acc["MLP (1-Frame)"].append(accuracy_score(y_test, p_mlp) * 100)

    # LSTM
    model = Sequential([
        Input(shape=(30, 63)),
        LSTM(64, return_sequences=True),
        Dropout(0.3),
        LSTM(64),
        Dropout(0.3),
        Dense(jumlah_kelas, activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    model.fit(X_train_aug, y_train_aug, validation_data=(X_val, y_val), epochs=60, batch_size=16, callbacks=[es], verbose=0)

    p_lstm = np.argmax(model.predict(X_test, verbose=0), axis=1)
    hasil_f1["LSTM (Utama)"].append(f1_score(y_test, p_lstm, average="macro") * 100)
    hasil_acc["LSTM (Utama)"].append(accuracy_score(y_test, p_lstm) * 100)

    pred_lstm_terakhir = p_lstm
    model_lstm_terakhir = model

print("\n=================================================================")
print("TABEL RATA-RATA +- STANDAR DEVIASI (3 SEED) UNTUK LAPORAN")
print("=================================================================")
for nama in hasil_f1:
    mean_f1, std_f1 = np.mean(hasil_f1[nama]), np.std(hasil_f1[nama])
    mean_acc, std_acc = np.mean(hasil_acc[nama]), np.std(hasil_acc[nama])
    print(f"{nama:<16} | Macro-F1: {mean_f1:6.2f}% +- {std_f1:4.2f}% | Akurasi: {mean_acc:6.2f}% +- {std_acc:4.2f}%")

# 3. Simpan Gambar Confusion Matrix untuk ditempel di Laporan Word/PPT
os.makedirs("models", exist_ok=True)
cm = confusion_matrix(y_test, pred_lstm_terakhir)
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)
ax.set(
    xticks=np.arange(jumlah_kelas),
    yticks=np.arange(jumlah_kelas),
    xticklabels=label_classes,
    yticklabels=label_classes,
    title="Confusion Matrix Model LSTM (Data Uji)",
    ylabel="Huruf Sebenarnya",
    xlabel="Huruf Tebakan Model"
)
for i in range(jumlah_kelas):
    for j in range(jumlah_kelas):
        ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2.0 else "black", fontsize=8)
plt.tight_layout()
path_cm = os.path.join("models", "confusion_matrix_lstm.png")
plt.savefig(path_cm, dpi=200)
print(f"\nGambar Confusion Matrix tersimpan di: {path_cm}")

# 4. Simulasi Adaptasi Penanda Baru (Fine-Tuning 3 sampel per huruf)
f1_sebelum = f1_score(y_test, pred_lstm_terakhir, average="macro") * 100

idx_adaptasi, idx_sisa_uji = [], []
for k in range(jumlah_kelas):
    idx_k = np.where(y_test == k)[0]
    if len(idx_k) >= 4:
        idx_adaptasi.extend(idx_k[:3])   # 3 contoh per huruf untuk adaptasi
        idx_sisa_uji.extend(idx_k[3:])   # sisanya untuk diuji ulang

if idx_adaptasi and idx_sisa_uji:
    model_adapt = clone_model(model_lstm_terakhir)
    model_adapt.set_weights(model_lstm_terakhir.get_weights())
    # Bekukan lapisan awal, latih ulang lapisan akhir saja
    for layer in model_adapt.layers[:-1]:
        layer.trainable = False
    model_adapt.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                        loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model_adapt.fit(X_test[idx_adaptasi], y_test[idx_adaptasi], epochs=15, batch_size=8, verbose=0)

    pred_adapt = np.argmax(model_adapt.predict(X_test[idx_sisa_uji], verbose=0), axis=1)
    f1_sesudah = f1_score(y_test[idx_sisa_uji], pred_adapt, average="macro") * 100
    print("\n--- Hasil Uji Adaptasi Penanda Baru (Fine-Tuning) ---")
    print(f"Macro-F1 Sebelum Adaptasi : {f1_sebelum:.2f}%")
    print(f"Macro-F1 Sesudah Adaptasi : {f1_sesudah:.2f}%")