import os
import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout, Input
from keras.callbacks import EarlyStopping
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score, classification_report

from preprocess import muat_dataset, augmentasi_urutan

# Set seed agar hasil konsisten
np.random.seed(42)
tf.random.set_seed(42)

def uji_mcnemar(y_true, pred_model_a, pred_model_b):
    """Menghitung statistik Chi-Square McNemar (nilai kritis = 3.84 untuk alpha=0.05)."""
    benar_a_salah_b = np.sum((pred_model_a == y_true) & (pred_model_b != y_true))
    salah_a_benar_b = np.sum((pred_model_a != y_true) & (pred_model_b == y_true))
    total_beda = benar_a_salah_b + salah_a_benar_b
    if total_beda == 0:
        return 0.0
    return ((abs(benar_a_salah_b - salah_a_benar_b) - 1) ** 2) / total_beda

# 1. Muat dan bagi dataset
X_train, y_train, X_val, y_val, X_test, y_test, label_classes = muat_dataset("dataset")
jumlah_kelas = len(label_classes)

# 2. Terapkan augmentasi HANYA pada data latih (menambah 2x variasi per sampel)
X_aug_list, y_aug_list = [X_train], [y_train]
for _ in range(2):
    X_aug_list.append(np.array([augmentasi_urutan(x) for x in X_train]))
    y_aug_list.append(y_train)

X_train_aug = np.concatenate(X_aug_list)
y_train_aug = np.concatenate(y_aug_list)
print(f"\nJumlah sampel -> Latih (setelah augmentasi): {len(X_train_aug)} | Validasi: {len(X_val)} | Uji: {len(X_test)}")

# 3. Siapkan fitur untuk model pembanding (Baseline)
# SVM & RF: rata-rata + standar deviasi tiap koordinat (63 + 63 = 126 fitur)
X_train_stat = np.concatenate([X_train_aug.mean(axis=1), X_train_aug.std(axis=1)], axis=1)
X_test_stat = np.concatenate([X_test.mean(axis=1), X_test.std(axis=1)], axis=1)

# MLP (Ablasi): hanya mengambil 1 frame tengah (63 fitur)
X_train_1frame = X_train_aug[:, 15, :]
X_test_1frame = X_test[:, 15, :]

print("\n--- MELATIH MODEL PEMBANDING (BASELINE) ---")
# Model 1: SVM (RBF)
svm_model = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=42))
svm_model.fit(X_train_stat, y_train_aug)
pred_svm = svm_model.predict(X_test_stat)

# Model 2: Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_stat, y_train_aug)
pred_rf = rf_model.predict(X_test_stat)

# Model 3: MLP (1 Frame)
mlp_model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42))
mlp_model.fit(X_train_1frame, y_train_aug)
pred_mlp = mlp_model.predict(X_test_1frame)

print("\n--- MELATIH MODEL UTAMA (LSTM 2 LAPIS x 64 UNIT) ---")
model_lstm = Sequential([
    Input(shape=(30, 63)),
    LSTM(64, return_sequences=True),
    Dropout(0.3),
    LSTM(64),
    Dropout(0.3),
    Dense(jumlah_kelas, activation="softmax")
])

model_lstm.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

model_lstm.fit(
    X_train_aug, y_train_aug,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

# Prediksi LSTM pada data uji
prob_lstm = model_lstm.predict(X_test, verbose=0)
pred_lstm = np.argmax(prob_lstm, axis=1)

# 4. Tampilkan Perbandingan Hasil Evaluasi
print("\n==================================================")
print("HASIL EVALUASI PADA DATA UJI")
print("==================================================")
for nama, pred in [("SVM (Baseline)", pred_svm), ("Random Forest (Baseline)", pred_rf),
                   ("MLP (Ablasi 1-Frame)", pred_mlp), ("LSTM (Model Utama)", pred_lstm)]:
    acc = accuracy_score(y_test, pred) * 100
    f1 = f1_score(y_test, pred, average="macro") * 100
    print(f"{nama:<26} | Akurasi: {acc:6.2f}% | Macro-F1: {f1:6.2f}%")

print("\n--- Laporan Detail per Huruf (LSTM) ---")
print(classification_report(y_test, pred_lstm, target_names=label_classes, digits=3))

print("--- Uji Statistik McNemar (Kritis = 3.84, alpha = 0.05) ---")
chi2_svm = uji_mcnemar(y_test, pred_lstm, pred_svm)
chi2_rf = uji_mcnemar(y_test, pred_lstm, pred_rf)
print(f"LSTM vs SVM           -> Chi-Square = {chi2_svm:.3f} ({'Signifikan' if chi2_svm > 3.84 else 'Tidak Signifikan'})")
print(f"LSTM vs Random Forest -> Chi-Square = {chi2_rf:.3f} ({'Signifikan' if chi2_rf > 3.84 else 'Tidak Signifikan'})")

# 5. Simpan model dan daftar kelas ke folder models/
os.makedirs("models", exist_ok=True)
path_model = os.path.join("models", "lstm_sibi.h5")
model_lstm.save(path_model)
np.save(os.path.join("models", "label_classes.npy"), np.array(label_classes))

ukuran_mb = os.path.getsize(path_model) / (1024 * 1024)
print(f"\nModel berhasil disimpan di: {path_model} (Ukuran: {ukuran_mb:.2f} MB)")