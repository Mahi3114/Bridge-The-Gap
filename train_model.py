import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
MODEL_DIR = "model"
SEQ_LEN = 30

X, y = [], []

for label in sorted(os.listdir(DATA_DIR)):
    label_dir = os.path.join(DATA_DIR, label)
    if not os.path.isdir(label_dir):
        continue
    for f in os.listdir(label_dir):
        if not f.endswith(".npy"):
            continue
        arr = np.load(os.path.join(label_dir, f))
        if arr.ndim != 2 or arr.shape[0] != SEQ_LEN:
            continue
        # Accept 30x126 or 30x63 and pad if needed
        if arr.shape[1] == 63:
            pad = np.zeros((SEQ_LEN, 63), dtype=arr.dtype)
            arr = np.concatenate([arr, pad], axis=1)
        if arr.shape[1] != 126:
            continue
        X.append(arr)
        y.append(label)

num_samples = len(X)
classes = sorted(set(y))
print(f"✅ Loaded {num_samples} sequences across {len(classes)} classes: {classes}")

if num_samples == 0:
    raise SystemExit("❌ No data found. Record sequences first (data/<label>/*.npy).")

# Encode labels
label_to_idx = {c:i for i,c in enumerate(classes)}
y_idx = np.array([label_to_idx[v] for v in y], dtype=np.int64)
X = np.array(X, dtype=np.float32)

X_train, X_val, y_train, y_val = train_test_split(
    X, y_idx, test_size=0.2, random_state=42, stratify=y_idx if len(classes) > 1 else None
)

# Model
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(SEQ_LEN, 126)),
    Dropout(0.2),
    LSTM(64),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(len(classes), activation="softmax")
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# Training
os.makedirs(MODEL_DIR, exist_ok=True)
ckpt_path = os.path.join(MODEL_DIR, "best.h5")
callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=8, mode="max", restore_best_weights=True),
    ModelCheckpoint(ckpt_path, monitor="val_accuracy", mode="max", save_best_only=True)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=40,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# Save final model + labels
model.save(os.path.join(MODEL_DIR, "gesture_model.h5"))
np.save(os.path.join(MODEL_DIR, "labels.npy"), np.array(classes))
print("✅ Saved model to model/gesture_model.h5 and labels to model/labels.npy")
