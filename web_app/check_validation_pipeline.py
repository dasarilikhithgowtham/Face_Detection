
import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "cnn_v2_best.keras"
)

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed"
)

CLASS_NAMES = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad", "Surprise", "Neutral"
]

print("\nLoading CNN V2...")
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Loading original FER-2013 validation data...")

X_val = np.load(
    os.path.join(DATA_PATH, "X_validation.npy")
)

y_val = np.load(
    os.path.join(DATA_PATH, "y_validation.npy")
)

# EXACT preprocessing used in train_cnn_v2.py
X_val = X_val.astype("float32") / 255.0
X_val = np.expand_dims(X_val, axis=-1)

print("Input shape:", X_val.shape)
print("Label shape:", y_val.shape)

print("\nRunning predictions...")

predictions = model.predict(
    X_val,
    batch_size=32,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_val, y_pred)

print("\n========== PIPELINE DIAGNOSTIC ==========")

print(f"Validation Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        y_pred,
        labels=list(range(7)),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_val,
        y_pred,
        labels=list(range(7))
    )
)

print("\n========== DIAGNOSTIC COMPLETED ==========")

