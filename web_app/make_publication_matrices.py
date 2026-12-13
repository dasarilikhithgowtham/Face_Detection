
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Project paths
PROJECT_DIR = r"M:\SEM -3\IAM\Face_Detection"

MODEL_PATH = os.path.join(
    PROJECT_DIR, "models", "cnn_v2_best.keras"
)

X_PATH = os.path.join(
    PROJECT_DIR, "dataset", "processed", "X_validation.npy"
)

Y_PATH = os.path.join(
    PROJECT_DIR, "dataset", "processed", "y_validation.npy"
)

OUTPUT_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

EMOTIONS = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad", "Surprise", "Neutral"
]

# Load model and validation data
print("Loading CNN V2 model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Loading validation dataset...")
X_val = np.load(X_PATH).astype("float32") / 255.0
y_val = np.load(Y_PATH)

X_val = np.expand_dims(X_val, axis=-1)

# Predict
print("Generating predictions...")
predictions = model.predict(X_val, batch_size=32, verbose=1)
y_pred = np.argmax(predictions, axis=1)

cm = confusion_matrix(y_val, y_pred, labels=range(7))

# Normalize each actual class row into percentages
row_totals = cm.sum(axis=1, keepdims=True)
cm_percent = np.divide(
    cm,
    row_totals,
    out=np.zeros_like(cm, dtype=float),
    where=row_totals != 0
) * 100

# ---------------------------------
# 1. Improved raw-count matrix
# ---------------------------------

fig, ax = plt.subplots(figsize=(11, 9))

image = ax.imshow(cm, cmap="Blues")
fig.colorbar(image, ax=ax, label="Number of images")

ax.set_title(
    "CNN V2 - FER-2013 Confusion Matrix (Counts)",
    fontsize=15,
    fontweight="bold",
    pad=18
)

ax.set_xlabel("Predicted Emotion", fontsize=12)
ax.set_ylabel("Actual Emotion", fontsize=12)

ax.set_xticks(range(7))
ax.set_yticks(range(7))
ax.set_xticklabels(EMOTIONS, rotation=35, ha="right")
ax.set_yticklabels(EMOTIONS)

threshold = cm.max() / 2

for i in range(7):
    for j in range(7):
        value = cm[i, j]
        text_color = "white" if value > threshold else "#172033"

        ax.text(
            j, i, str(value),
            ha="center",
            va="center",
            color=text_color,
            fontsize=10,
            fontweight="bold"
        )

fig.tight_layout()

count_path = os.path.join(
    OUTPUT_DIR,
    "cnn_v2_confusion_matrix_counts_clear.png"
)

fig.savefig(count_path, dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------
# 2. Normalized percentage matrix
# ---------------------------------

fig, ax = plt.subplots(figsize=(11, 9))

image = ax.imshow(
    cm_percent,
    cmap="Blues",
    vmin=0,
    vmax=100
)

fig.colorbar(image, ax=ax, label="Percentage (%)")

ax.set_title(
    "CNN V2 - FER-2013 Normalized Confusion Matrix",
    fontsize=15,
    fontweight="bold",
    pad=18
)

ax.set_xlabel("Predicted Emotion", fontsize=12)
ax.set_ylabel("Actual Emotion", fontsize=12)

ax.set_xticks(range(7))
ax.set_yticks(range(7))
ax.set_xticklabels(EMOTIONS, rotation=35, ha="right")
ax.set_yticklabels(EMOTIONS)

for i in range(7):
    for j in range(7):
        value = cm_percent[i, j]
        text_color = "white" if value > 50 else "#172033"

        ax.text(
            j, i, f"{value:.1f}%",
            ha="center",
            va="center",
            color=text_color,
            fontsize=9,
            fontweight="bold"
        )

fig.tight_layout()

percent_path = os.path.join(
    OUTPUT_DIR,
    "cnn_v2_confusion_matrix_normalized.png"
)

fig.savefig(percent_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("\n====================================")
print("PUBLICATION MATRICES CREATED")
print("====================================")
print("Count matrix:", count_path)
print("Normalized matrix:", percent_path)
print("Original confusion matrix preserved.")
