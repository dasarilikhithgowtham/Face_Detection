
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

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

# ==========================================
# 2. EMOTION LABELS
# ==========================================

EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

# ==========================================
# 3. LOAD MODEL AND DATA
# ==========================================

print("Loading CNN V2 model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Loading validation dataset...")

X_val = np.load(X_PATH)
y_val = np.load(Y_PATH)

X_val = X_val.astype("float32") / 255.0
X_val = np.expand_dims(X_val, axis=-1)

print("Total validation images:", len(y_val))

# ==========================================
# 4. PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

probabilities = model.predict(
    X_val,
    batch_size=32,
    verbose=1
)

y_pred = np.argmax(probabilities, axis=1)

accuracy = accuracy_score(y_val, y_pred)

print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")

# ==========================================
# 5. CLASSIFICATION REPORT CSV
# ==========================================

print("\nGenerating classification report...")

report = classification_report(
    y_val,
    y_pred,
    labels=list(range(7)),
    target_names=EMOTIONS,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

csv_path = os.path.join(
    OUTPUT_DIR,
    "cnn_v2_classification_report.csv"
)

report_df.to_csv(csv_path, index_label="Class")

print("Classification report saved:")
print(csv_path)

# ==========================================
# 6. CONFUSION MATRIX IMAGE
# ==========================================

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=list(range(7))
)

fig, ax = plt.subplots(figsize=(10, 8))

image = ax.imshow(cm, interpolation="nearest")

fig.colorbar(image, ax=ax)

ax.set(
    title="CNN V2 - FER-2013 Confusion Matrix",
    xlabel="Predicted Emotion",
    ylabel="Actual Emotion",
    xticks=np.arange(len(EMOTIONS)),
    yticks=np.arange(len(EMOTIONS)),
    xticklabels=EMOTIONS,
    yticklabels=EMOTIONS
)

plt.setp(
    ax.get_xticklabels(),
    rotation=45,
    ha="right"
)

# Display values inside each cell
threshold = cm.max() / 2

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(
            j,
            i,
            format(cm[i, j], "d"),
            ha="center",
            va="center",
            color="white" if cm[i, j] > threshold else "black"
        )

fig.tight_layout()

image_path = os.path.join(
    OUTPUT_DIR,
    "cnn_v2_confusion_matrix.png"
)

plt.savefig(
    image_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Confusion matrix saved:")
print(image_path)

# ==========================================
# 7. COMPLETION
# ==========================================

print("\n===================================")
print("EVALUATION OUTPUTS SAVED SUCCESSFULLY")
print("===================================")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("Output folder:", OUTPUT_DIR)
print("===================================")

