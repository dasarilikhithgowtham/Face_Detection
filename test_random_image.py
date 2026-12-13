import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cnn_v2_best.keras")
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")

EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
]

# Load trained model and unseen test dataset
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

# Pick one random image from any emotion
idx = int(np.random.randint(0, len(X_test)))
image = X_test[idx]
actual_label = EMOTIONS[int(y_test[idx])]

# Preprocess and predict (48x48 grayscale normalized to [0, 1])
input_img = (image.astype("float32") / 255.0).reshape(1, 48, 48, 1)
probs = model.predict(input_img, verbose=0)[0]
pred_idx = int(np.argmax(probs))
predicted_label = EMOTIONS[pred_idx]
confidence = float(probs[pred_idx]) * 100

is_correct = actual_label == predicted_label
title_color = "green" if is_correct else "red"

# Print details in terminal
print(f"Sample Index: {idx} / {len(X_test) - 1}")
print(f"Original Emotion : {actual_label}")
print(f"Predicted Emotion: {predicted_label} ({confidence:.2f}%)")
print(f"Match            : {'CORRECT' if is_correct else 'INCORRECT'}")

# Show image with Original & Predicted at the top
plt.figure(figsize=(5, 5))
plt.imshow(image, cmap="gray")
plt.title(
    f"Original: {actual_label}   |   Predicted: {predicted_label} ({confidence:.1f}%)",
    fontsize=13,
    fontweight="bold",
    color=title_color,
    pad=12,
)
plt.axis("off")
plt.tight_layout()
plt.show()
