
import os
import cv2
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "cnn_v2_best.keras"
)

DATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed"
)

EMOTIONS = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad", "Surprise", "Neutral"
]

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

X_val = np.load(
    os.path.join(DATA_PATH, "X_validation.npy")
)

y_val = np.load(
    os.path.join(DATA_PATH, "y_validation.npy")
)

# Select 20 original FER-2013 validation images
X_sample = X_val[:20]
y_sample = y_val[:20]

direct_batch = (
    X_sample.astype("float32") / 255.0
)[..., np.newaxis]

direct_predictions = model.predict(
    direct_batch,
    verbose=0
)

app_predictions = []

for image in X_sample:

    # Same preprocessing as app.py
    resized = cv2.resize(image, (48, 48))

    normalized = resized.astype("float32") / 255.0

    processed = np.expand_dims(
        normalized, axis=-1
    )

    processed = np.expand_dims(
        processed, axis=0
    )

    prediction = model.predict(
        processed,
        verbose=0
    )[0]

    app_predictions.append(prediction)

app_predictions = np.array(app_predictions)

print("\n========== PREPROCESSING COMPARISON ==========")

print(
    "Direct prediction shape:",
    direct_predictions.shape
)

print(
    "Application prediction shape:",
    app_predictions.shape
)

print(
    "Maximum probability difference:",
    np.max(np.abs(direct_predictions - app_predictions))
)

direct_labels = np.argmax(direct_predictions, axis=1)
app_labels = np.argmax(app_predictions, axis=1)

print(
    "Matching predictions:",
    np.sum(direct_labels == app_labels),
    "/ 20"
)

print("\nSample comparison:")

for i in range(20):

    print(
        f"Image {i+1}: "
        f"Actual={EMOTIONS[int(y_sample[i])]}, "
        f"Direct={EMOTIONS[direct_labels[i]]}, "
        f"App={EMOTIONS[app_labels[i]]}"
    )

print("\n========== CHECK COMPLETED ==========")
