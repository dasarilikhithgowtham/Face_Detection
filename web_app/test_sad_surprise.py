
import os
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

X = np.load(
    os.path.join(DATA_PATH, "X_validation.npy")
)

y = np.load(
    os.path.join(DATA_PATH, "y_validation.npy")
)

# Select 10 Sad and 10 Surprise images
selected = []

for label in [4, 5]:
    indices = np.where(y == label)[0][:10]
    selected.extend(indices)

selected = np.array(selected)

images = X[selected].astype("float32") / 255.0
images = images[..., np.newaxis]

actual_labels = y[selected]

predictions = model.predict(
    images,
    verbose=0
)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

print("\n========== SAD & SURPRISE TEST ==========")

correct = 0

for i in range(len(selected)):

    actual = EMOTIONS[int(actual_labels[i])]
    predicted = EMOTIONS[int(predicted_labels[i])]

    confidence = predictions[i][predicted_labels[i]] * 100

    result = actual_labels[i] == predicted_labels[i]

    if result:
        correct += 1

    print(
        f"\nImage {i+1}"
        f"\nActual: {actual}"
        f"\nPredicted: {predicted}"
        f"\nConfidence: {confidence:.2f}%"
        f"\nCorrect: {result}"
    )

print("\n========================================")
print(f"Correct predictions: {correct}/20")
print(f"Accuracy: {correct/20*100:.2f}%")
print("========================================")
