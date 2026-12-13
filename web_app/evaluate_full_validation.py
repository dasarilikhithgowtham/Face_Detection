
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# 1. Load the trained CNN V2 model
MODEL_PATH = r"M:\SEM -3\IAM\Face_Detection\models\cnn_v2_best.keras"

model = tf.keras.models.load_model(MODEL_PATH)

# 2. Load the complete validation dataset
X_val = np.load(r"M:\SEM -3\IAM\Face_Detection\dataset\processed\X_validation.npy")
y_val = np.load(r"M:\SEM -3\IAM\Face_Detection\dataset\processed\y_validation.npy")

# 3. Apply the same preprocessing used during training
X_val = X_val.astype("float32") / 255.0
X_val = np.expand_dims(X_val, axis=-1)

# 4. Generate predictions
print("Evaluating all validation images...")

probabilities = model.predict(
    X_val,
    batch_size=32,
    verbose=1
)

y_pred = np.argmax(probabilities, axis=1)

# 5. Emotion labels
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

# 6. Overall accuracy
accuracy = accuracy_score(y_val, y_pred)

print("\n========== OVERALL RESULTS ==========")
print(f"Total images: {len(y_val)}")
print(f"Correct predictions: {np.sum(y_val == y_pred)}")
print(f"Incorrect predictions: {np.sum(y_val != y_pred)}")
print(f"Validation accuracy: {accuracy * 100:.2f}%")

# 7. Class-wise performance
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_val,
        y_pred,
        labels=list(range(7)),
        target_names=emotion_labels,
        digits=4,
        zero_division=0
    )
)

# 8. Confusion matrix
print("\n========== CONFUSION MATRIX ==========")

print(
    confusion_matrix(
        y_val,
        y_pred,
        labels=list(range(7))
    )
)

print("\n========== EVALUATION COMPLETED ==========")
