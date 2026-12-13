
import os
import time
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURE_DIR = os.path.join(BASE_DIR, "features")
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# Load LBP features
X_train = np.load(os.path.join(FEATURE_DIR, "lbp_train.npy"))
X_val = np.load(os.path.join(FEATURE_DIR, "lbp_validation.npy"))

# Load labels
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_validation.npy"))

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining LBP + Random Forest model...")
start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

# Predict validation emotions
print("\nEvaluating model...")
y_pred = model.predict(X_val)

accuracy = accuracy_score(y_val, y_pred)

emotion_names = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad", "Surprise", "Neutral"
]

# Display results
print("\n========== LBP + RANDOM FOREST RESULTS ==========")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_pred,
    labels=list(range(7)),
    target_names=emotion_names,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_val,
    y_pred,
    labels=list(range(7))
))

# Save model
model_path = os.path.join(
    MODEL_DIR, "lbp_random_forest_model.pkl"
)

joblib.dump(model, model_path)

print("\nModel saved at:", model_path)
print("\nLBP + Random Forest training completed!")
