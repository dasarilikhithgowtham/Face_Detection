
import os
import time
import numpy as np

from skimage.feature import local_binary_pattern
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib


# ==========================================
# EXP-10: SPATIAL LBP FEATURE EXTRACTION
# ==========================================

print("\n===== EXP-10: SPATIAL LBP =====")

# Project paths
DATASET_PATH = "dataset/processed"
FEATURE_PATH = "features"
MODEL_PATH = "models"

os.makedirs(FEATURE_PATH, exist_ok=True)
os.makedirs(MODEL_PATH, exist_ok=True)

# LBP parameters
RADIUS = 1
POINTS = 8
METHOD = "uniform"

GRID_ROWS = 4
GRID_COLS = 4
BINS = POINTS + 2


def extract_spatial_lbp(images):
    """Extract an LBP histogram from each region of every image."""

    all_features = []

    for index, image in enumerate(images):

        image_features = []

        height, width = image.shape

        region_height = height // GRID_ROWS
        region_width = width // GRID_COLS

        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):

                y1 = row * region_height
                y2 = (row + 1) * region_height

                x1 = col * region_width
                x2 = (col + 1) * region_width

                region = image[y1:y2, x1:x2]

                lbp = local_binary_pattern(
                    region,
                    POINTS,
                    RADIUS,
                    METHOD
                )

                histogram, _ = np.histogram(
                    lbp.ravel(),
                    bins=np.arange(0, BINS + 1),
                    range=(0, BINS)
                )

                histogram = histogram.astype("float32")
                histogram /= (histogram.sum() + 1e-7)

                image_features.extend(histogram)

        all_features.append(image_features)

        if (index + 1) % 5000 == 0:
            print(f"Processed {index + 1}/{len(images)} images")

    return np.array(all_features, dtype=np.float32)


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading processed dataset...")

X_train = np.load(os.path.join(DATASET_PATH, "X_train.npy"))
y_train = np.load(os.path.join(DATASET_PATH, "y_train.npy"))

X_val = np.load(os.path.join(DATASET_PATH, "X_validation.npy"))
y_val = np.load(os.path.join(DATASET_PATH, "y_validation.npy"))

print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)


# ==========================================
# EXTRACT FEATURES
# ==========================================

print("\nExtracting Spatial LBP training features...")

start_time = time.time()

spatial_train = extract_spatial_lbp(X_train)

print("\nExtracting Spatial LBP validation features...")

spatial_val = extract_spatial_lbp(X_val)

extraction_time = time.time() - start_time

print("\nTraining feature shape:", spatial_train.shape)
print("Validation feature shape:", spatial_val.shape)
print("Feature extraction time:", round(extraction_time, 2), "seconds")


# Save features
np.save(os.path.join(FEATURE_PATH, "spatial_lbp_train.npy"), spatial_train)
np.save(os.path.join(FEATURE_PATH, "spatial_lbp_validation.npy"), spatial_val)


# ==========================================
# MODEL 1: SPATIAL LBP + SVM
# ==========================================

print("\n===== MODEL 1: SPATIAL LBP + SVM =====")

svm_model = make_pipeline(
    StandardScaler(),
    LinearSVC(
        C=1.0,
        max_iter=5000,
        random_state=42,
        dual="auto"
    )
)

start_time = time.time()

svm_model.fit(spatial_train, y_train)

svm_training_time = time.time() - start_time

svm_predictions = svm_model.predict(spatial_val)

svm_accuracy = accuracy_score(y_val, svm_predictions)

print("\nSVM Validation Accuracy:", round(svm_accuracy * 100, 2), "%")
print("SVM Training Time:", round(svm_training_time, 2), "seconds")

print("\nSVM Classification Report:")
print(classification_report(y_val, svm_predictions, zero_division=0))

print("\nSVM Confusion Matrix:")
print(confusion_matrix(y_val, svm_predictions))

joblib.dump(
    svm_model,
    os.path.join(MODEL_PATH, "spatial_lbp_svm_model.pkl")
)


# ==========================================
# MODEL 2: SPATIAL LBP + RANDOM FOREST
# ==========================================

print("\n===== MODEL 2: SPATIAL LBP + RANDOM FOREST =====")

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

start_time = time.time()

rf_model.fit(spatial_train, y_train)

rf_training_time = time.time() - start_time

rf_predictions = rf_model.predict(spatial_val)

rf_accuracy = accuracy_score(y_val, rf_predictions)

print("\nRandom Forest Validation Accuracy:", round(rf_accuracy * 100, 2), "%")
print("Random Forest Training Time:", round(rf_training_time, 2), "seconds")

print("\nRandom Forest Classification Report:")
print(classification_report(y_val, rf_predictions, zero_division=0))

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_val, rf_predictions))

joblib.dump(
    rf_model,
    os.path.join(MODEL_PATH, "spatial_lbp_random_forest_model.pkl")
)


# ==========================================
# FINAL COMPARISON
# ==========================================

print("\n========== EXP-10 RESULTS ==========")

print(f"Spatial LBP + SVM: {svm_accuracy * 100:.2f}%")
print(f"Spatial LBP + Random Forest: {rf_accuracy * 100:.2f}%")

print("\nFeature extraction time:", round(extraction_time, 2), "seconds")
print("SVM training time:", round(svm_training_time, 2), "seconds")
print("RF training time:", round(rf_training_time, 2), "seconds")

print("\nEXP-10 completed successfully!")
