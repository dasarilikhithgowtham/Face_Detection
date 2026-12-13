
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = r"M:\SEM -3\IAM\Face_Detection"

DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results", "cnn")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 7

# FER-2013 original label mapping
CLASS_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

np.random.seed(42)
tf.random.set_seed(42)


# ==========================================
# 2. LOAD EXISTING PROCESSED DATASET
# ==========================================

print("Loading FER-2013 dataset...")

X_train = np.load(
    os.path.join(DATA_DIR, "X_train.npy")
)

y_train = np.load(
    os.path.join(DATA_DIR, "y_train.npy")
)

X_val = np.load(
    os.path.join(DATA_DIR, "X_validation.npy")
)

y_val = np.load(
    os.path.join(DATA_DIR, "y_validation.npy")
)

X_test = np.load(
    os.path.join(DATA_DIR, "X_test.npy")
)

y_test = np.load(
    os.path.join(DATA_DIR, "y_test.npy")
)


# ==========================================
# 3. DATA PREPROCESSING
# ==========================================

# Convert grayscale images into 4D format
# (samples, height, width, channels)

if X_train.ndim == 3:
    X_train = np.expand_dims(X_train, axis=-1)
    X_val = np.expand_dims(X_val, axis=-1)
    X_test = np.expand_dims(X_test, axis=-1)

# Convert pixel values into float
X_train = X_train.astype("float32")
X_val = X_val.astype("float32")
X_test = X_test.astype("float32")

# Normalize pixel values
if X_train.max() > 1.0:
    X_train /= 255.0
    X_val /= 255.0
    X_test /= 255.0

# Convert one-hot labels to integer labels if needed
if y_train.ndim > 1:
    y_train = np.argmax(y_train, axis=1)
    y_val = np.argmax(y_val, axis=1)
    y_test = np.argmax(y_test, axis=1)

y_train = y_train.astype("int32")
y_val = y_val.astype("int32")
y_test = y_test.astype("int32")

print("\nDataset Shapes:")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nPreprocessing completed!")


# ==========================================
# 4. BUILD CNN MODEL
# ==========================================

model = models.Sequential([

    layers.Input(shape=(48, 48, 1)),

    # Data augmentation
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),

    # Convolution Block 1
    layers.Conv2D(
        32, (3, 3),
        padding="same",
        activation="relu"
    ),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Convolution Block 2
    layers.Conv2D(
        64, (3, 3),
        padding="same",
        activation="relu"
    ),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Convolution Block 3
    layers.Conv2D(
        128, (3, 3),
        padding="same",
        activation="relu"
    ),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.30),

    # Feature aggregation
    layers.GlobalAveragePooling2D(),

    # Fully connected layer
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.40),

    # Output layer
    layers.Dense(NUM_CLASSES, activation="softmax")
])

model.summary()


# ==========================================
# 5. COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# 6. CALLBACKS
# ==========================================

checkpoint = callbacks.ModelCheckpoint(
    filepath=os.path.join(
        MODEL_DIR,
        "cnn_best_model.keras"
    ),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stop = callbacks.EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.00001,
    verbose=1
)


# ==========================================
# 7. TRAIN CNN MODEL
# ==========================================

print("\nStarting CNN Training...")

history = model.fit(
    X_train,
    y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val),
    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ],
    verbose=1
)


# ==========================================
# 8. LOAD BEST MODEL
# ==========================================

best_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "cnn_best_model.keras")
)


# ==========================================
# 9. TEST MODEL
# ==========================================

print("\nEvaluating CNN Model...")

test_loss, test_accuracy = best_model.evaluate(
    X_test,
    y_test,
    verbose=1
)

predictions = best_model.predict(
    X_test,
    batch_size=BATCH_SIZE
)

y_pred = np.argmax(predictions, axis=1)

print("\n========== CNN RESULTS ==========")

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# ==========================================
# 10. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=list(range(NUM_CLASSES))
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("CNN - FER2013 Confusion Matrix")
plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "confusion_matrix.png")
)

plt.show()


# ==========================================
# 11. TRAINING ACCURACY GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "accuracy_graph.png")
)

plt.show()


# ==========================================
# 12. TRAINING LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(RESULT_DIR, "loss_graph.png")
)

plt.show()


# ==========================================
# 13. SAVE FINAL RESULTS
# ==========================================

model.save(
    os.path.join(MODEL_DIR, "cnn_final_model.keras")
)

np.save(
    os.path.join(RESULT_DIR, "cnn_predictions.npy"),
    y_pred
)

np.save(
    os.path.join(RESULT_DIR, "cnn_test_labels.npy"),
    y_test
)

np.save(
    os.path.join(RESULT_DIR, "cnn_test_probabilities.npy"),
    predictions
)

print("\nCNN Training and Evaluation Completed!")
print("Best Model:", os.path.join(
    MODEL_DIR, "cnn_best_model.keras"
))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")
