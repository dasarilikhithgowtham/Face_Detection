import os
import time
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Paths
DATA_DIR = "dataset/processed"
MODEL_DIR = "models"
RESULT_DIR = "results"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# Load dataset
print("Loading FER-2013 dataset...")

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))

X_val = np.load(os.path.join(DATA_DIR, "X_validation.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_validation.npy"))

# Normalize
X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0

X_train = np.expand_dims(X_train, axis=-1)
X_val = np.expand_dims(X_val, axis=-1)

# One-hot encode labels for label smoothing
y_train_cat = tf.keras.utils.to_categorical(y_train, num_classes=7)
y_val_cat = tf.keras.utils.to_categorical(y_val, num_classes=7)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

# Build CNN architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(48, 48, 1)),

    # Data augmentation (active during training only)
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),

    # Convolution block 1
    tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.20),

    # Convolution block 2
    tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25),

    # Convolution block 3
    tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25),

    # Convolution block 4
    tf.keras.layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.30),

    # Classification head
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.45),
    tf.keras.layers.Dense(7, activation="softmax")
])

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=["accuracy"]
)

model.summary()

best_model_path = os.path.join(MODEL_DIR, "cnn_v2_best.keras")

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=best_model_path,
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001,
        verbose=1
    )
]

# Training
print("\nStarting EXP-07: CNN Architecture Optimization...")

start_time = time.time()

history = model.fit(
    X_train,
    y_train_cat,
    validation_data=(X_val, y_val_cat),
    epochs=60,
    batch_size=64,
    callbacks=callbacks,
    verbose=1
)

training_time = time.time() - start_time

# Load best checkpoint for evaluation
best_model = tf.keras.models.load_model(best_model_path)

# Validation
predictions = best_model.predict(X_val, batch_size=64, verbose=1)
y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_val, y_pred)

class_names = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad", "Surprise", "Neutral"
]

report = classification_report(
    y_val,
    y_pred,
    target_names=class_names,
    zero_division=0
)

matrix = confusion_matrix(y_val, y_pred)

# Display results
print("\n========== EXP-07 CNN RESULTS ==========")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(matrix)

# Save final model separately
model.save(
    os.path.join(MODEL_DIR, "cnn_v2_final.keras")
)

# Save results
with open(
    os.path.join(RESULT_DIR, "exp07_cnn_v2_results.txt"),
    "w"
) as file:
    file.write("EXP-07: CNN Architecture Optimization\n")
    file.write(f"Validation Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Training Time: {training_time:.2f} seconds\n\n")
    file.write("Classification Report:\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(np.array2string(matrix))

# Plot Training vs Validation Accuracy
plt.figure(figsize=(10, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig(
    os.path.join(RESULT_DIR, "cnn_v2_accuracy_graph.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# Plot Training vs Validation Loss
plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig(
    os.path.join(RESULT_DIR, "cnn_v2_loss_graph.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.show()

print("\nEXP-07 model and results saved successfully!")