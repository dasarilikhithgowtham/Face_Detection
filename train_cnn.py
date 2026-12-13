
import os
import time
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# Load datasets
print("Loading FER-2013 dataset...")

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))

X_val = np.load(os.path.join(DATA_DIR, "X_validation.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_validation.npy"))

# Normalize images
X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0

# Add channel dimension
X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]

print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)

# Build CNN architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(48, 48, 1)),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(7, activation="softmax")
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Display architecture
model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(MODEL_DIR, "cnn_best.keras"),
        monitor="val_accuracy",
        save_best_only=True
    )
]

# Train model
print("\nTraining CNN...")
start_time = time.time()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

training_time = time.time() - start_time

# Evaluate validation dataset
print("\nEvaluating CNN...")

y_prob = model.predict(X_val, batch_size=64)
y_pred = np.argmax(y_prob, axis=1)

accuracy = accuracy_score(y_val, y_pred)

emotion_names = [
    "Angry", "Disgust", "Fear", "Happy",
    "Sad", "Surprise", "Neutral"
]

print("\n========== CNN RESULTS ==========")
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

# Save final model
model.save(os.path.join(MODEL_DIR, "cnn_final.keras"))

print("\nCNN model saved successfully!")
print("EXP-05 completed!")
