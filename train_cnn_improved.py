
import os
import time
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Project paths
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

# Normalize images
X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0

X_train = np.expand_dims(X_train, axis=-1)
X_val = np.expand_dims(X_val, axis=-1)

# Calculate class weights using training labels only
classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("Class weights:", class_weights)

# Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomTranslation(0.05, 0.05)
], name="data_augmentation")

# Build improved CNN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(48, 48, 1)),

    data_augmentation,

    tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(7, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "cnn_improved_best.keras"),
        monitor="val_accuracy",
        save_best_only=True
    )
]

# Train
print("\nStarting EXP-06: Improved CNN...")
start_time = time.time()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=15,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

training_time = time.time() - start_time

# Evaluate using validation data
predictions = model.predict(X_val, verbose=1)
y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_val, y_pred)

print("\n========== EXP-06 CNN RESULTS ==========")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")

print("\nClassification Report:")
report = classification_report(
    y_val,
    y_pred,
    target_names=[
        "Angry", "Disgust", "Fear", "Happy",
        "Sad", "Surprise", "Neutral"
    ],
    zero_division=0
)
print(report)

print("\nConfusion Matrix:")
matrix = confusion_matrix(y_val, y_pred)
print(matrix)

# Save final model separately
model.save(os.path.join(MODEL_DIR, "cnn_improved_final.keras"))

# Save experiment metrics
with open(os.path.join(RESULT_DIR, "exp06_cnn_results.txt"), "w") as file:
    file.write("EXP-06: Improved CNN\n")
    file.write(f"Validation Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Training Time: {training_time:.2f} seconds\n\n")
    file.write("Classification Report:\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(np.array2string(matrix))

print("\nImproved CNN model saved successfully!")
print("EXP-06 completed!")
