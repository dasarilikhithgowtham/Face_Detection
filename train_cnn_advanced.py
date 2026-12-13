
import os
import time
import numpy as np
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

# Normalize images
X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0

X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)

# Residual block
def residual_block(x, filters, stride=1):

    shortcut = x

    x = tf.keras.layers.Conv2D(
        filters, 3,
        strides=stride,
        padding="same",
        use_bias=False
    )(x)

    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)

    x = tf.keras.layers.Conv2D(
        filters, 3,
        padding="same",
        use_bias=False
    )(x)

    x = tf.keras.layers.BatchNormalization()(x)

    # Match shortcut dimensions when required
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv2D(
            filters, 1,
            strides=stride,
            padding="same",
            use_bias=False
        )(shortcut)

        shortcut = tf.keras.layers.BatchNormalization()(shortcut)

    x = tf.keras.layers.Add()([x, shortcut])
    x = tf.keras.layers.Activation("relu")(x)

    return x


# Build residual CNN
inputs = tf.keras.Input(shape=(48, 48, 1))

x = tf.keras.layers.Conv2D(
    32, 3, padding="same", use_bias=False
)(inputs)

x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Activation("relu")(x)

# Residual stages
x = residual_block(x, 32)
x = residual_block(x, 32)

x = residual_block(x, 64, stride=2)
x = residual_block(x, 64)

x = residual_block(x, 128, stride=2)
x = residual_block(x, 128)

# Classification head
x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(128, activation="relu")(x)
x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    7, activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs, name="FER_Residual_CNN")

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0003
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/cnn_advanced_best.keras",
        monitor="val_accuracy",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    )
]

# Training
print("\nStarting EXP-08: Residual CNN...")

start_time = time.time()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=25,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

training_time = time.time() - start_time

# Validation predictions
predictions = model.predict(X_val, verbose=1)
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
print("\n========== EXP-08 CNN RESULTS ==========")
print(f"Validation Accuracy: {accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(matrix)

# Save final model
model.save("models/cnn_advanced_final.keras")

# Save experiment report
with open(
    "results/exp08_cnn_advanced_results.txt", "w"
) as file:

    file.write("EXP-08: Residual CNN\n")
    file.write(f"Validation Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Training Time: {training_time:.2f} seconds\n\n")
    file.write("Classification Report:\n")
    file.write(report)
    file.write("\nConfusion Matrix:\n")
    file.write(np.array2string(matrix))

print("\nEXP-08 models and results saved successfully!")
print("EXP-08 completed!")
