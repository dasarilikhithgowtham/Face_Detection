
import os
import time
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# EXP-11D: CNN V2 + L2 + INCREASED DROPOUT
# ==========================================

print("\n===== EXP-11D: CNN V2 + L2 + DROPOUT =====")

tf.keras.utils.set_random_seed(42)

DATASET_PATH = "dataset/processed"
MODEL_PATH = "models"

os.makedirs(MODEL_PATH, exist_ok=True)

L2_VALUE = 0.0001

# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading dataset...")

X_train = np.load(os.path.join(DATASET_PATH, "X_train.npy"))
y_train = np.load(os.path.join(DATASET_PATH, "y_train.npy"))

X_val = np.load(os.path.join(DATASET_PATH, "X_validation.npy"))
y_val = np.load(os.path.join(DATASET_PATH, "y_validation.npy"))

X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0

X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# ==========================================
# BUILD MODEL
# ==========================================

def build_model():

    inputs = layers.Input(shape=(48, 48, 1))

    # Block 1
    x = layers.Conv2D(
        32, (3, 3), padding="same",
        kernel_regularizer=regularizers.l2(L2_VALUE)
    )(inputs)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        32, (3, 3), padding="same",
        kernel_regularizer=regularizers.l2(L2_VALUE)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)

    # Block 2
    x = layers.Conv2D(
        64, (3, 3), padding="same",
        kernel_regularizer=regularizers.l2(L2_VALUE)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        64, (3, 3), padding="same",
        kernel_regularizer=regularizers.l2(L2_VALUE)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.40)(x)

    # Block 3
    x = layers.Conv2D(
        128, (3, 3), padding="same",
        kernel_regularizer=regularizers.l2(L2_VALUE)
    )(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.45)(x)

    # Classifier
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(
        128,
        activation="relu",
        kernel_regularizer=regularizers.l2(L2_VALUE)
    )(x)

    x = layers.Dropout(0.50)(x)

    outputs = layers.Dense(7, activation="softmax")(x)

    return models.Model(inputs, outputs)


model = build_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# CALLBACKS
# ==========================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001
    ),

    ModelCheckpoint(
        "models/cnn_l2_dropout_best.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

# ==========================================
# TRAINING
# ==========================================

start_time = time.time()

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

training_time = time.time() - start_time

# ==========================================
# EVALUATION
# ==========================================

predictions = model.predict(X_val, verbose=0)

predicted_labels = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_val, predicted_labels)

print("\n===== EXP-11D RESULTS =====")

print("Validation Accuracy:", round(accuracy * 100, 2), "%")
print("Training Time:", round(training_time, 2), "seconds")

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        predicted_labels,
        target_names=[
            "Angry",
            "Disgust",
            "Fear",
            "Happy",
            "Sad",
            "Surprise",
            "Neutral"
        ],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predicted_labels))

# Save model
model.save("models/cnn_l2_dropout_final.keras")

print("\nEXP-11D completed successfully!")
