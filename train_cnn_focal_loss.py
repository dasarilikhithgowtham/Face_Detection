
import os
import time
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, models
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
# EXP-12A: CNN V2 + FOCAL LOSS
# ==========================================

print("\n===== EXP-12A: CNN V2 + FOCAL LOSS =====")

tf.keras.utils.set_random_seed(42)

DATASET_PATH = "dataset/processed"
MODEL_PATH = "models"

os.makedirs(MODEL_PATH, exist_ok=True)

GAMMA = 2.0
ALPHA = 1.0


# ==========================================
# FOCAL LOSS FUNCTION
# ==========================================

def categorical_focal_loss(gamma=2.0, alpha=1.0):

    def loss_function(y_true, y_pred):

        y_true = tf.cast(y_true, tf.int32)
        y_true = tf.reshape(y_true, [-1])

        y_true_one_hot = tf.one_hot(y_true, depth=7)

        y_pred = tf.clip_by_value(
            y_pred,
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon()
        )

        cross_entropy = -y_true_one_hot * tf.math.log(y_pred)

        focal_weight = tf.pow(
            1.0 - y_pred,
            gamma
        )

        loss = alpha * focal_weight * cross_entropy

        return tf.reduce_sum(loss, axis=1)

    return loss_function


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading FER-2013 dataset...")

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
# BUILD ORIGINAL CNN V2 ARCHITECTURE
# ==========================================

def build_model():

    inputs = layers.Input(shape=(48, 48, 1))

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(32, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.30)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)

    # Classifier
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(7, activation="softmax")(x)

    return models.Model(inputs, outputs)


model = build_model()


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0003
    ),
    loss=categorical_focal_loss(
        gamma=GAMMA,
        alpha=ALPHA
    ),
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
        "models/cnn_focal_best.keras",
        monitor="val_loss",
        save_best_only=True
    )
]


# ==========================================
# TRAINING
# ==========================================

print("\nStarting Focal Loss training...")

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

print("\nEvaluating model...")

predictions = model.predict(X_val, verbose=0)

predicted_labels = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_val, predicted_labels)

print("\n===== EXP-12A RESULTS =====")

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


# ==========================================
# SAVE MODEL
# ==========================================

model.save("models/cnn_focal_final.keras")

print("\nEXP-12A completed successfully!")
