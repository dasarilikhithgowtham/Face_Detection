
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

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# EXP-12B: CNN V2 + CLASS-WEIGHTED LOSS
# ==========================================

print("\n===== EXP-12B: CNN V2 + CLASS-WEIGHTED LOSS =====")

tf.keras.utils.set_random_seed(42)

DATASET_PATH = "dataset/processed"
MODEL_PATH = "models"

os.makedirs(MODEL_PATH, exist_ok=True)

CLASS_NAMES = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral"
]

NUM_CLASSES = 7

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nLoading dataset...")

X_train = np.load(os.path.join(DATASET_PATH, "X_train.npy"))
y_train = np.load(os.path.join(DATASET_PATH, "y_train.npy"))

X_val = np.load(os.path.join(DATASET_PATH, "X_validation.npy"))
y_val = np.load(os.path.join(DATASET_PATH, "y_validation.npy"))

# Convert image data to float32 and normalize
X_train = X_train.astype("float32") / 255.0
X_val = X_val.astype("float32") / 255.0

# Add channel dimension if required
if X_train.ndim == 3:
    X_train = X_train[..., np.newaxis]

if X_val.ndim == 3:
    X_val = X_val[..., np.newaxis]

# Support either integer labels or one-hot labels
if y_train.ndim > 1 and y_train.shape[-1] == NUM_CLASSES:
    y_train_labels = np.argmax(y_train, axis=1)
    y_train_model = y_train.astype("float32")
    y_val_labels = (
        np.argmax(y_val, axis=1)
        if y_val.ndim > 1 and y_val.shape[-1] == NUM_CLASSES
        else y_val.reshape(-1).astype("int64")
    )
    loss_function = "categorical_crossentropy"
else:
    y_train_labels = y_train.reshape(-1).astype("int64")
    y_train_model = y_train_labels
    y_val_labels = y_val.reshape(-1).astype("int64")
    loss_function = "sparse_categorical_crossentropy"

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Training labels:", y_train_labels.shape)
print("Validation labels:", y_val_labels.shape)

# ==========================================
# 2. CALCULATE CLASS WEIGHTS
# ==========================================

print("\nCalculating class weights from training data...")

classes = np.unique(y_train_labels)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train_labels
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

print("\nClass weights:")

for class_id, weight in class_weights.items():
    print(f"{CLASS_NAMES[class_id]}: {weight:.4f}")

# ==========================================
# 3. BUILD ORIGINAL CNN V2
# ==========================================

print("\nBuilding CNN V2 model...")

def build_model():

    inputs = layers.Input(shape=(48, 48, 1))

    # Block 1
    x = layers.Conv2D(
        32, (3, 3), padding="same"
    )(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        32, (3, 3), padding="same"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 2
    x = layers.Conv2D(
        64, (3, 3), padding="same"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(
        64, (3, 3), padding="same"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.30)(x)

    # Block 3
    x = layers.Conv2D(
        128, (3, 3), padding="same"
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)

    # Classification head
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.40)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0003
        ),
        loss=loss_function,
        metrics=["accuracy"]
    )

    return model


model = build_model()

model.summary()

# ==========================================
# 4. CALLBACKS
# ==========================================

best_model_path = os.path.join(
    MODEL_PATH,
    "cnn_class_weights_best.keras"
)

final_model_path = os.path.join(
    MODEL_PATH,
    "cnn_class_weights_final.keras"
)

callbacks = [

    EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.00001,
        verbose=1
    ),

    ModelCheckpoint(
        best_model_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# ==========================================
# 5. TRAIN MODEL
# ==========================================

print("\nStarting EXP-12B training...")

start_time = time.time()

history = model.fit(
    X_train,
    y_train_model,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

training_time = time.time() - start_time

# ==========================================
# 6. SAVE FINAL MODEL
# ==========================================

model.save(final_model_path)

print("\nModels saved successfully!")

print("Best model:", best_model_path)
print("Final model:", final_model_path)

# ==========================================
# 7. VALIDATION EVALUATION
# ==========================================

print("\nEvaluating on validation dataset...")

predictions = model.predict(
    X_val,
    batch_size=32,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

accuracy = accuracy_score(y_val_labels, y_pred)

macro_precision = precision_score(
    y_val_labels,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_val_labels,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_val_labels,
    y_pred,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_val_labels,
    y_pred,
    average="weighted",
    zero_division=0
)

# ==========================================
# 8. PRINT RESULTS
# ==========================================

print("\n==========================================")
print("EXP-12B FINAL RESULTS")
print("==========================================")

print(f"Validation Accuracy : {accuracy * 100:.2f}%")
print(f"Macro Precision     : {macro_precision:.4f}")
print(f"Macro Recall        : {macro_recall:.4f}")
print(f"Macro F1-Score      : {macro_f1:.4f}")
print(f"Weighted F1-Score   : {weighted_f1:.4f}")
print(f"Training Time       : {training_time:.2f} seconds")

print("\nClassification Report:")

print(
    classification_report(
        y_val_labels,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_val_labels,
        y_pred,
        labels=list(range(NUM_CLASSES))
    )
)

print("\n===== EXP-12B COMPLETED SUCCESSFULLY! =====")
