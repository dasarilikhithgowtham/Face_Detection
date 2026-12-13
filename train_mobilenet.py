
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

# Load FER-2013 data
print("Loading FER-2013 dataset...")

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))

X_val = np.load(os.path.join(DATA_DIR, "X_validation.npy"))
y_val = np.load(os.path.join(DATA_DIR, "y_validation.npy"))

print("Training:", X_train.shape)
print("Validation:", X_val.shape)

# Convert grayscale images to RGB and resize
def prepare_images(images):
    images = images.astype("float32")

    images = np.expand_dims(images, axis=-1)

    images = tf.image.resize(
        images,
        (96, 96)
    )

    images = tf.image.grayscale_to_rgb(images)

    images = tf.keras.applications.mobilenet_v2.preprocess_input(
        images
    )

    return images.numpy()


print("Preparing images for MobileNetV2...")

X_train = prepare_images(X_train)
X_val = prepare_images(X_val)

print("Prepared training:", X_train.shape)
print("Prepared validation:", X_val.shape)

# Load pretrained MobileNetV2
print("\nLoading ImageNet pretrained MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# Build transfer learning model
inputs = tf.keras.Input(shape=(96, 96, 3))

x = base_model(inputs, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(
    256,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    7,
    activation="softmax"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="FER_MobileNetV2"
)

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0005
    ),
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
        filepath="models/mobilenet_best.keras",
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

# Train
print("\nStarting EXP-09: MobileNetV2 Transfer Learning...")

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

# Validation predictions
print("\nEvaluating model...")

predictions = model.predict(
    X_val,
    batch_size=32,
    verbose=1
)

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
print("\n========== EXP-09 MOBILENETV2 RESULTS ==========")

print(f"Validation Accuracy: {accuracy * 100:.2f}%")
print(f"Training Time: {training_time:.2f} seconds")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(matrix)

# Save model separately
model.save("models/mobilenet_final.keras")

# Save results
with open(
    "results/exp09_mobilenet_results.txt",
    "w"
) as file:

    file.write("EXP-09: MobileNetV2 Transfer Learning\n")
    file.write("Pretrained weights: ImageNet\n")
    file.write("Input size: 96x96 RGB\n")
    file.write("Backbone: Frozen\n")
    file.write(f"Validation Accuracy: {accuracy * 100:.2f}%\n")
    file.write(f"Training Time: {training_time:.2f} seconds\n\n")

    file.write("Classification Report:\n")
    file.write(report)

    file.write("\nConfusion Matrix:\n")
    file.write(np.array2string(matrix))

print("\nMobileNetV2 model saved successfully!")
print("EXP-09 completed!")
