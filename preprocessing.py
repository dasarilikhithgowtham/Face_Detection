
import os
import numpy as np
import pandas as pd

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset paths
CSV_PATH = os.path.join(
    BASE_DIR, "dataset", "raw", "fer2013.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "dataset", "processed"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load dataset
data = pd.read_csv(CSV_PATH)

# Convert pixel strings into image arrays
pixels = np.array([
    np.fromstring(row, sep=" ", dtype=np.uint8)
    for row in data["pixels"]
])

# Verify image dimensions
if pixels.shape[1] != 2304:
    raise ValueError("Unexpected image dimensions!")

# Reshape into 48x48 images
images = pixels.reshape(-1, 48, 48)

# Extract emotion labels
labels = data["emotion"].to_numpy(dtype=np.int64)

# Extract original dataset partitions
usage = data["Usage"].to_numpy()

partitions = {
    "Training": "train",
    "PublicTest": "validation",
    "PrivateTest": "test"
}

# Save each partition separately
for original_name, file_name in partitions.items():

    mask = usage == original_name

    X = images[mask]
    y = labels[mask]

    np.save(
        os.path.join(OUTPUT_DIR, f"X_{file_name}.npy"),
        X
    )

    np.save(
        os.path.join(OUTPUT_DIR, f"y_{file_name}.npy"),
        y
    )

    print(f"{file_name}:")
    print("Images:", X.shape)
    print("Labels:", y.shape)
    print()

print("Preprocessing completed successfully!")
