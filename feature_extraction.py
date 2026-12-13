
import os
import numpy as np
from skimage.feature import hog, local_binary_pattern

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "dataset", "processed")
FEATURE_DIR = os.path.join(BASE_DIR, "features")

os.makedirs(FEATURE_DIR, exist_ok=True)

# Load training, validation and test images
partitions = ["train", "validation", "test"]

# LBP configuration
RADIUS = 1
N_POINTS = 8 * RADIUS
METHOD = "uniform"

def extract_hog(images):
    features = []

    for image in images:
        feature = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )
        features.append(feature)

    return np.array(features, dtype=np.float32)


def extract_lbp(images):
    features = []

    for image in images:
        lbp_image = local_binary_pattern(
            image,
            N_POINTS,
            RADIUS,
            METHOD
        )

        hist, _ = np.histogram(
            lbp_image.ravel(),
            bins=np.arange(0, N_POINTS + 3),
            range=(0, N_POINTS + 2)
        )

        hist = hist.astype(np.float32)
        hist /= (hist.sum() + 1e-7)

        features.append(hist)

    return np.array(features, dtype=np.float32)


for partition in partitions:

    print(f"\nProcessing {partition} dataset...")

    X = np.load(
        os.path.join(DATA_DIR, f"X_{partition}.npy")
    )

    # Extract HOG features
    hog_features = extract_hog(X)

    # Extract LBP features
    lbp_features = extract_lbp(X)

    # Save extracted features
    np.save(
        os.path.join(FEATURE_DIR, f"hog_{partition}.npy"),
        hog_features
    )

    np.save(
        os.path.join(FEATURE_DIR, f"lbp_{partition}.npy"),
        lbp_features
    )

    print("HOG shape:", hog_features.shape)
    print("LBP shape:", lbp_features.shape)

print("\nFeature extraction completed successfully!")
