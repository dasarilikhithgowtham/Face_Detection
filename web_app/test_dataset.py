
import os
import numpy as np

DATA_DIR = r"M:\SEM -3\IAM\Face_Detection\dataset\processed"

files = [
    "X_train.npy",
    "y_train.npy",
    "X_validation.npy",
    "y_validation.npy",
    "X_test.npy",
    "y_test.npy"
]

for file in files:
    path = os.path.join(DATA_DIR, file)

    if os.path.exists(path):
        data = np.load(path)
        print(f"{file}: {data.shape}, {data.dtype}")
    else:
        print(f"MISSING: {file}")
