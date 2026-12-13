
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

file_path = os.path.join(
    BASE_DIR, "dataset", "raw", "fer2013.csv"
)

data = pd.read_csv(file_path)

emotion_names = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

fig, axes = plt.subplots(1, 7, figsize=(16, 4))

for emotion, ax in enumerate(axes):
    sample = data[data["emotion"] == emotion].iloc[0]

    pixels = np.fromstring(sample["pixels"], sep=" ")
    image = pixels.reshape(48, 48)

    ax.imshow(image, cmap="gray")
    ax.set_title(emotion_names[emotion])
    ax.axis("off")

plt.tight_layout()

output_path = os.path.join(
    BASE_DIR, "dataset", "samples", "sample_faces.png"
)

plt.savefig(output_path)
plt.show()

print("Sample images saved successfully!")
print(output_path)
