
import pandas as pd
import os

# Dataset location
file_path = "dataset/raw/fer2013.csv"

# Check if file exists
if not os.path.exists(file_path):
    print("Dataset file not found!")
    exit()

# Load dataset
df = pd.read_csv(file_path)

print("\n========== DATASET INFORMATION ==========")

print("\nTotal images:", len(df))

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

# Emotion labels
emotion_names = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral"
}

if "emotion" in df.columns:
    print("\nEmotion distribution:")
    print(df["emotion"].value_counts().sort_index().rename(index=emotion_names))

if "Usage" in df.columns:
    print("\nDataset partitions:")
    print(df["Usage"].value_counts())

if "pixels" in df.columns:
    print("\nPixels per image:")
    print(df["pixels"].iloc[0].count(" ") + 1)

print("\nDataset inspection completed!")
