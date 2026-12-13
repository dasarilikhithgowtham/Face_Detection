# Real-Time Facial Expression Recognition (FER-2013)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-3.15-D00000?logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end experimental study and real-time facial expression recognition system built on the **FER-2013** dataset (`35,887` grayscale $48 \times 48$ images across **7 emotions**: *Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral*).

The project systematically benchmarks **classical machine learning** (HOG, Global LBP, Spatial LBP + Linear SVM / Random Forest) against **deep learning** (Baseline CNN, Residual CNN, MobileNetV2 Transfer Learning, Regularization/Loss ablations, and a Tuned 4-Block CNN V2), achieving **66.15% validation accuracy** and **67.23% unseen test accuracy**, deployed in a real-time OpenCV webcam application.

---

## Key Highlights

- **Champion Model (`models/cnn_v2_best.keras`)**:
  - **Validation Accuracy (`PublicTest`, 3,589 images)**: **66.15%** (Macro F1: `0.61`, Weighted F1: `0.66`)
  - **Unseen Test Accuracy (`PrivateTest`, 3,589 images)**: **67.23%** (Macro F1: `0.64`, Weighted F1: `0.67`)
- **13+ Structured Experiments**: Full comparison across classical descriptors, custom CNNs, Residual CNN, MobileNetV2, L2/Dropout ablations, Focal Loss, Class Weighting, and Label Smoothing.
- **Real-Time Webcam Inference**: OpenCV Haar Cascade face detection + live emotion & confidence overlay (`web_app/app.py`), verified for 100% preprocessing parity (`20/20` match, `7.15e-07` max probability diff).

---

## System Block Diagram & CNN Architecture

### Complete System Workflow
![System Block Diagram](results/system_block_diagram.png)

### Final Tuned CNN V2 Architecture (EXP-13)
![Tuned CNN V2 Architecture](results/cnn_architecture_diagram.png)

---

## Experimental Benchmark (FER-2013 Validation Set)

| Exp ID | Paradigm | Model / Configuration | Val Accuracy | Macro F1 | Weighted F1 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **EXP-01** | Machine Learning | HOG + Linear SVM | 44.02% | 0.38 | 0.42 |
| **EXP-02** | Machine Learning | HOG + Random Forest | 48.15% | 0.46 | 0.47 |
| **EXP-03** | Machine Learning | Global LBP + Linear SVM | 26.02% | 0.11 | 0.15 |
| **EXP-04** | Machine Learning | Global LBP + Random Forest | 29.31% | 0.30 | 0.29 |
| **EXP-10A** | Machine Learning | Spatial LBP ($4\times4$) + Linear SVM | 32.79% | — | — |
| **EXP-10B** | Machine Learning | Spatial LBP ($4\times4$) + Random Forest | 36.61% | — | — |
| **EXP-05** | Deep Learning | Baseline 3-Block CNN | 53.66% | 0.47 | 0.53 |
| **EXP-06** | Deep Learning | Improved CNN (Aug + Class Weights) | 47.09% | 0.41 | 0.45 |
| **EXP-07** | Deep Learning | CNN V2 (5 Conv, `lr=0.0003`, 20 epochs) | 59.68% | 0.50 | 0.58 |
| **EXP-08** | Deep Learning | Residual CNN (Skip Connections) | 49.68% | 0.40 | 0.48 |
| **EXP-09** | Deep Learning | MobileNetV2 (Frozen ImageNet, $96\times96$) | 52.49% | 0.48 | 0.51 |
| **EXP-11B** | Deep Learning | CNN V2 + L2 Regularization (`1e-4`) | 56.51% | 0.46 | 0.54 |
| **EXP-11C** | Deep Learning | CNN V2 + High Dropout (`0.35–0.50`) | 50.77% | 0.38 | 0.46 |
| **EXP-11D** | Deep Learning | CNN V2 + L2 + High Dropout | 51.55% | 0.38 | 0.47 |
| **EXP-12A** | Deep Learning | CNN V2 + Focal Loss ($\gamma=2.0$) | 54.78% | 0.44 | 0.52 |
| **EXP-12B** | Deep Learning | CNN V2 + Balanced Class Weights | 49.40% | 0.41 | 0.46 |
| **EXP-13** | **Deep Learning** | **Tuned CNN V2 (Aug + 4-Block + Label Smoothing)** | **66.15%** | **0.61** | **0.66** |

> Detailed experiment logs and observations are documented in [`experiment_results.md`](experiment_results.md).

---

## Final Model Results (Validation & Unseen Test)

| Emotion | Val Precision | Val Recall | Val F1 | Test Precision | Test Recall | Test F1 | Test Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Angry** | 0.58 | 0.57 | 0.57 | 0.62 | 0.58 | 0.60 | 491 |
| **Disgust** | 0.67 | 0.29 | 0.40 | 0.72 | 0.42 | 0.53 | 55 |
| **Fear** | 0.55 | 0.44 | 0.48 | 0.55 | 0.44 | 0.49 | 528 |
| **Happy** | 0.86 | 0.87 | 0.86 | 0.88 | 0.90 | 0.89 | 879 |
| **Sad** | 0.58 | 0.54 | 0.56 | 0.53 | 0.51 | 0.52 | 594 |
| **Surprise** | 0.78 | 0.80 | 0.79 | 0.78 | 0.76 | 0.77 | 416 |
| **Neutral** | 0.53 | 0.68 | 0.60 | 0.58 | 0.74 | 0.65 | 626 |
| **Overall / Weighted** | **66.15%** | **0.66** | **0.66** | **67.23%** | **0.67** | **0.67** | **3,589** |

![Normalized Confusion Matrix](results/cnn_v2_confusion_matrix_normalized.png)

---

## Repository Structure

```text
Face_Detection/
├── dataset/
│   ├── raw/                  # Place fer2013.csv here (excluded from Git due to >100 MB size)
│   ├── processed/            # Generated X_train/val/test.npy & y_train/val/test.npy
│   └── samples/              # Sample face grid (sample_faces.png)
├── features/                 # Extracted HOG, Global LBP, Spatial LBP .npy arrays
├── models/                   # Saved .keras CNN models (cnn_v2_best.keras, etc.)
├── results/                  # Confusion matrices, CSV reports, diagrams, and experiment logs
├── web_app/
│   ├── app.py                # Real-time webcam emotion recognition app (OpenCV + CNN V2)
│   ├── check_app_preprocessing.py
│   ├── evaluate_full_validation.py
│   ├── make_publication_matrices.py
│   └── save_evaluation_outputs.py
├── preprocessing.py          # Converts fer2013.csv into Train/Val/Test .npy splits
├── feature_extraction.py     # Extracts HOG & Global LBP features
├── train_cnn_v2.py           # Trains the champion Tuned CNN V2 (EXP-13)
├── test_random_image.py      # Picks a random test image & displays Original vs. Predicted
├── main.py                   # Alternative DeepFace live webcam baseline
├── experiment_results.md     # Full experiment log (EXP-05 through EXP-13)
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/dasarilikhithgowtham/Face_Detection.git
cd Face_Detection
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Live Webcam Emotion Recognition
Uses the pre-included `models/cnn_v2_best.keras` model (no dataset download needed to run inference):
```bash
python web_app/app.py
```
Press **`Q`** or **`Esc`** in the video window to quit.

### 3. Re-train or Evaluate (Requires FER-2013 Dataset)
Download `fer2013.csv` from Kaggle into `dataset/raw/fer2013.csv`, then run:
```bash
python preprocessing.py                      # Prepare Train/Val/Test .npy files
python train_cnn_v2.py                       # Train Tuned CNN V2 (EXP-13)
python web_app/save_evaluation_outputs.py    # Export CSV report & confusion matrix
python web_app/make_publication_matrices.py  # Generate 300 DPI count & normalized matrices
python test_random_image.py                  # Visual test on a random X_test.npy sample
```

---

## Author

**Dasari Likhith Gowtham**  
GitHub: [@dasarilikhithgowtham](https://github.com/dasarilikhithgowtham)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
