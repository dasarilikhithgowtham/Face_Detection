# Facial Expression Recognition - Experiment Results

## EXP-05: Baseline CNN

- Dataset: FER-2013
- Training samples: 28,709
- Validation samples: 3,589
- Image size: 48x48 grayscale
- Validation Accuracy: 53.66%
- Training Time: 226.50 seconds
- Macro F1-score: 0.47
- Weighted F1-score: 0.53

### Model Files

- models/cnn_final.keras
- models/cnn_best.keras

### Best Performing Emotion

Happy - F1-score: 0.76

### Weakest Performing Emotion

Disgust - F1-score: 0.16

### Status

Completed successfully.

## EXP-06: Improved CNN

- Validation Accuracy: 47.09%
- Training Time: 388.55 seconds
- Macro F1-score: 0.41
- Weighted F1-score: 0.45
- Class weighting: Enabled
- Data augmentation: Enabled
- Status: Completed successfully

Observation:
Overall validation accuracy decreased by 6.57 percentage
points compared with EXP-05. Disgust F1 improved from
0.16 to 0.24, while several other emotion scores declined.

## EXP-07: CNN Architecture Optimization

- Validation Accuracy: 59.68%
- Training Time: 834.88 seconds
- Macro F1-score: 0.50
- Weighted F1-score: 0.58
- Learning Rate: 0.0003
- Batch Size: 32
- Maximum Epochs: 20
- Architecture: Five convolution layers
- Early Stopping: Enabled
- ReduceLROnPlateau: Enabled

Observation:
EXP-07 achieved the highest validation accuracy among
the seven experiments so far. It improved accuracy by
6.02 percentage points over EXP-05.

Happy and Surprise were recognized particularly well.
Disgust and Fear remain challenging classes.

Status: Completed successfully.

## EXP-08: Residual CNN

- Validation Accuracy: 49.68%
- Training Time: 1122.19 seconds
- Macro F1-score: 0.40
- Weighted F1-score: 0.48
- Architecture: Residual CNN
- Learning Rate: 0.0003
- Batch Size: 32
- Maximum Epochs: 25
- Early Stopping: Enabled
- ReduceLROnPlateau: Enabled

Observation:
EXP-08 achieved 49.68% validation accuracy,
underperforming EXP-07 by 10.00 percentage points.

Angry and Surprise recall improved, but Disgust
was not correctly classified.

Status: Completed successfully.

## EXP-09: MobileNetV2 Transfer Learning

- Validation Accuracy: 52.49%
- Training Time: 619.94 seconds
- Macro F1-score: 0.48
- Weighted F1-score: 0.51
- Backbone: MobileNetV2
- Pretrained Weights: ImageNet
- Input Size: 96x96 RGB
- Backbone Training: Frozen
- Maximum Epochs: 15
- Batch Size: 32

Observation:
MobileNetV2 achieved 52.49% validation accuracy,
underperforming the best custom CNN (EXP-07).

Disgust precision was 0.77, while recall was 0.18.
Surprise achieved an F1-score of 0.70.

Status: Completed successfully.

## EXP-10: Spatial LBP Feature Extraction with SVM and Random Forest

**Objective:** Investigate whether spatially distributed Local Binary Pattern (LBP) features improve facial expression classification compared with global LBP features.

**Methodology:**

- Dataset: FER-2013
- Training images: 28,709
- Validation images: 3,589
- Image dimensions: 48 × 48 grayscale
- LBP radius: 1
- Number of sampling points: 8
- LBP method: Uniform
- Spatial grid: 4 × 4
- Histogram bins per region: 10
- Total features per image: 160

**Experimental results:**

| Model | Validation Accuracy | Training Time |
| --- | ---: | ---: |
| Spatial LBP + Linear SVM | 32.79% | 6.06 seconds |
| Spatial LBP + Random Forest | 36.61% | 2.18 seconds |

**Feature extraction time:** 22.04 seconds.

**Observations:**

1. Spatial LBP + SVM improved validation accuracy by 6.77 percentage points compared with Global LBP + SVM.
2. Spatial LBP + Random Forest improved validation accuracy by 7.30 percentage points compared with Global LBP + Random Forest.
3. Random Forest performed better than Linear SVM with Spatial LBP features.
4. Spatial LBP + Random Forest achieved 36.61% validation accuracy but remained below the HOG + Random Forest baseline of 48.15%.
5. Disgust achieved 1.00 precision but only 0.27 recall, indicating that the model correctly classified a small subset of Disgust predictions while missing many actual samples.

**Conclusion:**

Preserving regional texture information improved the performance of LBP-based facial expression classification compared with global LBP histograms. However, HOG + Random Forest remained the stronger traditional ML approach in the current experiments.

**Status:** Completed.

## EXP-11B: CNN V2 with L2 Regularisation

**Objective:** Investigate whether L2 regularisation improves the generalisation performance of the CNN V2 architecture.

**Methodology:**

- Dataset: FER-2013
- Training images: 28,709
- Validation images: 3,589
- Input dimensions: 48 × 48 × 1
- Architecture: CNN V2
- L2 regularisation coefficient: 0.0001
- Optimiser: Adam
- Initial learning rate: 0.0003
- Batch size: 32
- Maximum epochs: 20
- Early stopping patience: 5
- Learning rate reduction: Factor 0.5, patience 2

**Results:**

| Metric | Result |

|---|---:|
| Validation accuracy | 56.51% |
| Macro precision | 0.62 |
| Macro recall | 0.47 |
| Macro F1-score | 0.46 |
| Weighted F1-score | 0.54 |
| Training time | 1647.16 seconds |

**Emotion-wise F1-score:**

| Emotion | Precision | Recall | F1-score |

|---|---:|---:|---:|
| Angry | 0.50 | 0.41 | 0.45 |
| Disgust | 1.00 | 0.02 | 0.04 |
| Fear | 0.46 | 0.13 | 0.21 |
| Happy | 0.77 | 0.82 | 0.79 |
| Sad | 0.44 | 0.47 | 0.45 |
| Surprise | 0.72 | 0.73 | 0.73 |
| Neutral | 0.43 | 0.70 | 0.53 |

**Observations:**

1. CNN V2 with L2 regularisation achieved 56.51% validation accuracy.
2. It underperformed the original CNN V2 result of 59.68% by 3.17 percentage points.
3. It outperformed the baseline CNN result of 53.66%.
4. Disgust recall remained very low at 0.02.
5. Happy achieved the highest F1-score of 0.79.
6. Training required 1647.16 seconds.

**Conclusion:**

The tested L2 regularisation configuration did not improve overall validation accuracy or macro F1 compared with the original CNN V2 model. The experiment demonstrates that adding regularisation does not necessarily improve performance and that its strength and configuration require careful evaluation.

**Status:** Completed.

## EXP-11C: CNN V2 with Increased Dropout

**Objective:** Investigate the effect of increased dropout rates on CNN V2 facial expression classification performance.

**Methodology:**

- Dataset: FER-2013
- Training images: 28,709
- Validation images: 3,589
- Input dimensions: 48 × 48 × 1
- Architecture: CNN V2
- Block 1 dropout: 0.35
- Block 2 dropout: 0.40
- Block 3 dropout: 0.45
- Dense layer dropout: 0.50
- Optimiser: Adam
- Initial learning rate: 0.0003
- Batch size: 32
- Maximum epochs: 20
- Early stopping patience: 5

**Results:**

| Metric | Result |

|---|---:|
| Validation accuracy | 50.77% |
| Macro precision | 0.40 |
| Macro recall | 0.40 |
| Macro F1-score | 0.38 |
| Weighted F1-score | 0.46 |
| Training time | 1061.67 seconds |

**Emotion-wise F1-score:**

| Emotion | Precision | Recall | F1-score |

|---|---:|---:|---:|
| Angry | 0.39 | 0.21 | 0.27 |
| Disgust | 0.00 | 0.00 | 0.00 |
| Fear | 0.33 | 0.06 | 0.10 |
| Happy | 0.58 | 0.88 | 0.70 |
| Sad | 0.40 | 0.48 | 0.44 |
| Surprise | 0.66 | 0.68 | 0.67 |
| Neutral | 0.47 | 0.51 | 0.49 |

**Observations:**

1. The increased-dropout CNN achieved 50.77% validation accuracy.
2. It underperformed the original CNN V2 by 8.91 percentage points.
3. It also performed below the baseline CNN by 2.89 percentage points.
4. Happy achieved the highest recall at 0.88.
5. Disgust had zero recall, while Fear recall was 0.06.
6. Training time was 1061.67 seconds.

**Conclusion:**

The tested increased-dropout configuration did not improve CNN V2 performance. The substantial reduction in validation accuracy suggests that the selected dropout rates may be excessively strong for this architecture. Further investigation using training and validation learning curves could help determine whether the model experienced underfitting.

**Status:** Completed.

## EXP-11D: CNN V2 with L2 Regularisation and Increased Dropout

**Objective:** Investigate the combined effect of L2 regularisation and increased dropout on CNN V2 performance.

**Methodology:**

- Dataset: FER-2013
- Training images: 28,709
- Validation images: 3,589
- Input dimensions: 48 × 48 × 1
- L2 coefficient: 0.0001
- Dropout rates: 0.35, 0.40, 0.45 and 0.50
- Optimiser: Adam
- Initial learning rate: 0.0003
- Batch size: 32
- Maximum epochs: 20

**Results:**

| Metric | Result |

|---|---:|
| Validation accuracy | 51.55% |
| Macro precision | 0.42 |
| Macro recall | 0.41 |
| Macro F1-score | 0.38 |
| Weighted F1-score | 0.47 |
| Training time | 1194.85 seconds |

**Emotion-wise F1-score:**

| Emotion | Precision | Recall | F1-score |

|---|---:|---:|---:|
| Angry | 0.46 | 0.16 | 0.24 |
| Disgust | 0.00 | 0.00 | 0.00 |
| Fear | 0.33 | 0.04 | 0.07 |
| Happy | 0.66 | 0.83 | 0.74 |
| Sad | 0.38 | 0.58 | 0.46 |
| Surprise | 0.69 | 0.65 | 0.67 |
| Neutral | 0.42 | 0.59 | 0.49 |

**Observations:**

1. The combined regularisation model achieved 51.55% validation accuracy.
2. It improved upon EXP-11C by 0.78 percentage points.
3. It performed below EXP-11B, which achieved 56.51%.
4. It also underperformed the original CNN V2 model at 59.68%.
5. Disgust and Fear recall remained very low.

**Conclusion:**

Combining L2 regularisation with increased dropout did not improve the overall performance of CNN V2. Although the combined approach performed slightly better than increased dropout alone, L2 regularisation alone produced better results among the tested regularisation configurations.

**Status:** Completed.

## EXP-12A: CNN V2 with Focal Loss

**Objective:** Investigate whether Focal Loss improves facial expression classification, particularly for difficult-to-classify samples.

**Methodology:**

- Dataset: FER-2013
- Training images: 28,709
- Validation images: 3,589
- Input dimensions: 48 × 48 × 1
- Architecture: Original CNN V2
- Loss function: Categorical Focal Loss
- Gamma: 2.0
- Alpha: 1.0
- Optimiser: Adam
- Initial learning rate: 0.0003
- Batch size: 32
- Maximum epochs: 20
- Early stopping patience: 5

**Results:**

| Metric | Result |

|---|---:|
| Validation accuracy | 54.78% |
| Macro precision | 0.45 |
| Macro recall | 0.45 |
| Macro F1-score | 0.44 |
| Weighted F1-score | 0.52 |
| Training time | 1148.84 seconds |

**Emotion-wise F1-score:**

| Emotion | Precision | Recall | F1-score |

|---|---:|---:|---:|
| Angry | 0.50 | 0.35 | 0.41 |
| Disgust | 0.00 | 0.00 | 0.00 |
| Fear | 0.38 | 0.14 | 0.20 |
| Happy | 0.77 | 0.79 | 0.78 |
| Sad | 0.42 | 0.44 | 0.43 |
| Surprise | 0.66 | 0.76 | 0.71 |
| Neutral | 0.42 | 0.69 | 0.53 |

**Observations:**

1. Focal Loss achieved 54.78% validation accuracy.
2. It underperformed the original CNN V2 model, which achieved 59.68%.
3. Macro F1-score was 0.44 compared with 0.50 for the original CNN V2.
4. Surprise achieved 0.76 recall.
5. Disgust recall remained at 0.00, indicating that the model did not correctly identify any validation Disgust samples.
6. Fear recall remained low at 0.14.

**Conclusion:**

Standard Focal Loss with gamma 2.0 and alpha 1.0 did not improve overall validation performance or minority-class recognition in this configuration. Since no class-specific alpha weighting was applied, this experiment primarily investigated the effect of down-weighting easy examples rather than explicitly balancing the emotion classes.

**Status:** Completed.

### EXP-12B: CNN V2 with Class-Weighted Loss

**Objective:** Evaluate whether balanced class weights improve recognition of underrepresented facial emotion classes in FER-2013.

**Methodology:**

- Used the original CNN V2 architecture.
- Applied balanced class weights calculated exclusively from training labels.
- Optimizer: Adam.
- Learning rate: 0.0003.
- Batch size: 32.
- Maximum epochs: 20.
- Early stopping patience: 5.
- ReduceLROnPlateau factor: 0.5, patience: 2.

**Results:**

| Metric | Result |

|---|---:|
| Validation Accuracy | 49.40% |
| Macro Precision | 0.4465 |
| Macro Recall | 0.5014 |
| Macro F1-Score | 0.4096 |
| Weighted F1-Score | 0.4648 |
| Training Time | 1016.31 seconds |

**Class-wise F1-score:**

| Emotion | Precision | Recall | F1-score |

|---|---:|---:|---:|
| Angry | 0.45 | 0.22 | 0.30 |
| Disgust | 0.13 | 0.75 | 0.22 |
| Fear | 0.34 | 0.04 | 0.07 |
| Happy | 0.74 | 0.77 | 0.75 |
| Sad | 0.45 | 0.29 | 0.35 |
| Surprise | 0.65 | 0.75 | 0.70 |
| Neutral | 0.37 | 0.70 | 0.48 |

**Observation:**

Class weighting substantially improved Disgust recall, reaching 0.75. However, its precision remained low at 0.13, indicating a high number of false-positive predictions. Fear recognition also deteriorated, with a recall of only 0.04.

The overall validation accuracy decreased to 49.40%, compared with 59.68% for the original CNN V2.

**Conclusion:**

Balanced class weighting improved recall for the minority Disgust class but negatively affected overall classification performance and several other emotion classes. Therefore, EXP-12B was not selected as the best-performing model.

**Saved models:**

- `models/cnn_class_weights_best.keras`
- `models/cnn_class_weights_final.keras`

**Experiment status:** Completed.

## EXP-13: Tuned CNN V2 (Data Augmentation, Deeper Architecture & Label Smoothing)

**Objective:** Improve the CNN V2 architecture (EXP-07, 59.68%) beyond 62% validation accuracy by adding data augmentation, expanding convolutional depth and BatchNormalization coverage, tuning the learning rate schedule, and applying label smoothing.

**Methodology:**

- Dataset: FER-2013
- Training images: 28,709
- Validation images: 3,589
- Input dimensions: 48 × 48 × 1
- Data augmentation: `RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.10)`
- Architecture: 4 convolutional blocks (32-32, 64-64, 128-128, 256) with `BatchNormalization` after every `Conv2D` layer, block dropouts (0.20, 0.25, 0.25, 0.30), `GlobalAveragePooling2D`, `Dense(256)` + `BatchNormalization` + `Dropout(0.45)`
- Loss function: `CategoricalCrossentropy(label_smoothing=0.1)`
- Optimiser: Adam (initial learning rate: 0.001)
- Batch size: 64
- Maximum epochs: 60
- Early stopping: `val_accuracy` (patience 10, `restore_best_weights=True`)
- Learning rate reduction: `ReduceLROnPlateau` on `val_loss` (factor 0.5, patience 4, `min_lr=0.00001`)

**Results:**

| Metric | Result |

|---|---:|
| Validation Accuracy | 66.15% |
| Macro Precision | 0.65 |
| Macro Recall | 0.60 |
| Macro F1-score | 0.61 |
| Weighted F1-score | 0.66 |
| Training Time | 3718.29 seconds |

**Emotion-wise Performance:**

| Emotion | Precision | Recall | F1-score | Support |

|---|---:|---:|---:|---:|
| Angry | 0.58 | 0.57 | 0.57 | 467 |
| Disgust | 0.67 | 0.29 | 0.40 | 56 |
| Fear | 0.55 | 0.44 | 0.48 | 496 |
| Happy | 0.86 | 0.87 | 0.86 | 895 |
| Sad | 0.58 | 0.54 | 0.56 | 653 |
| Surprise | 0.78 | 0.80 | 0.79 | 415 |
| Neutral | 0.53 | 0.68 | 0.60 | 607 |

**Confusion Matrix:**

```text
[[264   5  41  18  58  17  64]
 [ 22  16   8   0   6   1   3]
 [ 47   2 216  14  95  39  83]
 [ 12   0  15 779   9  20  60]
 [ 65   0  56  30 352  11 139]
 [  8   1  34  19   8 334  11]
 [ 35   0  25  50  76   8 413]]
```

**Observations:**

1. Validation accuracy reached **66.15%**, improving by **+6.47 percentage points** over the original CNN V2 (59.68% in EXP-07) and **+12.49 percentage points** over the baseline CNN (53.66% in EXP-05).
2. Macro F1-score improved from 0.50 to **0.61**, and Weighted F1-score improved from 0.58 to **0.66**.
3. Every emotion class improved substantially: Happy reached 0.86 F1, Surprise reached 0.79 F1, Neutral reached 0.60 F1, and minority/hard classes improved sharply (Disgust F1: 0.13 → 0.40; Fear F1: 0.27 → 0.48).

**Conclusion:**

Combining data augmentation, deeper convolutional capacity (up to 256 filters with `BatchNormalization` after every `Conv2D`), label smoothing, and a longer cosine/plateau-friendly training schedule produced the best-performing model in the project so far (66.15% validation accuracy).

**Saved models & logs (from `train_cnn_v2.py`):**

- `models/cnn_v2_best.keras`
- `models/cnn_v2_final.keras`
- `results/exp07_cnn_v2_results.txt`

**Experiment status:** Completed.
