# MediScan AI — Model Evaluation

## 1. Introduction

MediScan AI implements two experimental deep learning workflows:

1. Chest X-ray classification using a fine-tuned DenseNet121 model.
2. CT scan segmentation using a MONAI-based 3D U-Net.

This document describes the datasets, model configurations, experimental setup, recorded evaluation metrics, and limitations observed during development.

The results are reported to provide an honest assessment of the current implementation. Successful execution of the inference pipelines does not imply that the models have achieved clinically reliable performance.

## 2. Chest X-ray Classification

### 2.1 Objective

The classification task aims to categorize chest X-ray images into two classes:

- No Finding
- Pneumonia

The implementation uses a fine-tuned DenseNet121 architecture from Torchvision.

### 2.2 Dataset

The experiment uses a limited subset of the NIH ChestX-ray dataset.

The selected subset contains:

| Dataset Characteristic | Count |
|---|---:|
| Selected images | 2,065 |
| No Finding images | 2,000 |
| Pneumonia images | 65 |
| Unique patients with positive images | 48 |

The dataset is highly imbalanced, with substantially fewer Pneumonia images than No Finding images.

### 2.3 Dataset Splitting

A patient-level grouped splitting strategy was used to reduce the possibility of images from the same patient appearing across different dataset partitions.

| Partition | Images |
|---|---:|
| Training | 1,238 |
| Validation | 413 |
| Test | 414 |
| Total | 2,065 |

The split was stratified by patient grouping.

**Evaluation consideration:** The limited number of positive images and positive patients creates substantial uncertainty in the model's ability to generalize to unseen cases.

### 2.4 Model Architecture

**Model:** DenseNet121

DenseNet121 is a convolutional neural network architecture that uses dense connections between layers. Each layer receives feature maps from preceding layers, encouraging feature reuse and improving information flow.

The model was fine-tuned for the two-class classification task.

**Model checkpoint:**

`models/classification/densenet121_finetuned_best.pth`

### 2.5 Evaluation Result

The recorded validation result was:

| Metric | Result |
|---|---:|
| Validation AUC | 0.4833 |

The experiment also recorded the following mean predicted probabilities:

| Class | Mean Predicted Probability |
|---|---:|
| Positive samples | 0.1640 |
| Negative samples | 0.1665 |

The validation AUC of approximately 0.4833 indicates poor discrimination between the two classes in this experiment.

The mean predicted probabilities also show little separation between positive and negative samples.

### 2.6 Interpretation

The classification experiment demonstrates that the DenseNet121 inference and Grad-CAM visualization pipeline is integrated into the application.

However, the recorded validation performance is insufficient to establish reliable classification capability.

Potential contributing factors include:

- Severe class imbalance.
- Limited number of positive images.
- Limited number of positive patients.
- Dataset subset size.
- Potential dataset-specific biases.
- Model generalization limitations.

The application should therefore present predictions as experimental outputs rather than reliable medical findings.

## 3. CT Scan Segmentation

### 3.1 Objective

The segmentation workflow aims to generate voxel-level segmentation predictions from CT volumes.

The implementation uses a MONAI-based 3D U-Net architecture.

### 3.2 Dataset

The experiment uses the Medical Segmentation Decathlon Lung dataset, identified as Task06 Lung.

Dataset characteristics:

| Dataset Partition | Number of Volumes |
|---|---:|
| Training volumes | 63 |
| Test volumes | 32 |

The training volumes were divided into:

| Partition | Number of Volumes |
|---|---:|
| Training | 50 |
| Validation | 13 |

Patient-level uniqueness of the split was not confirmed in the recorded experiment.

### 3.3 Model Architecture

The segmentation model is a three-dimensional U-Net implemented using MONAI and PyTorch.

Recorded architecture configuration:

| Parameter | Configuration |
|---|---|
| Architecture | 3D U-Net |
| Framework | MONAI |
| Input | 3D CT volume patches |
| Output | Voxel-level segmentation |
| Channel configuration | 16, 32, 64, 128 |
| Strides | 2, 2, 2 |
| ROI size | 64 |
| Trainable parameters | 1,186,765 |

The training pipeline includes volume preprocessing and patch-based training components.

### 3.4 Baseline Evaluation

The recorded baseline full-volume validation metrics were:

| Metric | Result |
|---|---:|
| Dice Score | 0.005889 |
| Precision | 0.002991 |
| Recall | 0.189316 |
| Prediction-to-ground-truth ratio | 63.3x |

The baseline experiment showed substantial over-segmentation, with a very large number of predicted foreground voxels relative to the ground-truth foreground.

### 3.5 Experiment B

Experiment B used the experiment configuration identified as:

`foreground_dice_ce_exp1`

The checkpoint was saved successfully.

**Model checkpoint:**

`models/segmentation/best_model_foreground_dice_ce_exp1.pth`

The checkpoint also records the latest experiment state at:

`models/segmentation/latest_checkpoint_foreground_dice_ce_exp1.pth`

Recorded checkpoint information:

| Parameter | Value |
|---|---:|
| Experiment | foreground_dice_ce_exp1 |
| Epoch | 1 |
| Training Loss | 1.473373 |
| Learning Rate | 0.0001 |
| Validation Loss | Not recorded |

### 3.6 Experiment B Validation Results

| Metric | Result |
|---|---:|
| Validation Dice | 0.001176 |
| Global Dice | 0.001064 |
| Precision | 0.000595 |
| Recall | 0.242172 |
| False-positive voxels | 142,839,474 |
| False-negative voxels | 297,583 |

### 3.7 Interpretation

Experiment B completed its training workflow and generated model checkpoints.

However, its recorded validation metrics indicate extremely poor segmentation performance.

The Dice score is close to zero, and the extremely low precision indicates that a large proportion of predicted foreground voxels do not correspond to the ground-truth foreground.

Although recall increased relative to the recorded baseline, this did not translate into useful segmentation quality.

The generated masks contain substantial false-positive regions and should not be interpreted as reliable anatomical segmentations.

## 4. Comparison of Segmentation Experiments

| Metric | Recorded Baseline | Experiment B |
|---|---:|---:|
| Dice | 0.005889 | 0.001176 |
| Precision | 0.002991 | 0.000595 |
| Recall | 0.189316 | 0.242172 |

Experiment B showed higher recall but lower Dice and precision than the recorded baseline.

The results demonstrate that increasing foreground detection did not improve overall segmentation quality.

These experiments highlight the importance of evaluating multiple metrics rather than relying on a single measure.

## 5. Application-Level Inference Verification

Although model quality remains limited, the application-level inference workflows were tested.

### 5.1 Chest X-ray Workflow

The following operations were verified:

- Image upload through the frontend.
- Backend classification request.
- DenseNet121 inference.
- Class probability generation.
- Grad-CAM heatmap generation.
- Original image and overlay visualization.

### 5.2 CT Segmentation Workflow

The following operations were verified:

- Orthanc service startup.
- CT study import.
- Segmentation inference execution.
- Segmentation mask generation.
- CT viewer slice visualization.
- Segmentation overlay display.
- Prediction persistence.
- Audit event availability.

These checks establish that the software workflows execute. They do not establish clinical accuracy or model reliability.

## 6. Evaluation Limitations

The experiments have several important limitations.

### Classification

- Limited dataset subset.
- Severe class imbalance.
- Small number of positive patients.
- Poor validation AUC.
- Potential dataset-specific bias.
- No demonstrated clinical generalization.

### Segmentation

- Very low Dice scores.
- Extremely low precision.
- High false-positive voxel count.
- Limited training and validation volumes.
- Limited experimental training.
- No confirmed patient-level uniqueness for the segmentation split.

### Evaluation Methodology

- The recorded metrics reflect the specific experimental configurations and dataset subsets.
- The test set was inspected during model iteration, so it should not be treated as a fully independent final evaluation.
- Further experimentation and independent validation would be required to assess generalization.

## 7. Conclusion

The MediScan AI experiments demonstrate the implementation and integration of two medical imaging deep learning workflows.

The DenseNet121 classification pipeline successfully produces predictions and Grad-CAM visualizations, while the MONAI 3D U-Net pipeline executes CT segmentation and produces masks for visualization.

However, the recorded validation metrics show that both models require substantial improvement.

The current project should therefore be evaluated as an educational engineering prototype demonstrating medical imaging workflows, rather than as a clinically effective AI system.