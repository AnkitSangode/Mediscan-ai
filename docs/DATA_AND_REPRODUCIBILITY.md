# MediScan AI — Data and Reproducibility

## 1. Introduction

MediScan AI uses medical imaging datasets to develop and evaluate two experimental deep learning workflows:

- Chest X-ray classification using NIH ChestX-ray data.
- CT scan segmentation using the Medical Segmentation Decathlon Lung dataset.

This document describes the datasets, preprocessing and splitting strategy, model artifact management, and the requirements for reproducing the experiments.

The original medical imaging datasets are not included in the Git repository because of their size.

## 2. Dataset Overview

### 2.1 NIH ChestX-ray Dataset

The NIH ChestX-ray dataset was used for the chest X-ray classification experiment.

The classification task uses two categories:

- No Finding
- Pneumonia

The experiment used a selected subset of the available data rather than the complete dataset.

Recorded subset statistics:

| Characteristic | Count |
|---|---:|
| Selected images | 2,065 |
| No Finding images | 2,000 |
| Pneumonia images | 65 |
| Unique patients with positive images | 48 |

The selected dataset is highly imbalanced, with substantially fewer Pneumonia images than No Finding images.

### 2.2 Medical Segmentation Decathlon — Task06 Lung

The Medical Segmentation Decathlon Lung dataset was used for the CT segmentation experiment.

Recorded dataset statistics:

| Partition | Number of Volumes |
|---|---:|
| Training volumes | 63 |
| Test volumes | 32 |

The training volumes were divided into:

| Partition | Number of Volumes |
|---|---:|
| Training | 50 |
| Validation | 13 |

The dataset provides volumetric medical imaging data for experimentation with three-dimensional segmentation models.

Patient-level uniqueness of the recorded segmentation split was not confirmed.

## 3. Data Organization

The project maintains original datasets separately from source code and model artifacts.

A simplified data organization is:

```text
data/
├── raw/
│   ├── nih-chest-xray/
│   │   └── images/
│   │       └── extracted/
│   │
│   └── medical-segmentation-decathlon/
│       └── Task06_Lung/
│
└── processed/
    ├── classification/
    └── segmentation/
```

The exact contents of the processed directories depend on the preprocessing and experiment scripts.

Original datasets are excluded from ordinary Git tracking.

## 4. Data Preprocessing

### 4.1 Chest X-ray Classification

The classification workflow prepares chest X-ray images for DenseNet121 inference and training.

The preprocessing pipeline is responsible for preparing image inputs in the format expected by the model.

The selected images are assigned to training, validation, and test partitions using patient grouping.

The recorded split is:

| Partition | Images |
|---|---:|
| Training | 1,238 |
| Validation | 413 |
| Test | 414 |

The grouped splitting strategy is intended to reduce patient overlap between partitions.

### 4.2 CT Volume Processing

The segmentation workflow processes three-dimensional CT volumes using the implemented medical image preprocessing pipeline.

The segmentation experiments include:

- Volumetric data loading.
- Volume preprocessing.
- Patch-based training components.
- Foreground-aware patch sampling.
- Preparation of inputs for MONAI 3D U-Net inference.

The recorded patch-based configuration uses a region of interest (ROI) size of 64.

## 5. Dataset Splitting and Evaluation Considerations

Dataset splitting is important for evaluating whether a model can generalize beyond the images used during training.

For chest X-ray classification, patient-level grouping was used when creating the recorded dataset partitions.

For CT segmentation, 50 training volumes and 13 validation volumes were used from the 63 training volumes.

Patient-level uniqueness of the CT split was not confirmed and should therefore not be assumed.

The classification test set was inspected during model iteration. Consequently, it should not be considered a fully independent final evaluation set.

These considerations should be taken into account when interpreting the reported metrics.

## 6. Model Artifact Management with DVC

Data Version Control (DVC) is used to track trained model artifacts.

The project uses DVC to maintain metadata about the model directory rather than committing large checkpoint files directly to Git.

The repository contains:

```text
models.dvc
```

The tracked model directory includes six model artifacts.

The recorded DVC metadata includes:

| Property | Value |
|---|---:|
| Tracked files | 6 |
| Total tracked artifact size | 114,090,854 bytes |
| Tracking mechanism | DVC |
| Remote storage | Not configured |

The DVC metadata file identifies the tracked directory and its content hash.

### 6.1 Model Checkpoints

Important model artifacts include:

**Chest X-ray classification**

```text
models/classification/
└── densenet121_finetuned_best.pth
```

**CT segmentation**

```text
models/segmentation/
├── best_model_foreground_dice_ce_exp1.pth
└── latest_checkpoint_foreground_dice_ce_exp1.pth
```

The repository's DVC metadata tracks the model directory rather than individual checkpoint files through ordinary Git.

### 6.2 DVC Remote Storage

A DVC remote has not been configured for the current project.

Consequently:

- Git contains the DVC tracking metadata.
- Model artifacts are available in the local DVC cache.
- A fresh Git clone does not automatically retrieve the model files.
- Reproducing inference requires access to the corresponding model artifacts.

The current project therefore demonstrates local DVC artifact tracking, not remote model artifact distribution.

## 7. Git and Data Management

Git is used to version application source code and project configuration.

Large datasets and model artifacts are handled separately.

The project excludes the following from ordinary Git tracking:

- Original medical imaging datasets.
- Generated model files tracked through DVC.
- Python virtual environments.
- Frontend dependency directories.
- Local environment configuration.
- Local database files.
- Temporary processing artifacts.

Sensitive environment configuration should remain outside source control.

## 8. Reproducing the Development Environment

### 8.1 Prerequisites

Install:

- Python 3.12.
- uv.
- Node.js and npm.
- Docker Desktop.
- Git.
- DVC through the project's Python dependencies.

### 8.2 Clone the Repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd mediscan-ai
```

### 8.3 Install Backend Dependencies

```powershell
uv sync
```

### 8.4 Install Frontend Dependencies

```powershell
cd frontend
npm install
cd ..
```

### 8.5 Restore Model Artifacts

The model directory is tracked using DVC.

Check the DVC installation:

```powershell
uv run dvc --version
```

Inspect DVC tracking status:

```powershell
uv run dvc status
```

The current project does not have a configured remote. A fresh clone therefore requires the model artifacts to be supplied separately or restored from an available local DVC cache.

### 8.6 Provide Dataset Files

The original datasets are not included in the repository.

To reproduce the experiments, obtain the corresponding datasets from their respective sources and arrange them according to the preprocessing scripts and dataset configuration used by the project.

Dataset access and use must follow the applicable dataset terms and conditions.

### 8.7 Start the Application

Start Orthanc:

```powershell
cd orthanc
docker compose up -d
```

Start the backend in a separate terminal:

```powershell
cd "D:\Internship projects\ML\mediscan-ai"

$env:PYTHONPATH = (Get-Location).Path

uv run uvicorn app.main:app --app-dir backend --reload
```

Start the frontend:

```powershell
cd "D:\Internship projects\ML\mediscan-ai\frontend"

npm run dev
```

## 9. Reproducibility Limitations

The current project has several reproducibility limitations:

- Original datasets are not distributed through the Git repository.
- A DVC remote has not been configured.
- Model artifacts must be obtained separately when setting up a fresh environment.
- Exact training reproducibility depends on dataset availability, preprocessing configuration, software versions, and experiment settings.
- The segmentation dataset split has not been confirmed as patient-level unique.
- The classification test set was inspected during model iteration.

These limitations should be considered when reproducing or extending the experiments.

## 10. Conclusion

MediScan AI uses Git for source-code versioning and DVC for model artifact tracking.

The project demonstrates dataset organization, patient-grouped splitting for the recorded chest X-ray experiment, volumetric medical image preprocessing, and local model artifact management.

Although the current implementation supports local experimentation, complete reproducibility from a fresh Git clone requires additional dataset and model artifact distribution arrangements.