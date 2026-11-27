# MediScan AI

### AI-Powered Medical Imaging Analysis Platform

MediScan AI is an end-to-end medical imaging research prototype that integrates deep learning, explainable AI, 3D medical image segmentation, and DICOM-based workflows into a web application.

<p align="center">
  <img src="assets/images/mediscan-banner.png" alt="MediScan AI" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/MONAI-Medical%20Imaging-00599C" alt="MONAI">
  <img src="https://img.shields.io/badge/Docker-Containerization-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/DVC-Model%20Versioning-13ADC7?logo=dvc&logoColor=white" alt="DVC">
</p>

> **Research and educational prototype only.** MediScan AI is not a clinically validated medical device. Its predictions and visualizations must not be used for diagnosis, treatment decisions, or patient care.

---

## Overview

MediScan AI demonstrates how medical imaging deep learning models can be integrated into a complete application workflow.

The platform implements two primary machine learning pipelines:

- **Chest X-ray Classification:** A fine-tuned DenseNet121 model classifies chest X-ray images into No Finding and Pneumonia categories. Grad-CAM provides visual explanations of model attention.
- **CT Scan Segmentation:** A MONAI-based 3D U-Net processes CT volumes and generates segmentation masks that can be visualized through an interactive slice-based CT viewer.

These workflows are integrated with a React frontend, FastAPI backend, Orthanc DICOM server, and SQLite database.

The project also demonstrates practical engineering concepts, including medical image preprocessing, model artifact versioning, REST API development, prediction persistence, review workflows, and audit logging.

## Key Features

### 1. Chest X-ray Classification

- Fine-tuned DenseNet121 architecture.
- Binary classification: No Finding and Pneumonia.
- Class probabilities and model confidence.
- Image preprocessing and inference.
- Original image and prediction visualization.

### 2. Explainable AI with Grad-CAM

- Gradient-weighted Class Activation Mapping.
- Heatmap generation from model activations and gradients.
- Original X-ray, heatmap, and overlay visualization.
- Visual inspection of regions influencing model predictions.

### 3. CT Scan Segmentation

- MONAI-based 3D U-Net architecture.
- CT volume preprocessing and inference.
- Segmentation mask generation.
- Slice-based axial CT visualization.
- Segmentation overlay controls.

### 4. DICOM Integration with Orthanc

- DICOM study storage and retrieval.
- Orthanc study integration.
- CT study import into the application.
- Study retrieval for the segmentation workflow.

### 5. Prediction Review and Audit Logging

- Approve and reject review decisions.
- Review history associated with studies and predictions.
- Reviewer information and comments.
- Persistent audit events.
- Historical review and audit retrieval.

---

## Application Screenshots

### Dashboard

The dashboard provides an overview of imported imaging studies, study status, and application activity.

<p align="center">
  <img src="assets/images/dashboard.png" alt="MediScan AI Dashboard" width="100%">
</p>

### Chest X-ray Classification and Explainable AI

The classification interface displays the predicted class, confidence, class probabilities, and Grad-CAM visual explanations.

<p align="center">
  <img src="assets/images/xray-analysis-gradcam.png" alt="Chest X-ray Classification and Grad-CAM" width="100%">
</p>

### CT Scan Segmentation

The CT viewer displays the original CT slice and generated segmentation overlay. The interface also presents segmentation inference information and prediction metadata.

<p align="center">
  <img src="assets/images/ct-segmentation-viewer.png" alt="CT Segmentation Workflow" width="100%">
</p>

### DICOM Integration with Orthanc

Orthanc provides the DICOM study storage and retrieval functionality used by the application.

<p align="center">
  <img src="assets/images/orthanc-studies.png" alt="Orthanc DICOM Study Management" width="100%">
</p>

### Prediction Review and Audit History

The review interface maintains submitted decisions and system-recorded events associated with imaging studies.

<p align="center">
  <img src="assets/images/review-audit.png" alt="Prediction Review and Audit History" width="100%">
</p>

---

## System Architecture

MediScan AI uses a modular architecture that separates frontend presentation, backend orchestration, machine learning inference, DICOM management, and persistent storage.

<p align="center">
  <img src="assets/diagrams/system-architecture.png" alt="MediScan AI System Architecture" width="100%">
</p>

### Architecture Components

| Component | Responsibility |
|---|---|
| React + TypeScript | User interface, study management, image visualization, and reviews |
| FastAPI | REST API endpoints and application orchestration |
| DenseNet121 | Chest X-ray classification |
| Grad-CAM | Classification explainability |
| MONAI 3D U-Net | CT volume segmentation |
| Orthanc | DICOM study storage and retrieval |
| SQLite + SQLAlchemy | Study, prediction, review, and audit persistence |
| DVC | Model artifact version tracking |

### Chest X-ray Classification Workflow

1. The user uploads a chest X-ray image.
2. The frontend sends the image to the classification API.
3. The backend preprocesses the input.
4. DenseNet121 generates class probabilities.
5. Grad-CAM generates a visual heatmap.
6. The API returns prediction and visualization data.
7. The frontend displays the classification results.

### CT Segmentation Workflow

1. A DICOM study is imported or retrieved through Orthanc.
2. The backend retrieves and processes the CT volume.
3. MONAI-based preprocessing prepares the volume for inference.
4. The 3D U-Net generates a segmentation mask.
5. Prediction information and generated artifacts are persisted.
6. The frontend retrieves slices and segmentation overlays.
7. Review decisions and audit events can be recorded.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Languages | Python, TypeScript, JavaScript |
| Frontend | React, Vite |
| Backend | FastAPI |
| Deep Learning | PyTorch, Torchvision |
| Image Classification | DenseNet121 |
| Explainable AI | Grad-CAM |
| Medical Imaging AI | MONAI |
| Image Segmentation | 3D U-Net |
| Medical Imaging Format | DICOM |
| DICOM Server | Orthanc |
| Image Processing | NumPy, pydicom |
| Database | SQLite, SQLAlchemy |
| Model Versioning | DVC |
| Containerization | Docker Compose |
| Testing | pytest |

---

## Project Structure

```text
mediscan-ai/
│
├── backend/
│   └── app/
│       ├── api/
│       ├── core/
│       ├── db/
│       ├── models/
│       ├── schemas/
│       └── services/
│
├── frontend/
│   └── src/
│       ├── components/
│       ├── pages/
│       ├── services/
│       └── types/
│
├── ml/
│   ├── classification/
│   ├── preprocessing/
│   └── segmentation/
│
├── models/
│   ├── classification/
│   └── segmentation/
│
├── data/
├── orthanc/
│   └── docker-compose.yml
│
├── assets/
│   ├── images/
│   └── diagrams/
│
├── scripts/
├── tests/
├── docs/
│
├── models.dvc
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## Getting Started

### Prerequisites

Install the following tools:

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- [Node.js and npm](https://nodejs.org/)
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [Git](https://git-scm.com/)

The current implementation supports CPU-based inference. A CUDA-enabled GPU is not required for the demonstrated workflows, although training and inference may be slower on CPU.

### 1. Clone the Repository

```powershell
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd mediscan-ai
```

### 2. Install Backend Dependencies

From the project root:

```powershell
uv sync
```

### 3. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a reference.

Example local development configuration:

```env
APP_NAME=MediScan AI
DEBUG=true

DATABASE_URL=sqlite:///./mediscan.db

ORTHANC_URL=http://localhost:8042
ORTHANC_USERNAME=mediscan
ORTHANC_PASSWORD=mediscan_dev_password

MODEL_DEVICE=cpu
```

The Orthanc credentials above match the local development Docker Compose configuration. Change them before exposing the service to other machines or networks.

Do not commit `.env` or real credentials to Git.

### 4. Install Frontend Dependencies

```powershell
cd frontend
npm install
cd ..
```

### 5. Start Orthanc

From the project root:

```powershell
cd orthanc
docker compose up -d
```

Orthanc services:

| Service | Address |
|---|---|
| Orthanc Web Interface | http://localhost:8042 |
| DICOM Service | localhost:4242 |

Local development credentials:

- Username: `mediscan`
- Password: `mediscan_dev_password`

### 6. Start the Backend

Open a new PowerShell terminal:

```powershell
cd "D:\Internship projects\ML\mediscan-ai"

$env:PYTHONPATH = (Get-Location).Path

uv run uvicorn app.main:app --app-dir backend --reload
```

Backend endpoints:

- API base URL: http://localhost:8000
- Swagger documentation: http://localhost:8000/docs
- Health check: http://localhost:8000/api/v1/health

### 7. Start the Frontend

Open another PowerShell terminal:

```powershell
cd "D:\Internship projects\ML\mediscan-ai\frontend"

npm run dev
```

Open the application:

http://localhost:5173

---

## API Overview

The FastAPI backend exposes REST endpoints for health checks, study management, classification, segmentation, prediction retrieval, reviews, and audit logs.

| Module | Method | Endpoint | Description |
|---|---|---|---|
| Health | GET | `/api/v1/health` | Backend and database health |
| Studies | POST | `/api/v1/studies` | Create a study |
| Studies | GET | `/api/v1/studies` | List studies |
| Studies | GET | `/api/v1/studies/{study_id}` | Retrieve a study |
| Studies | DELETE | `/api/v1/studies/{study_id}` | Soft-delete a study |
| Studies | POST | `/api/v1/studies/import/orthanc/{orthanc_study_id}` | Import an Orthanc study |
| Classification | POST | `/api/v1/classification/analyze` | Classify a chest X-ray |
| Predictions | POST | `/api/v1/predictions/studies/{study_id}/run` | Run CT segmentation |
| Predictions | GET | `/api/v1/predictions/studies/{study_id}` | Retrieve study predictions |
| Predictions | GET | `/api/v1/predictions/{prediction_id}/slices/{slice_index}` | Retrieve a prediction slice |
| Predictions | GET | `/api/v1/predictions/{prediction_id}/metadata` | Retrieve prediction metadata |
| Reviews | POST | `/api/v1/reviews/studies/{study_id}` | Submit a review decision |
| Reviews | GET | `/api/v1/reviews/studies/{study_id}` | Retrieve review history |
| Audit | GET | `/api/v1/reviews/studies/{study_id}/audit-logs` | Retrieve audit events |

Interactive API documentation:

http://localhost:8000/docs

---

## Machine Learning Models and Evaluation

### Chest X-ray Classification

The classification pipeline uses a fine-tuned DenseNet121 model for binary classification.

**Classes:**
- No Finding
- Pneumonia

The training experiment used a limited subset of NIH ChestX-ray data. The recorded validation AUC was approximately **0.4833**, indicating poor class discrimination.

Model checkpoint:

```text
models/classification/densenet121_finetuned_best.pth
```

### CT Scan Segmentation

The segmentation pipeline uses a MONAI-based 3D U-Net to process CT volumes and generate voxel-level predictions.

The recorded Experiment B checkpoint contains the following validation metrics:

| Metric | Result |
|---|---:|
| Dice Score | 0.001176 |
| Global Dice | 0.001064 |
| Precision | 0.000595 |
| Recall | 0.242172 |

These results indicate extremely poor segmentation performance, including a high number of false-positive voxels.

Model checkpoint:

```text
models/segmentation/best_model_foreground_dice_ce_exp1.pth
```

The segmentation output demonstrates the implemented inference and visualization pipeline, but it should not be interpreted as reliable anatomical segmentation.

---

## Testing

### Backend Tests

Run the automated tests from the project root:

```powershell
$env:PYTHONPATH = "$(Get-Location)\backend;$(Get-Location)"

uv run pytest -v
```

The current automated test suite includes tests for segmentation metric calculations, including perfect predictions, incorrect predictions, and empty masks.

Additional standalone validation scripts cover selected geometry, preprocessing, dataset, and model workflows.

### Frontend Production Build

```powershell
cd frontend
npm run build
```

---

## Data and Reproducibility

The project uses medical imaging datasets for experimentation:

- **NIH ChestX-ray data:** Used for chest X-ray classification.
- **Medical Segmentation Decathlon Lung dataset:** Used for CT segmentation experiments.

The original datasets are not included in the Git repository because of their size.

### Model Artifact Tracking

DVC is used to track model artifacts. The repository includes:

```text
models.dvc
```

The model artifacts are present in the local DVC cache. A DVC remote has not been configured, so cloning the Git repository alone does not retrieve the model files.

The datasets are also maintained outside ordinary Git tracking.

Reproducing the inference workflows therefore requires the corresponding datasets and model artifacts to be available locally.

---

## Limitations

MediScan AI is a research and educational prototype. The current implementation has several limitations:

- The chest X-ray classification experiment uses a limited and imbalanced dataset subset.
- Classification validation performance is poor.
- The recorded CT segmentation Dice score is extremely low.
- The generated segmentation masks contain substantial false-positive predictions.
- The models have not undergone clinical validation.
- Dataset limitations may affect model generalization and reliability.
- CPU-based training and inference are subject to hardware and performance constraints.
- The application is a local development prototype rather than a production-ready clinical system.

The application demonstrates the engineering integration of medical imaging workflows and deep learning models, not clinical effectiveness.

---

## Disclaimer

MediScan AI is developed exclusively for educational, experimental, and research purposes.

It has not been validated for clinical use and does not provide medical advice. It must not be used to make decisions concerning diagnosis, treatment, or patient care.

All predictions, confidence values, Grad-CAM heatmaps, and segmentation outputs are experimental model outputs and may be inaccurate or misleading.

Clinical decisions must always be made by qualified healthcare professionals using appropriate validated systems and established medical procedures.

---

## Acknowledgements

MediScan AI builds upon open-source technologies and research contributions from the machine learning and medical imaging communities, including:

- [PyTorch](https://pytorch.org/)
- [MONAI](https://monai.io/)
- [Orthanc](https://www.orthanc-server.com/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://react.dev/)
- [DVC](https://dvc.org/)
</Writing