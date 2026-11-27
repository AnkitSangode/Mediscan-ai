# MediScan AI — System Architecture

## 1. Introduction

MediScan AI is a modular medical imaging research prototype that integrates deep learning inference, medical image processing, DICOM management, and a web-based interface.

The system implements two primary imaging workflows:

1. Chest X-ray classification using a fine-tuned DenseNet121 model with Grad-CAM explainability.
2. CT scan segmentation using a MONAI-based 3D U-Net.

The application follows a client-server architecture. The React frontend communicates with a FastAPI backend through REST APIs. The backend coordinates machine learning inference, DICOM retrieval, and persistent storage.

## 2. Architecture Overview

The major architectural layers are:

- Presentation layer: React and TypeScript frontend.
- Application layer: FastAPI backend and REST API routers.
- Machine learning layer: DenseNet121 classification and MONAI 3D U-Net segmentation.
- Medical imaging layer: Orthanc DICOM server and image-processing components.
- Persistence layer: SQLite database and filesystem-based model and prediction artifacts.
- Model versioning layer: DVC metadata and local cache.

![MediScan AI System Architecture](../assets/diagrams/system-architecture.png)

## 3. Technology Components

| Component | Technology | Responsibility |
|---|---|---|
| Frontend | React, TypeScript, Vite | User interface and visualization |
| Backend | Python, FastAPI | API handling and application orchestration |
| Classification | PyTorch, Torchvision, DenseNet121 | Chest X-ray classification |
| Explainability | Grad-CAM | Classification heatmap generation |
| Segmentation | MONAI, PyTorch, 3D U-Net | CT volume segmentation |
| DICOM Server | Orthanc | DICOM study storage and retrieval |
| Medical Imaging | pydicom and image-processing utilities | Medical image handling |
| Database | SQLite, SQLAlchemy | Application metadata and workflow persistence |
| Model Versioning | DVC | Model artifact tracking |
| Containerization | Docker Compose | Orthanc service deployment |

## 4. Frontend Architecture

The frontend is implemented using React and TypeScript with Vite as the development and build tool.

Its primary responsibilities include:

- Displaying the application dashboard.
- Managing imaging study interactions.
- Uploading chest X-ray images for analysis.
- Displaying classification results and Grad-CAM visualizations.
- Presenting CT slices and segmentation overlays.
- Submitting prediction review decisions.
- Displaying review history and audit events.

The frontend communicates with the backend using an Axios-based API service.

The API base URL is configurable through the `VITE_API_BASE_URL` environment variable. If it is not provided, the frontend uses:

`http://localhost:8000/api/v1`

Long-running inference requests use an extended request timeout.

## 5. Backend Architecture

The backend uses FastAPI to expose REST endpoints and coordinate application services.

The main API areas are:

| API Router | Responsibility |
|---|---|
| Health | Backend and database health information |
| Studies | Study creation, retrieval, listing, deletion, and Orthanc import |
| Classification | Chest X-ray classification and Grad-CAM generation |
| Predictions | CT segmentation inference, prediction retrieval, and slice visualization |
| Reviews | Prediction review decisions and review history |
| Audit Logs | Retrieval of recorded study-related events |

The backend also contains configuration, database, model, schema, and service modules that support these operations.

### Request lifecycle

1. The frontend sends an HTTP request.
2. FastAPI routes the request to the appropriate API handler.
3. The handler validates the input.
4. The relevant application service performs the requested operation.
5. Database or filesystem operations are performed when required.
6. The backend returns the response to the frontend.

## 6. Chest X-ray Classification Architecture

### Model

The classification pipeline uses a fine-tuned DenseNet121 architecture implemented with PyTorch and Torchvision.

The model performs binary classification with the following categories:

- No Finding
- Pneumonia

Model checkpoint:

`models/classification/densenet121_finetuned_best.pth`

### Inference workflow

1. The user selects a chest X-ray image.
2. The frontend uploads the image to the classification endpoint.
3. The backend validates and preprocesses the input.
4. The DenseNet121 model performs inference.
5. The model produces class probabilities.
6. The predicted category and confidence are determined.
7. Grad-CAM generates an activation heatmap.
8. The backend returns the prediction and visualization outputs.
9. The frontend displays the original image, heatmap, and overlay.

### Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) uses gradients flowing into a convolutional feature layer to produce a localization heatmap.

In this implementation, the target feature layer is:

`features.denseblock4`

The generated heatmap is resized and combined with the original image to create an overlay.

Grad-CAM is an explanatory visualization of model behavior. It does not establish that the highlighted region represents a clinically meaningful finding.

## 7. CT Scan Segmentation Architecture

### Model

The CT segmentation pipeline uses a MONAI-based 3D U-Net.

The experimental architecture uses:

- Input: Three-dimensional medical image volume.
- Output: Voxel-level segmentation prediction.
- Network: 3D U-Net.
- Framework: MONAI and PyTorch.

The recorded Experiment B checkpoint is:

`models/segmentation/best_model_foreground_dice_ce_exp1.pth`

### Inference workflow

1. A CT study is selected from the application.
2. The backend retrieves the corresponding study information and CT data through the DICOM workflow.
3. The volume is prepared using the implemented preprocessing pipeline.
4. The MONAI 3D U-Net performs segmentation inference.
5. The predicted mask is generated and saved.
6. Prediction metadata is persisted.
7. The frontend retrieves prediction information and image slices.
8. The CT viewer displays the original slice and optional segmentation overlay.

The current segmentation model has poor recorded evaluation metrics. Successful execution of the inference pipeline should not be interpreted as evidence of accurate segmentation.

## 8. DICOM Integration

Orthanc is used as the DICOM server.

It provides the storage and retrieval functionality required by the medical imaging workflow.

### Integration workflow

1. DICOM studies are available in Orthanc.
2. The application requests study information through the backend.
3. The backend communicates with Orthanc using its configured URL and credentials.
4. The selected study is imported into the application.
5. Study information is persisted.
6. CT data is used by the segmentation workflow.

Orthanc is deployed separately using Docker Compose.

Local development endpoints:

| Service | Address |
|---|---|
| Orthanc Web Interface | `http://localhost:8042` |
| DICOM Service | `localhost:4242` |

## 9. Database and Persistence

SQLite is used as the application's relational database, with SQLAlchemy handling database interactions.

The database supports persistence of:

- Imaging study metadata.
- Prediction records.
- Review decisions.
- Audit events.

Generated segmentation artifacts are stored on the local filesystem. Prediction records retain the metadata and artifact references needed by the application.

The database and generated artifacts are separate from the original DICOM storage managed by Orthanc.

## 10. Model Artifact Management

DVC is used to track trained model artifacts.

The repository includes:

`models.dvc`

The tracked model artifacts include classification and segmentation checkpoints.

The current project has no configured DVC remote. Model artifacts are available through the local DVC cache, so a Git clone by itself does not retrieve them.

DVC provides artifact version tracking; it is not part of the runtime inference request path.

## 11. Review and Audit Workflow

The application provides a basic review workflow for recording decisions associated with predictions.

Supported decisions:

- `APPROVED`
- `REJECTED`

A review contains the associated prediction, reviewer identifier, decision, and optional comments.

The backend validates that the referenced study and prediction are related before saving the review.

Review submission also records an audit event. Review history and audit logs can subsequently be retrieved through the API.

## 12. Local Deployment Architecture

The application currently runs as three local services:

| Service | Runtime | Default Address |
|---|---|---|
| Frontend | Vite development server | `http://localhost:5173` |
| Backend | Uvicorn / FastAPI | `http://localhost:8000` |
| Orthanc | Docker Compose | `http://localhost:8042` |

SQLite and model artifacts are accessed locally by the backend.

Only Orthanc is currently containerized. The frontend and backend are started separately during local development.

## 13. Security and Operational Considerations

The current configuration is intended for local development and experimentation.

Important considerations include:

- Environment-specific credentials should be maintained outside source control.
- Default development credentials must be changed before exposing Orthanc to other networks.
- The backend CORS configuration is restricted to the configured local frontend origins.
- The application has not been configured as a production-grade clinical deployment.
- Medical imaging data should be de-identified and handled according to applicable privacy and data-protection requirements.

## 14. Architectural Limitations

The current architecture has several limitations:

- Model performance is insufficient for clinical use.
- Training and inference are constrained by available CPU hardware.
- Model artifacts are not distributed through a configured DVC remote.
- The application uses local SQLite persistence.
- Orthanc, backend, and frontend are operated as separate local services.
- The system has not undergone clinical validation or production security assessment.

## 15. Conclusion

MediScan AI demonstrates the integration of medical imaging deep learning workflows with a web application architecture.

It combines chest X-ray classification, Grad-CAM explainability, CT segmentation, DICOM study management, prediction persistence, and review auditing.

The architecture is intended to support educational experimentation and engineering evaluation, not clinical diagnosis or patient care.