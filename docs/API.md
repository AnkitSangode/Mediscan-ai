# MediScan AI — API Reference

## 1. Introduction

MediScan AI uses a RESTful API implemented with FastAPI to coordinate medical imaging workflows.

The backend exposes endpoints for:

- Application health monitoring.
- Imaging study management.
- Orthanc DICOM study import.
- Chest X-ray classification.
- CT scan segmentation inference.
- Prediction retrieval and visualization.
- Prediction review decisions.
- Audit log retrieval.

## 2. API Configuration

| Property | Value |
|---|---|
| Backend Framework | FastAPI |
| Base URL | `http://localhost:8000` |
| API Prefix | `/api/v1` |
| API Documentation | `http://localhost:8000/docs` |
| Interactive Schema | `http://localhost:8000/openapi.json` |

The frontend uses the following default API base URL:

`http://localhost:8000/api/v1`

It can be overridden using the `VITE_API_BASE_URL` environment variable.

## 3. Health API

### Check Application Health

**Endpoint**

`GET /api/v1/health`

Checks the backend application and database connectivity.

**Successful response**

The endpoint reports application health and database connection status.

The response includes:

- Overall application status.
- Database connectivity status.

Possible health states include `healthy` and `degraded`.

## 4. Study Management APIs

Base path:

`/api/v1/studies`

### 4.1 Create a Study

**Endpoint**

`POST /api/v1/studies`

Creates a study record in the application.

**Responses**

| Status Code | Description |
|---|---|
| 201 | Study created successfully |
| 409 | Duplicate Orthanc study identifier |

### 4.2 Import an Orthanc Study

**Endpoint**

`POST /api/v1/studies/import/orthanc/{orthanc_study_id}`

Imports a study identified by its Orthanc study identifier into the MediScan AI application.

**Path parameter**

| Parameter | Description |
|---|---|
| `orthanc_study_id` | Orthanc identifier of the study |

**Responses**

| Status Code | Description |
|---|---|
| 201 | Study imported successfully |
| 409 | Study already exists |

### 4.3 List Studies

**Endpoint**

`GET /api/v1/studies`

Retrieves the available study records.

**Query parameters**

| Parameter | Default | Description |
|---|---:|---|
| `skip` | 0 | Number of records to skip |
| `limit` | 50 | Maximum number of records to return; maximum allowed is 100 |

### 4.4 Retrieve a Study

**Endpoint**

`GET /api/v1/studies/{study_id}`

Retrieves a study using its application study identifier.

**Responses**

| Status Code | Description |
|---|---|
| 200 | Study retrieved successfully |
| 404 | Study not found |

### 4.5 Delete a Study

**Endpoint**

`DELETE /api/v1/studies/{study_id}`

Performs a soft deletion of the specified study.

**Responses**

| Status Code | Description |
|---|---|
| 204 | Study deletion processed successfully |
| 404 | Study not found |

## 5. Chest X-ray Classification API

### Analyze a Chest X-ray

**Endpoint**

`POST /api/v1/classification/analyze`

Accepts an uploaded chest X-ray image and performs classification using the fine-tuned DenseNet121 model.

**Request format**

`multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `file` | File | Chest X-ray image to analyze |

The maximum accepted upload size is 10 MB.

**Successful response**

The response contains the following fields:

| Field | Description |
|---|---|
| `model_name` | Name of the classification model |
| `predicted_class` | Predicted classification label |
| `predicted_class_id` | Numeric class identifier |
| `confidence` | Confidence associated with the predicted class |
| `probabilities` | Class probability distribution |
| `original_image` | Original image encoded as a data URL |
| `heatmap` | Grad-CAM heatmap encoded as a data URL |
| `overlay` | Heatmap overlay encoded as a data URL |
| `heatmap_shape` | Dimensions of the generated heatmap |
| `notice` | Educational-use notice |

**Possible error responses**

| Status Code | Description |
|---|---|
| 400 | Missing or empty uploaded file |
| 413 | Uploaded file exceeds the size limit |
| 422 | Invalid image input |
| 503 | Classification model unavailable |
| 500 | Internal image-processing or inference failure |

## 6. CT Segmentation and Prediction APIs

Base path:

`/api/v1/predictions`

### 6.1 Run Segmentation

**Endpoint**

`POST /api/v1/predictions/studies/{study_id}/run`

Runs CT segmentation inference for the specified study.

The backend processes the CT volume using the configured MONAI-based 3D U-Net model and creates a prediction record.

**Path parameter**

| Parameter | Description |
|---|---|
| `study_id` | Application identifier of the CT study |

**Responses**

| Status Code | Description |
|---|---|
| 201 | Segmentation prediction created |
| 404 | Study not found |
| 422 | Invalid input or processing data |
| 500 | Segmentation processing failure |

### 6.2 Retrieve Study Predictions

**Endpoint**

`GET /api/v1/predictions/studies/{study_id}`

Retrieves prediction records associated with a study.

### 6.3 Retrieve a Prediction Slice

**Endpoint**

`GET /api/v1/predictions/{prediction_id}/slices/{slice_index}`

Retrieves a CT slice with an optional segmentation overlay.

**Path parameters**

| Parameter | Description |
|---|---|
| `prediction_id` | Identifier of the segmentation prediction |
| `slice_index` | Index of the requested CT slice |

**Query parameters**

| Parameter | Default | Description |
|---|---|---|
| `overlay` | `true` | Whether to include the segmentation overlay |

**Response**

Returns image content with media type:

`image/png`

**Possible error responses**

| Status Code | Description |
|---|---|
| 404 | Prediction, mask, or study not found |
| 422 | Invalid slice index, value, or file input |
| 500 | Internal processing failure |

### 6.4 Retrieve Prediction Metadata

**Endpoint**

`GET /api/v1/predictions/{prediction_id}/metadata`

Retrieves metadata associated with a segmentation prediction.

**Response fields**

| Field | Description |
|---|---|
| `prediction_id` | Prediction identifier |
| `study_id` | Associated study identifier |
| `model_name` | Model used for inference |
| `shape` | Volume dimensions |
| `num_slices` | Number of slices |
| `slice_spacing` | Slice spacing information |
| `pixel_spacing` | Pixel spacing information |

**Possible error responses**

| Status Code | Description |
|---|---|
| 404 | Prediction or associated resource not found |
| 500 | Internal processing failure |

## 7. Review APIs

Base path:

`/api/v1/reviews`

### 7.1 Submit a Review Decision

**Endpoint**

`POST /api/v1/reviews/studies/{study_id}`

Records a review decision associated with a study and its prediction.

**Request body**

The review payload contains:

| Field | Type | Required | Description |
|---|---|---|---|
| `prediction_id` | Identifier | Yes | Prediction being reviewed |
| `reviewer_id` | Identifier | Yes | Reviewer identifier |
| `decision` | String | Yes | `APPROVED` or `REJECTED` |
| `comments` | String | No | Optional review comments |

**Example request**

```json
{
  "prediction_id": "PREDICTION_ID",
  "reviewer_id": "REVIEWER_ID",
  "decision": "APPROVED",
  "comments": "Reviewed for the experimental workflow."
}
```

Replace the example identifiers with valid identifiers from the application.

The backend verifies that the study exists and that the specified prediction belongs to that study.

A successful review submission also records an audit event.

**Response**

| Status Code | Description |
|---|---|
| 201 | Review recorded successfully |
| 404 | Study or associated prediction not found |
| 422 | Invalid request payload |

### 7.2 Retrieve Study Reviews

**Endpoint**

`GET /api/v1/reviews/studies/{study_id}`

Retrieves review records associated with the specified study.

### 7.3 Retrieve Audit Logs

**Endpoint**

`GET /api/v1/reviews/studies/{study_id}/audit-logs`

Retrieves audit events associated with a study.

Audit records include information such as:

- Audit record identifier.
- Study identifier.
- Actor.
- Action.
- Event details.
- Timestamp.

## 8. API Endpoint Summary

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Application health |
| POST | `/api/v1/studies` | Create study |
| POST | `/api/v1/studies/import/orthanc/{orthanc_study_id}` | Import Orthanc study |
| GET | `/api/v1/studies` | List studies |
| GET | `/api/v1/studies/{study_id}` | Retrieve study |
| DELETE | `/api/v1/studies/{study_id}` | Soft-delete study |
| POST | `/api/v1/classification/analyze` | Chest X-ray classification |
| POST | `/api/v1/predictions/studies/{study_id}/run` | Run CT segmentation |
| GET | `/api/v1/predictions/studies/{study_id}` | Retrieve study predictions |
| GET | `/api/v1/predictions/{prediction_id}/slices/{slice_index}` | Retrieve CT slice |
| GET | `/api/v1/predictions/{prediction_id}/metadata` | Retrieve prediction metadata |
| POST | `/api/v1/reviews/studies/{study_id}` | Submit review |
| GET | `/api/v1/reviews/studies/{study_id}` | Retrieve reviews |
| GET | `/api/v1/reviews/studies/{study_id}/audit-logs` | Retrieve audit logs |

## 9. Running and Exploring the API

Start the FastAPI backend:

```powershell
cd "D:\Internship projects\ML\mediscan-ai"

$env:PYTHONPATH = (Get-Location).Path

uv run uvicorn app.main:app --app-dir backend --reload
```

Open the interactive Swagger documentation:

`http://localhost:8000/docs`

Swagger UI allows developers to inspect endpoint schemas, provide request parameters, submit test requests, and inspect API responses.

## 10. API Limitations

The API is designed for the current local research prototype.

- Authentication and production-grade authorization are not established as part of the documented workflow.
- The API has not been designed or validated for clinical deployment.
- Model outputs are experimental and may be inaccurate.
- Long-running inference operations can take time, particularly on CPU hardware.
- The API's default local configuration is not intended for public exposure.

