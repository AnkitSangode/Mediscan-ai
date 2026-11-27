# MediScan AI — Limitations and Responsible Use

## 1. Purpose

MediScan AI is an educational and experimental medical imaging platform developed to explore deep learning workflows for chest X-ray classification and CT scan segmentation.

Although the application demonstrates end-to-end image processing, model inference, visualization, DICOM integration, and prediction review workflows, its models have not demonstrated sufficient performance for clinical use.

This document describes the project's technical, data-related, model-related, and operational limitations.

## 2. Model Performance Limitations

### 2.1 Chest X-ray Classification

The chest X-ray classification workflow uses a fine-tuned DenseNet121 model to distinguish between:

- No Finding
- Pneumonia

The recorded evaluation produced an AUC of approximately **0.4833**.

The mean predicted Pneumonia probabilities were:

| Actual Class | Mean Predicted Pneumonia Probability |
|---|---:|
| Pneumonia | 0.1640 |
| No Finding | 0.1665 |

These results indicate that the model did not demonstrate useful discrimination between the two classes in the recorded evaluation.

The dataset subset was also highly imbalanced, containing 2,000 No Finding images and only 65 Pneumonia images.

The classification output and Grad-CAM visualization should therefore be treated as experimental outputs, not reliable medical findings.

### 2.2 CT Segmentation

The CT segmentation workflow uses a MONAI-based three-dimensional U-Net.

The recorded experiments produced very low segmentation performance.

Baseline validation results:

| Metric | Result |
|---|---:|
| Dice coefficient | 0.005889 |
| Precision | 0.002991 |
| Recall | 0.189316 |
| Prediction-to-ground-truth voxel ratio | 63.3x |

The subsequent foreground Dice and cross-entropy experiment also produced a very low Dice score:

| Metric | Result |
|---|---:|
| Dice coefficient | 0.001176 |
| Global Dice | 0.001064 |
| Precision | 0.000595 |
| Recall | 0.242171 |
| False-positive voxels | 142,839,474 |
| False-negative voxels | 297,583,474 |

These results indicate substantial segmentation errors, including excessive foreground predictions.

Although the application can generate and display segmentation masks, the masks should not be interpreted as accurate anatomical boundaries.

## 3. Dataset Limitations

### 3.1 Chest X-ray Dataset

The classification experiment uses a selected subset of the NIH ChestX-ray dataset rather than the complete dataset.

Important limitations include:

- Severe class imbalance.
- Limited positive examples.
- Limited representation of the full range of clinical cases.
- The classification test set was inspected during model iteration.
- The recorded test results should not be considered a fully independent final evaluation.

These factors limit the conclusions that can be drawn about model generalization.

### 3.2 CT Segmentation Dataset

The segmentation experiment uses the Medical Segmentation Decathlon Task06 Lung dataset.

The recorded split contains 50 training volumes and 13 validation volumes.

Patient-level uniqueness of this split was not confirmed. Therefore, patient-level separation should not be assumed.

The relatively small number of available volumes also limits the diversity of the training data.

## 4. Hardware and Computational Limitations

The project was developed in a CPU-only environment with approximately 8 GB of system RAM and integrated graphics.

This imposed practical constraints:

- Longer model training and inference times.
- Limited ability to experiment with larger model architectures.
- Restricted batch sizes and processing configurations.
- Limited capacity for extensive hyperparameter tuning.
- Increased processing time for three-dimensional CT volumes.

The project was therefore optimized for local experimentation rather than high-performance model training.

## 5. Explainability Limitations

The chest X-ray workflow includes Grad-CAM visualizations to highlight image regions that influence the classification model's output.

However, Grad-CAM has important limitations:

- A highlighted region does not prove that the model identified a disease.
- Heatmaps may highlight irrelevant image features.
- Visual explanations do not establish causal relationships.
- A visually convincing heatmap does not guarantee a correct prediction.

Grad-CAM should be treated as a model-inspection aid, not as clinical evidence.

## 6. DICOM and Integration Limitations

The application integrates with Orthanc for DICOM study import and retrieval.

The current implementation demonstrates a local DICOM workflow, but it is not a complete production-grade medical imaging infrastructure.

Limitations include:

- Orthanc is configured for local development.
- The deployment does not establish production-grade access control.
- Network exposure and secure deployment require additional configuration.
- DICOM compatibility and metadata handling have not been validated across all scanner vendors and imaging configurations.
- The system has not been validated for integration with hospital information systems or clinical workflows.

The local development configuration should not be exposed to untrusted networks.

## 7. Security and Privacy Limitations

The project is an educational prototype and has not undergone a formal security or privacy audit.

Before any real-world deployment, additional work would be required, including:

- Strong authentication and authorization.
- Secure credential and secret management.
- Encryption in transit and at rest.
- Role-based access control.
- Audit-log protection and retention policies.
- De-identification and privacy controls for medical imaging data.
- Security testing and vulnerability assessment.
- Compliance review against applicable healthcare data protection requirements.

Only appropriately authorized and de-identified test data should be used in public demonstrations and repositories.

## 8. Reproducibility Limitations

The original datasets are not included in the Git repository.

Model artifacts are tracked locally using DVC, but a remote DVC storage location has not been configured.

As a result:

- A fresh repository clone does not automatically contain the original datasets.
- Model checkpoints must be obtained separately or restored from an available local DVC cache.
- Reproducing the experiments requires the appropriate datasets and model artifacts.
- Exact training reproducibility has not been established across different environments.

Further work is required to provide a complete, independently reproducible training setup.

## 9. Clinical and Regulatory Limitations

MediScan AI has not undergone:

- Clinical validation.
- Evaluation by qualified radiologists.
- Prospective clinical testing.
- Regulatory approval or certification.
- Validation against real-world hospital workflows.

The application must not be used to:

- Diagnose a medical condition.
- Recommend or determine treatment.
- Replace a radiologist or other qualified healthcare professional.
- Make patient-care decisions.
- Rule out a disease based on a model prediction.

All predictions, confidence values, segmentation masks, and visual explanations are experimental outputs.

## 10. Future Improvements

Potential improvements include:

1. Increase dataset size and improve class balance.
2. Establish rigorously independent patient-level training, validation, and test splits.
3. Improve classification performance through systematic preprocessing, training, and evaluation.
4. Investigate segmentation preprocessing, label quality, sampling, and loss-function behavior.
5. Evaluate models using additional metrics and independent data.
6. Add stronger DICOM security and access-control mechanisms.
7. Configure remote DVC storage for model artifact distribution.
8. Test performance on more representative hardware and datasets.
9. Obtain expert review and appropriate clinical validation before considering any clinical application.

These are potential future directions, not capabilities currently demonstrated by the project.

## 11. Responsible Use Disclaimer

**MediScan AI is strictly an educational and research prototype. It is not a medical device and is not intended for clinical diagnosis, treatment, screening, or patient-care decisions.**

The model predictions, confidence scores, segmentation masks, and Grad-CAM visualizations may be inaccurate or misleading.

Users must not rely on this application for medical decisions. All medical interpretation and patient-care decisions must be made by qualified healthcare professionals using appropriate clinical procedures.

## 12. Final Note

The primary achievement of MediScan AI is the implementation and integration of an end-to-end medical imaging AI workflow.

The project demonstrates practical experience with deep learning, medical image preprocessing, DICOM integration, model explainability, segmentation visualization, backend APIs, frontend development, persistence, testing, and model artifact management.

The experimental results also highlight an important engineering lesson: a successfully executed machine learning pipeline does not necessarily produce a useful or reliable model.

Transparent evaluation and clear communication of limitations are essential parts of responsible AI development.