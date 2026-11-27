
import { useEffect, useState } from "react";
import {
  Activity,
  BrainCircuit,
  Eye,
  ImagePlus,
  Play,
  RefreshCw,
  Upload,
  X,
} from "lucide-react";
import { AxiosError } from "axios";

import {
  classificationService,
  predictionService,
  studyService,
} from "../services/api";

import type {
  ClassificationResult,
  Prediction,
} from "../services/api";

import type { Study } from "../types/study";

import CTViewer from "../components/analysis/CTViewer";

import "./AIAnalysis.css";

export default function AIAnalysis() {
  const [studies, setStudies] = useState<Study[]>([]);
  const [selectedStudyId, setSelectedStudyId] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);

  const [loadingStudies, setLoadingStudies] = useState(true);
  const [running, setRunning] = useState(false);

  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  // Chest X-ray classification state.
  const [xrayFile, setXrayFile] = useState<File | null>(null);
  const [classification, setClassification] =
    useState<ClassificationResult | null>(null);
  const [classifying, setClassifying] = useState(false);

  // Only CT studies imported from Orthanc can be used.
  const ctStudies = studies.filter(
    (study) =>
      study.modality.toUpperCase() === "CT" &&
      Boolean(study.orthanc_study_id)
  );

  // Fetch available studies from the backend.
  async function loadStudies() {
    try {
      setLoadingStudies(true);
      setError("");

      const data = await studyService.getStudies();
      setStudies(data);
    } catch {
      setError(
        "Unable to load studies. Check the backend connection."
      );
    } finally {
      setLoadingStudies(false);
    }
  }

  useEffect(() => {
    void loadStudies();
  }, []);

  // Run segmentation for the selected CT study.
  async function handleRunSegmentation() {
    if (!selectedStudyId) {
      setError("Please select a CT study first.");
      return;
    }

    try {
      setRunning(true);
      setError("");
      setMessage("");
      setPrediction(null);

      const result =
        await predictionService.runSegmentation(selectedStudyId);

      setPrediction(result);
      setMessage("Segmentation inference completed.");
    } catch (err) {
      const detail =
        err instanceof AxiosError
          ? err.response?.data?.detail
          : null;

      setError(
        typeof detail === "string"
          ? detail
          : "Segmentation failed. Check the backend logs."
      );
    } finally {
      setRunning(false);
    }
  }

  // Select a chest X-ray image.
  function handleXraySelection(
    event: React.ChangeEvent<HTMLInputElement>
  ) {
    const file = event.target.files?.[0];

    setClassification(null);
    setError("");
    setMessage("");

    if (!file) {
      setXrayFile(null);
      return;
    }

    if (!file.type.startsWith("image/")) {
      setXrayFile(null);
      setError("Please select a valid image file.");
      event.target.value = "";
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setXrayFile(null);
      setError("The image must be smaller than 10 MB.");
      event.target.value = "";
      return;
    }

    setXrayFile(file);
  }

  // Send the selected X-ray to DenseNet121 and generate Grad-CAM.
  async function handleClassification() {
    if (!xrayFile) {
      setError("Please upload a chest X-ray image first.");
      return;
    }

    try {
      setClassifying(true);
      setError("");
      setMessage("");
      setClassification(null);

      const result =
        await classificationService.analyzeChestXray(xrayFile);

      setClassification(result);
      setMessage("Chest X-ray analysis completed.");
    } catch (err) {
      const detail =
        err instanceof AxiosError
          ? err.response?.data?.detail
          : null;

      setError(
        typeof detail === "string"
          ? detail
          : "Classification failed. Check the backend logs."
      );
    } finally {
      setClassifying(false);
    }
  }

  function clearXray() {
    setXrayFile(null);
    setClassification(null);
    setError("");
    setMessage("");
  }

  return (
    <div className="analysis-page">

      {/* PAGE HEADING */}
      <div className="analysis-intro">
        <div>
          <h2>AI Analysis</h2>
          <p>
            Explore experimental medical imaging models,
            segmentation results, and model explainability.
          </p>
        </div>

        <button
          className="analysis-refresh"
          onClick={() => void loadStudies()}
          disabled={loadingStudies}
        >
          <RefreshCw size={16} />
          Refresh
        </button>
      </div>

      {/* ========================================= */}
      {/* 2D CHEST X-RAY CLASSIFICATION              */}
      {/* ========================================= */}

      <section className="analysis-panel">
        <div className="analysis-panel-heading">
          <Eye size={21} />

          <div>
            <h3>Chest X-ray Classification — Grad-CAM</h3>
            <p>
              Upload an X-ray to run DenseNet121 classification
              and generate an explanation for that image.
            </p>
          </div>
        </div>

        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "12px",
            marginTop: "20px",
          }}
        >
          <label
            htmlFor="xray-upload"
            className="secondary-button"
            style={{ cursor: "pointer" }}
          >
            <Upload size={17} />
            Choose chest X-ray
          </label>

          <input
            id="xray-upload"
            type="file"
            accept="image/png,image/jpeg,image/jpg,image/bmp,image/webp"
            onChange={handleXraySelection}
            style={{ display: "none" }}
          />

          {xrayFile && (
            <span className="analysis-muted">
              {xrayFile.name}
            </span>
          )}

          {xrayFile && (
            <button
              className="secondary-button"
              onClick={clearXray}
              disabled={classifying}
            >
              <X size={16} />
              Clear
            </button>
          )}
        </div>

        {xrayFile && (
          <div
            style={{
              marginTop: "16px",
              display: "flex",
              alignItems: "center",
              gap: "16px",
              flexWrap: "wrap",
            }}
          >
            <img
              src={URL.createObjectURL(xrayFile)}
              alt="Selected chest X-ray preview"
              style={{
                width: "150px",
                height: "150px",
                objectFit: "contain",
                background: "#111827",
                borderRadius: "10px",
                padding: "6px",
              }}
            />

            <div>
              <p className="analysis-muted">
                Selected image
              </p>
              <strong>{xrayFile.name}</strong>
              <p className="analysis-muted">
                {(xrayFile.size / (1024 * 1024)).toFixed(2)} MB
              </p>
            </div>
          </div>
        )}

        <button
          className="analysis-run-button"
          onClick={() => void handleClassification()}
          disabled={!xrayFile || classifying}
          style={{ marginTop: "20px" }}
        >
          {classifying ? (
            <>
              <RefreshCw
                className="analysis-spin"
                size={17}
              />
              Running DenseNet121...
            </>
          ) : (
            <>
              <Play size={17} />
              Analyze chest X-ray
            </>
          )}
        </button>

        {classification && (
          <>
            <div className="analysis-results-grid">
              <div className="analysis-result-card">
                <span>Predicted class</span>
                <strong>
                  {classification.predicted_class}
                </strong>
              </div>

              <div className="analysis-result-card">
                <span>Model confidence</span>
                <strong>
                  {(classification.confidence * 100).toFixed(2)}%
                </strong>
              </div>

              <div className="analysis-result-card">
                <span>Model</span>
                <strong>{classification.model_name}</strong>
              </div>
            </div>

            <h4 style={{ marginTop: "24px" }}>
              Classification probabilities
            </h4>

            <div className="analysis-results-grid">
              {Object.entries(classification.probabilities).map(
                ([label, probability]) => (
                  <div
                    className="analysis-result-card"
                    key={label}
                  >
                    <span>{label}</span>
                    <strong>
                      {(probability * 100).toFixed(2)}%
                    </strong>
                  </div>
                )
              )}
            </div>

            <h4 style={{ marginTop: "28px" }}>
              Grad-CAM visual explanation
            </h4>

            <p className="analysis-muted">
              These visualizations are generated from the
              uploaded image and this inference result.
            </p>

            <div
              style={{
                display: "grid",
                gridTemplateColumns:
                  "repeat(auto-fit, minmax(220px, 1fr))",
                gap: "18px",
                marginTop: "18px",
              }}
            >
              <div>
                <p><strong>Original X-ray</strong></p>
                <img
                  src={classification.original_image}
                  alt="Original uploaded chest X-ray"
                  style={{
                    width: "100%",
                    borderRadius: "10px",
                    objectFit: "contain",
                    background: "#111827",
                  }}
                />
              </div>

              <div>
                <p><strong>Grad-CAM heatmap</strong></p>
                <img
                  src={classification.heatmap}
                  alt="Grad-CAM heatmap generated for the uploaded X-ray"
                  style={{
                    width: "100%",
                    borderRadius: "10px",
                    objectFit: "contain",
                    background: "#111827",
                  }}
                />
              </div>

              <div>
                <p><strong>Grad-CAM overlay</strong></p>
                <img
                  src={classification.overlay}
                  alt="Grad-CAM heatmap overlaid on the uploaded X-ray"
                  style={{
                    width: "100%",
                    borderRadius: "10px",
                    objectFit: "contain",
                    background: "#111827",
                  }}
                />
              </div>
            </div>

            <div className="analysis-detail">
              <span>Explainability method</span>
              <code>
                Gradient-weighted Class Activation Mapping
              </code>
            </div>

            <div className="analysis-detail">
              <span>Heatmap dimensions</span>
              <code>
                {classification.heatmap_shape.join(" × ")}
              </code>
            </div>

            <div className="analysis-notice">
              <strong>
                Research prototype — not for clinical use
              </strong>
              <p>
                {classification.notice}
              </p>
              <p>
                Grad-CAM highlights regions that influence
                the model's output. It does not establish
                clinical reasoning, causal relationships,
                or diagnostic reliability.
              </p>
              <p>
                This demonstration is intended exclusively
                for educational and research purposes.
                It must not be used for clinical diagnosis
                or treatment decisions.
              </p>
            </div>
          </>
        )}

        {!classification && (
          <div className="analysis-muted" style={{ marginTop: "18px" }}>
            <ImagePlus size={17} />
            Upload a chest X-ray to generate a new classification
            and Grad-CAM visualization.
          </div>
        )}
      </section>

      {/* ========================================= */}
      {/* 3D CT SEGMENTATION                        */}
      {/* ========================================= */}

      <section className="analysis-panel">
        <div className="analysis-panel-heading">
          <BrainCircuit size={21} />

          <div>
            <h3>3D CT Segmentation</h3>
            <p>
              Run the experimental MONAI 3D U-Net model
              on an imported CT study.
            </p>
          </div>
        </div>

        {loadingStudies ? (
          <p className="analysis-muted">
            Loading available studies...
          </p>
        ) : (
          <>
            <label htmlFor="analysis-study">
              CT study
            </label>

            <select
              id="analysis-study"
              value={selectedStudyId}
              onChange={(event) => {
                setSelectedStudyId(event.target.value);
                setPrediction(null);
                setError("");
                setMessage("");
              }}
            >
              <option value="">
                Select a CT study
              </option>

              {ctStudies.map((study) => (
                <option key={study.id} value={study.id}>
                  {study.id.slice(0, 18)} — {study.modality}
                  {study.study_date
                    ? ` — ${study.study_date}`
                    : ""}
                </option>
              ))}
            </select>

            {ctStudies.length === 0 && (
              <p className="analysis-muted">
                No eligible CT studies found. Import a CT study
                from Orthanc first.
              </p>
            )}

            <button
              className="analysis-run-button"
              onClick={() => void handleRunSegmentation()}
              disabled={!selectedStudyId || running}
            >
              {running ? (
                <>
                  <RefreshCw
                    className="analysis-spin"
                    size={17}
                  />
                  Running segmentation...
                </>
              ) : (
                <>
                  <Play size={17} />
                  Run segmentation
                </>
              )}
            </button>
          </>
        )}
      </section>

      {/* FEEDBACK MESSAGES */}

      {error && (
        <div className="analysis-error">
          {error}
        </div>
      )}

      {message && (
        <div className="analysis-success">
          {message}
        </div>
      )}

      {/* ========================================= */}
      {/* SEGMENTATION PREDICTION RESULTS            */}
      {/* ========================================= */}

      {prediction && (
        <>
          <section className="analysis-panel">
            <div className="analysis-panel-heading">
              <Activity size={21} />

              <div>
                <h3>Segmentation result</h3>
                <p>
                  Backend inference response
                </p>
              </div>
            </div>

            <div className="analysis-results-grid">
              <div className="analysis-result-card">
                <span>Model</span>
                <strong>
                  {prediction.model_name}
                </strong>
              </div>

              <div className="analysis-result-card">
                <span>Output status</span>
                <strong>
                  {prediction.predicted_class}
                </strong>
              </div>

              <div className="analysis-result-card">
                <span>Mean voxel probability</span>
                <strong>
                  {prediction.confidence == null
                    ? "—"
                    : `${(
                        prediction.confidence * 100
                      ).toFixed(2)}%`}
                </strong>
              </div>

              <div className="analysis-result-card">
                <span>Prediction created</span>
                <strong>
                  {new Date(
                    prediction.created_at
                  ).toLocaleString()}
                </strong>
              </div>
            </div>

            <div className="analysis-detail">
              <span>Prediction ID</span>
              <code>
                {prediction.id}
              </code>
            </div>

            <div className="analysis-detail">
              <span>Segmentation mask</span>
              <code>
                {prediction.segmentation_path ||
                  "Not available"}
              </code>
            </div>

            <div className="analysis-notice">
              <strong>
                Research prototype — not for clinical use
              </strong>
              <p>
                The displayed probability is an uncalibrated
                voxel-level model score, not the probability
                that a patient has cancer. This model has
                limited validation performance. Its output
                must not be used for diagnosis or treatment
                decisions.
              </p>
            </div>
          </section>

          {/* Interactive CT slice viewer */}
          <CTViewer predictionId={prediction.id} />
        </>
      )}
    </div>
  );
}
