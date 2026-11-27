
import { useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Clock,
  RefreshCw,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { AxiosError } from "axios";

import {
  predictionService,
  reviewService,
  studyService,
} from "../services/api";

import type {
  AuditLog,
  Prediction,
  Review,
  ReviewDecision,
} from "../services/api";

import type { Study } from "../types/study";

import "./Reviews.css";

export default function Reviews() {
  const [studies, setStudies] = useState<Study[]>([]);
  const [selectedStudyId, setSelectedStudyId] = useState("");

  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [selectedPredictionId, setSelectedPredictionId] = useState("");

  const [reviews, setReviews] = useState<Review[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLog[]>([]);

  const [reviewerId, setReviewerId] = useState("reviewer_001");
  const [decision, setDecision] = useState<ReviewDecision>("APPROVED");
  const [comments, setComments] = useState("");

  const [loadingStudies, setLoadingStudies] = useState(true);
  const [loadingDetails, setLoadingDetails] = useState(false);
  const [submitting, setSubmitting] = useState(false);

  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const ctStudies = studies.filter(
    (study) =>
      study.modality.toUpperCase() === "CT" &&
      Boolean(study.orthanc_study_id)
  );

  async function loadStudies() {
    try {
      setLoadingStudies(true);
      setError("");

      const result = await studyService.getStudies();
      setStudies(result);
    } catch {
      setError("Unable to load studies. Check the backend connection.");
    } finally {
      setLoadingStudies(false);
    }
  }

  async function loadStudyDetails(studyId: string) {
    try {
      setLoadingDetails(true);
      setError("");
      setMessage("");

      setPredictions([]);
      setSelectedPredictionId("");
      setReviews([]);
      setAuditLogs([]);

      const [predictionData, reviewData, auditData] =
        await Promise.all([
          predictionService.getPredictions(studyId),
          reviewService.getReviews(studyId),
          reviewService.getAuditLogs(studyId),
        ]);

      setPredictions(predictionData);
      setReviews(reviewData);
      setAuditLogs(auditData);

      if (predictionData.length > 0) {
        setSelectedPredictionId(predictionData[0].id);
      }
    } catch (err) {
      const detail =
        err instanceof AxiosError
          ? err.response?.data?.detail
          : null;

      setError(
        typeof detail === "string"
          ? detail
          : "Unable to load predictions and review history."
      );
    } finally {
      setLoadingDetails(false);
    }
  }

  useEffect(() => {
    void loadStudies();
  }, []);

  useEffect(() => {
    if (selectedStudyId) {
      void loadStudyDetails(selectedStudyId);
    } else {
      setPredictions([]);
      setSelectedPredictionId("");
      setReviews([]);
      setAuditLogs([]);
    }
  }, [selectedStudyId]);

  const selectedPrediction = predictions.find(
    (prediction) => prediction.id === selectedPredictionId
  );

  async function handleSubmitReview() {
    if (!selectedStudyId) {
      setError("Please select a CT study.");
      return;
    }

    if (!selectedPredictionId) {
      setError("Please select a prediction to review.");
      return;
    }

    if (!reviewerId.trim()) {
      setError("Please enter a reviewer ID.");
      return;
    }

    try {
      setSubmitting(true);
      setError("");
      setMessage("");

      await reviewService.createReview(selectedStudyId, {
        prediction_id: selectedPredictionId,
        reviewer_id: reviewerId.trim(),
        decision,
        comments: comments.trim() || null,
      });

      setMessage(`Review successfully submitted: ${decision}.`);
      setComments("");

      await loadStudyDetails(selectedStudyId);
    } catch (err) {
      const detail =
        err instanceof AxiosError
          ? err.response?.data?.detail
          : null;

      setError(
        typeof detail === "string"
          ? detail
          : "Unable to submit the review. Check the backend logs."
      );
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="reviews-page">
      <div className="reviews-intro">
        <div>
          <h2>Review Management</h2>
          <p>
            Review experimental AI predictions and inspect the audit history.
          </p>
        </div>

        <button
          className="reviews-refresh"
          onClick={() => {
            if (selectedStudyId) {
              void loadStudyDetails(selectedStudyId);
            } else {
              void loadStudies();
            }
          }}
          disabled={loadingStudies || loadingDetails}
        >
          <RefreshCw size={16} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="reviews-error" role="alert">
          {error}
        </div>
      )}

      {message && (
        <div className="reviews-success" role="status">
          {message}
        </div>
      )}

      <section className="reviews-panel">
        <div className="reviews-panel-heading">
          <ShieldCheck size={21} />
          <div>
            <h3>Review a prediction</h3>
            <p>
              Select a CT study and an existing AI prediction.
            </p>
          </div>
        </div>

        {loadingStudies ? (
          <p className="reviews-muted">Loading CT studies...</p>
        ) : (
          <div className="reviews-form-grid">
            <div className="reviews-field">
              <label htmlFor="review-study">CT study</label>
              <select
                id="review-study"
                value={selectedStudyId}
                onChange={(event) =>
                  setSelectedStudyId(event.target.value)
                }
              >
                <option value="">Select a CT study</option>
                {ctStudies.map((study) => (
                  <option key={study.id} value={study.id}>
                    {study.id.slice(0, 18)} — {study.study_date || "No date"}
                  </option>
                ))}
              </select>
            </div>

            <div className="reviews-field">
              <label htmlFor="review-prediction">Prediction</label>
              <select
                id="review-prediction"
                value={selectedPredictionId}
                onChange={(event) =>
                  setSelectedPredictionId(event.target.value)
                }
                disabled={!selectedStudyId || loadingDetails || predictions.length === 0}
              >
                <option value="">Select a prediction</option>
                {predictions.map((prediction) => (
                  <option key={prediction.id} value={prediction.id}>
                    {prediction.model_name} — {prediction.id.slice(0, 12)}
                  </option>
                ))}
              </select>
            </div>
          </div>
        )}

        {selectedStudyId && !loadingDetails && predictions.length === 0 && (
          <p className="reviews-muted">
            No predictions found for this study. Run segmentation in AI Analysis first.
          </p>
        )}

        {loadingDetails && (
          <p className="reviews-muted">Loading prediction and review history...</p>
        )}

        {selectedPrediction && (
          <div className="reviews-prediction-summary">
            <div>
              <span>Model</span>
              <strong>{selectedPrediction.model_name}</strong>
            </div>
            <div>
              <span>Prediction ID</span>
              <code>{selectedPrediction.id}</code>
            </div>
            <div>
              <span>Output</span>
              <strong>{selectedPrediction.predicted_class}</strong>
            </div>
          </div>
        )}

        <div className="reviews-divider" />

        <div className="reviews-form-grid">
          <div className="reviews-field">
            <label htmlFor="reviewer-id">Reviewer ID</label>
            <input
              id="reviewer-id"
              value={reviewerId}
              onChange={(event) => setReviewerId(event.target.value)}
              maxLength={100}
              placeholder="Enter reviewer ID"
            />
          </div>

          <div className="reviews-field">
            <label htmlFor="review-decision">Decision</label>
            <select
              id="review-decision"
              value={decision}
              onChange={(event) =>
                setDecision(event.target.value as ReviewDecision)
              }
            >
              <option value="APPROVED">Approve</option>
              <option value="REJECTED">Reject</option>
            </select>
          </div>
        </div>

        <div className="reviews-field reviews-comments-field">
          <label htmlFor="review-comments">Comments (optional)</label>
          <textarea
            id="review-comments"
            value={comments}
            onChange={(event) => setComments(event.target.value)}
            maxLength={1000}
            rows={4}
            placeholder="Add review comments..."
          />
          <span className="reviews-character-count">
            {comments.length}/1000
          </span>
        </div>

        <button
          className={`reviews-submit ${
            decision === "REJECTED" ? "reject" : "approve"
          }`}
          onClick={() => void handleSubmitReview()}
          disabled={
            submitting ||
            loadingDetails ||
            !selectedStudyId ||
            !selectedPredictionId ||
            !reviewerId.trim()
          }
        >
          {submitting ? (
            <>
              <RefreshCw className="reviews-spin" size={17} />
              Submitting review...
            </>
          ) : decision === "APPROVED" ? (
            <>
              <CheckCircle2 size={17} />
              Submit approval
            </>
          ) : (
            <>
              <XCircle size={17} />
              Submit rejection
            </>
          )}
        </button>

        <p className="reviews-disclaimer">
          This is a research review workflow. Approval or rejection records
          a review decision; it does not establish clinical validity.
        </p>
      </section>

      <section className="reviews-panel">
        <div className="reviews-panel-heading">
          <Clock size={21} />
          <div>
            <h3>Review history</h3>
            <p>Previously submitted decisions for this study.</p>
          </div>
        </div>

        {!selectedStudyId ? (
          <p className="reviews-muted">Select a CT study to view its reviews.</p>
        ) : reviews.length === 0 ? (
          <p className="reviews-muted">No reviews recorded for this study yet.</p>
        ) : (
          <div className="reviews-table-wrapper">
            <table className="reviews-table">
              <thead>
                <tr>
                  <th>Decision</th>
                  <th>Reviewer</th>
                  <th>Prediction</th>
                  <th>Comments</th>
                  <th>Date</th>
                </tr>
              </thead>
              <tbody>
                {reviews.map((review) => (
                  <tr key={review.id}>
                    <td>
                      <span
                        className={`review-decision-tag ${review.decision.toLowerCase()}`}
                      >
                        {review.decision === "APPROVED" ? (
                          <CheckCircle2 size={14} />
                        ) : (
                          <XCircle size={14} />
                        )}
                        {review.decision}
                      </span>
                    </td>
                    <td>{review.reviewer_id}</td>
                    <td>
                      <code>{review.prediction_id.slice(0, 12)}...</code>
                    </td>
                    <td>{review.comments || "—"}</td>
                    <td>{new Date(review.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="reviews-panel">
        <div className="reviews-panel-heading">
          <Activity size={21} />
          <div>
            <h3>Audit history</h3>
            <p>System-recorded events associated with this study.</p>
          </div>
        </div>

        {!selectedStudyId ? (
          <p className="reviews-muted">Select a CT study to view its audit events.</p>
        ) : auditLogs.length === 0 ? (
          <p className="reviews-muted">No audit events recorded for this study.</p>
        ) : (
          <div className="audit-list">
            {auditLogs.map((log) => (
              <article className="audit-item" key={log.id}>
                <div className="audit-icon">
                  <Activity size={17} />
                </div>
                <div className="audit-content">
                  <strong>{log.action}</strong>
                  <span>
                    Actor: {log.actor} · {new Date(log.timestamp).toLocaleString()}
                  </span>
                  {log.details && (
                    <details>
                      <summary>Event details</summary>
                      <pre>{JSON.stringify(log.details, null, 2)}</pre>
                    </details>
                  )}
                </div>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
