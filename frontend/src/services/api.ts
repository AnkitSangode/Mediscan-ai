
import axios from "axios";
import type { Study } from "../types/study";

export interface Prediction {
  id: string;
  study_id: string;
  model_name: string;
  predicted_class: string;
  confidence: number | null;
  heatmap_path: string | null;
  segmentation_path: string | null;
  created_at: string;
}

export interface PredictionMetadata {
  prediction_id: string;
  study_id: string;
  model_name: string;
  shape: number[];
  num_slices: number;
  slice_spacing: number;
  pixel_spacing: number[];
}

export type ReviewDecision = "APPROVED" | "REJECTED";

export interface Review {
  id: string;
  study_id: string;
  prediction_id: string;
  reviewer_id: string;
  decision: ReviewDecision;
  comments: string | null;
  created_at: string;
}

export interface ReviewCreate {
  prediction_id: string;
  reviewer_id: string;
  decision: ReviewDecision;
  comments?: string | null;
}

export interface AuditLog {
  id: string;
  study_id: string;
  actor: string;
  action: string;
  details: Record<string, unknown> | null;
  timestamp: string;
}


export interface ClassificationResult {
  model_name: string;
  predicted_class: string;
  predicted_class_id: number;
  confidence: number;
  probabilities: Record<string, number>;
  original_image: string;
  heatmap: string;
  overlay: string;
  heatmap_shape: number[];
  notice: string;
}


const api = axios.create({
  baseURL:
    import.meta.env.VITE_API_BASE_URL ||
    "http://localhost:8000/api/v1",
  timeout: 60000,
});

export const studyService = {
  async getStudies(): Promise<Study[]> {
    const response = await api.get<Study[]>("/studies");
    return response.data;
  },

  async importStudy(orthancStudyId: string): Promise<Study> {
    const response = await api.post<Study>(
      `/studies/import/orthanc/${encodeURIComponent(orthancStudyId)}`
    );
    return response.data;
  },

  async deleteStudy(studyId: string): Promise<void> {
    await api.delete(`/studies/${studyId}`);
  },
};

export const predictionService = {
  async runSegmentation(studyId: string): Promise<Prediction> {
    const response = await api.post<Prediction>(
      `/predictions/studies/${studyId}/run`,
      undefined,
      { timeout: 180000 }
    );
    return response.data;
  },

  async getPredictions(studyId: string): Promise<Prediction[]> {
    const response = await api.get<Prediction[]>(
      `/predictions/studies/${studyId}`
    );
    return response.data;
  },

  async getMetadata(
    predictionId: string
  ): Promise<PredictionMetadata> {
    const response = await api.get<PredictionMetadata>(
      `/predictions/${predictionId}/metadata`
    );
    return response.data;
  },

  async getSlice(
    predictionId: string,
    sliceIndex: number,
    overlay: boolean
  ): Promise<Blob> {
    const response = await api.get(
      `/predictions/${predictionId}/slices/${sliceIndex}`,
      {
        params: { overlay },
        responseType: "blob",
      }
    );
    return response.data;
  },
};

export const classificationService = {
  async analyzeChestXray(
    file: File
  ): Promise<ClassificationResult> {
    const formData = new FormData();
    formData.append("file", file);

    const response = await api.post<ClassificationResult>(
      "/classification/analyze",
      formData,
      {
        timeout: 180000,
      }
    );

    return response.data;
  },
};

export const reviewService = {
  async createReview(
    studyId: string,
    payload: ReviewCreate
  ): Promise<Review> {
    const response = await api.post<Review>(
      `/reviews/studies/${studyId}`,
      payload
    );
    return response.data;
  },

  async getReviews(studyId: string): Promise<Review[]> {
    const response = await api.get<Review[]>(
      `/reviews/studies/${studyId}`
    );
    return response.data;
  },

  async getAuditLogs(studyId: string): Promise<AuditLog[]> {
    const response = await api.get<AuditLog[]>(
      `/reviews/studies/${studyId}/audit-logs`
    );
    return response.data;
  },
};

export default api;
