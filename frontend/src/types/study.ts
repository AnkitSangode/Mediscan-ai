
export interface Study {
  id: string;
  orthanc_study_id: string | null;
  modality: string;
  study_date: string | null;
  status: string;
  created_at: string;
}
