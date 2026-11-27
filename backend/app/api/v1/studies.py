
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.schemas.study import StudyCreate, StudyResponse
from app.services.study_service import (
    create_study,
    get_studies,
    get_study_by_id,
    soft_delete_study,
)
from app.services.orthanc_service import fetch_orthanc_study


router = APIRouter()


@router.post(
    "",
    response_model=StudyResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_study_endpoint(
    study_data: StudyCreate,
    db: Session = Depends(get_db),
):
    try:
        return create_study(db, study_data)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A study with this Orthanc study ID already exists.",
        )


@router.post(
    "/import/orthanc/{orthanc_study_id}",
    response_model=StudyResponse,
    status_code=status.HTTP_201_CREATED,
)
def import_study_from_orthanc(
    orthanc_study_id: str,
    db: Session = Depends(get_db),
):
    # Retrieve study metadata from Orthanc.
    orthanc_data = fetch_orthanc_study(orthanc_study_id)

    # Convert Orthanc metadata into our application schema.
    study_data = StudyCreate(
        orthanc_study_id=orthanc_data["orthanc_study_id"],
        modality=orthanc_data["modality"],
        study_date=orthanc_data["study_date"],
    )

    # Save the study in our database.
    try:
        return create_study(db, study_data)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This Orthanc study has already been imported.",
        )


@router.get("", response_model=list[StudyResponse])
def list_studies_endpoint(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    db: Session = Depends(get_db),
):
    return get_studies(db, skip=skip, limit=limit)


@router.get("/{study_id}", response_model=StudyResponse)
def get_study_endpoint(
    study_id: str,
    db: Session = Depends(get_db),
):
    study = get_study_by_id(db, study_id)

    if study is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study not found.",
        )

    return study


@router.delete(
    "/{study_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_study_endpoint(
    study_id: str,
    db: Session = Depends(get_db),
):
    study = get_study_by_id(db, study_id)

    if study is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study not found.",
        )

    soft_delete_study(db, study)

    return Response(status_code=status.HTTP_204_NO_CONTENT)
