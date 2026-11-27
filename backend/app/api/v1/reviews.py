from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models.study import Study
from app.models.prediction import Prediction
from app.models.review import Review
from app.models.audit_log import AuditLog
from app.schemas.review import (
    ReviewCreate,
    ReviewResponse,
    AuditLogResponse,
)

router = APIRouter()


@router.post(
    "/studies/{study_id}",
    response_model=ReviewResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_review(
    study_id: str,
    payload: ReviewCreate,
    db: Session = Depends(get_db),
):
    # 1. Verify that the study exists.
    study = (
        db.query(Study)
        .filter(Study.id == study_id)
        .first()
    )

    if study is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study not found",
        )

    # 2. Verify that the prediction exists and belongs to this study.
    prediction = (
        db.query(Prediction)
        .filter(
            Prediction.id == payload.prediction_id,
            Prediction.study_id == study_id,
        )
        .first()
    )

    if prediction is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction not found for this study",
        )

    try:
        # 3. Save the review.
        review = Review(
            study_id=study_id,
            prediction_id=payload.prediction_id,
            reviewer_id=payload.reviewer_id,
            decision=payload.decision,
            comments=payload.comments,
        )

        db.add(review)
        db.flush()

        # 4. Record the corresponding audit event.
        audit_log = AuditLog(
            study_id=study_id,
            actor=payload.reviewer_id,
            action=f"REVIEW_{payload.decision}",
            details={
                "review_id": review.id,
                "prediction_id": payload.prediction_id,
                "decision": payload.decision,
                "comments": payload.comments,
            },
        )

        db.add(audit_log)

        # 5. Commit both records together.
        db.commit()
        db.refresh(review)

        return review

    except Exception:
        db.rollback()
        raise


@router.get(
    "/studies/{study_id}",
    response_model=list[ReviewResponse],
)
def get_study_reviews(
    study_id: str,
    db: Session = Depends(get_db),
):
    study = (
        db.query(Study)
        .filter(Study.id == study_id)
        .first()
    )

    if study is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study not found",
        )

    reviews = (
        db.query(Review)
        .filter(Review.study_id == study_id)
        .order_by(Review.created_at.desc())
        .all()
    )

    return reviews


@router.get(
    "/studies/{study_id}/audit-logs",
    response_model=list[AuditLogResponse],
)
def get_study_audit_logs(
    study_id: str,
    db: Session = Depends(get_db),
):
    study = (
        db.query(Study)
        .filter(Study.id == study_id)
        .first()
    )

    if study is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Study not found",
        )

    audit_logs = (
        db.query(AuditLog)
        .filter(AuditLog.study_id == study_id)
        .order_by(AuditLog.timestamp.desc())
        .all()
    )

    return audit_logs