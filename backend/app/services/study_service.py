
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.study import Study
from app.schemas.study import StudyCreate


def create_study(db: Session, study_data: StudyCreate) -> Study:
    study = Study(
        modality=study_data.modality.strip().upper(),
        study_date=study_data.study_date,
        orthanc_study_id=study_data.orthanc_study_id,
        status="UPLOADED",
    )

    db.add(study)
    db.commit()
    db.refresh(study)

    return study


def get_studies(
    db: Session,
    skip: int = 0,
    limit: int = 50,
) -> list[Study]:
    statement = (
        select(Study)
        .where(Study.status != "DELETED")
        .order_by(Study.created_at.desc())
        .offset(skip)
        .limit(limit)
    )

    return list(db.scalars(statement).all())


def get_study_by_id(db: Session, study_id: str) -> Study | None:
    statement = select(Study).where(
        Study.id == study_id,
        Study.status != "DELETED",
    )

    return db.scalar(statement)


def soft_delete_study(db: Session, study: Study) -> None:
    study.status = "DELETED"
    db.commit()
