from fastapi import APIRouter
from sqlalchemy import text

from app.database.session import engine

router = APIRouter()


@router.get("/health")
def health_check():

    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "application": "MediScan AI",
            "database": "connected",
        }

    except Exception as exc:
        return {
            "status": "degraded",
            "application": "MediScan AI",
            "database": "disconnected",
            "error": str(exc),
        }