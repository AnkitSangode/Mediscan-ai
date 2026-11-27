from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.database.session import Base, engine

# Import models so SQLAlchemy registers them.
from app.models import (
    Study,
    Prediction,
    Review,
    AuditLog,
)

# Import API routers.
from app.api.v1.health import router as health_router
from app.api.v1.studies import router as studies_router
from app.api.v1.predictions import router as predictions_router
from app.api.v1.reviews import router as reviews_router
from app.api.v1.classification import router as classification_router


# Create database tables.
Base.metadata.create_all(bind=engine)


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-assisted medical imaging research platform.",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routers.
app.include_router(
    health_router,
    prefix="/api/v1",
    tags=["Health"],
)

app.include_router(
    studies_router,
    prefix="/api/v1/studies",
    tags=["Studies"],
)

app.include_router(
    predictions_router,
    prefix="/api/v1/predictions",
    tags=["Predictions"],
)

app.include_router(
    reviews_router,
    prefix="/api/v1/reviews",
    tags=["Reviews"],
)

app.include_router(
    classification_router,
    prefix="/api/v1/classification",
    tags=["Classification"],
)


@app.get("/")
def root():
    return {
        "message": "Welcome to MediScan AI",
        "version": settings.APP_VERSION,
        "status": "running",
        "notice": "Educational prototype only. Not for clinical use.",
    }