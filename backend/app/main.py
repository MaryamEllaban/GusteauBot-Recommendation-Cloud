from fastapi import FastAPI

from app.api.menu import router as menu_router
from app.api.auth import router as auth_router
from app.api.preferences import router as preferences_router
from app.api.ratings import router as ratings_router
from app.api.recommendations import router as recommendations_router


app = FastAPI(
    title="GusteauBot Recommendation Cloud",
    description="Hybrid Food Recommendation System API",
    version="0.1.0",
)


app.include_router(
    menu_router,
    prefix="/api/v1/menu",
    tags=["Menu"],
)

app.include_router(
    auth_router,
    prefix="/api/v1/auth",
    tags=["Authentication"],
)

app.include_router(
    preferences_router,
    prefix="/api/v1/preferences",
    tags=["User Preferences"],
)

app.include_router(
    ratings_router,
    prefix="/api/v1/ratings",
    tags=["Ratings"],
)

app.include_router(
    recommendations_router,
    prefix="/api/v1/recommendations",
    tags=["Recommendations"],
)


@app.get("/")
def root():
    return {
        "message": "Welcome to GusteauBot Recommendation Cloud",
        "status": "running",
        "version": "0.1.0",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
    }
