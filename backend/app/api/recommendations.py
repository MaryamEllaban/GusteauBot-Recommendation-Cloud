from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.auth import get_current_user
from app.services.recommendation_service import (
    get_content_recommendations,
    get_demographic_recommendations,
    get_recommendations,
)

router = APIRouter()


@router.get("/me")
def read_my_recommendations(
    limit: int = Query(default=10, ge=1, le=50),
    model: str = Query(default="h2"),
    current_user: dict = Depends(get_current_user),
):
    """
    Return recommendations for the authenticated user.

    model=h2      -> existing H2 hybrid recommender (default)
    model=content -> live TF-IDF Content-Based recommender
    """

    selected_model = model.strip().lower()

    try:
        if selected_model == "h2":
            return get_recommendations(
                user_id=current_user["user_id"],
                limit=limit,
            )

        if selected_model == "content":
            return get_content_recommendations(
                user_id=current_user["user_id"],
                limit=limit,
            )

        if selected_model == "demographic":
            return get_demographic_recommendations(
                user_id=current_user["user_id"],
                limit=limit,
            )

        raise HTTPException(
            status_code=400,
            detail="Unsupported model. Choose h2, content, or demographic.",
        )

    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
