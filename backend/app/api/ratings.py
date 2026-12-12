from fastapi import APIRouter, Depends, HTTPException, status
from psycopg.errors import ForeignKeyViolation

from app.api.auth import get_current_user
from app.schemas.ratings import RatingCreate, RatingResponse
from app.services.ratings_service import (
    save_rating,
    get_user_ratings,
    delete_rating,
)


router = APIRouter()


@router.post(
    "/",
    response_model=RatingResponse,
    status_code=status.HTTP_200_OK,
)
def create_or_update_rating(
    rating_data: RatingCreate,
    current_user: dict = Depends(get_current_user),
):
    try:
        return save_rating(
            user_id=current_user["user_id"],
            item_id=rating_data.item_id,
            rating=rating_data.rating,
        )

    except ForeignKeyViolation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Menu item not found",
        )


@router.get("/me", response_model=list[RatingResponse])
def read_my_ratings(
    current_user: dict = Depends(get_current_user),
):
    return get_user_ratings(current_user["user_id"])


@router.delete("/{item_id}")
def remove_my_rating(
    item_id: str,
    current_user: dict = Depends(get_current_user),
):
    deleted_rating = delete_rating(
        current_user["user_id"],
        item_id,
    )

    if deleted_rating is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Rating not found",
        )

    return {
        "message": "Rating deleted successfully",
        "item_id": deleted_rating["item_id"],
    }
