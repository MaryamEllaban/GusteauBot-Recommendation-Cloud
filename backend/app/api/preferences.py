from fastapi import APIRouter, Depends

from app.api.auth import get_current_user
from app.schemas.preferences import (
    UserPreferencesResponse,
    UserPreferencesUpdate,
)
from app.services.preferences_service import (
    get_user_preferences,
    save_user_preferences,
)


router = APIRouter()


@router.get("/me", response_model=UserPreferencesResponse)
def read_my_preferences(
    current_user: dict = Depends(get_current_user),
):
    return get_user_preferences(current_user["user_id"])


@router.put("/me", response_model=UserPreferencesResponse)
def update_my_preferences(
    preferences: UserPreferencesUpdate,
    current_user: dict = Depends(get_current_user),
):
    return save_user_preferences(
        current_user["user_id"],
        preferences,
    )
