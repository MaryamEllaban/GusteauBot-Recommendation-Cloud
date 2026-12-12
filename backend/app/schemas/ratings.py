from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class RatingCreate(BaseModel):
    item_id: str = Field(min_length=1, max_length=20)
    rating: int = Field(ge=1, le=5)


class RatingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user_id: int
    item_id: str
    rating: int
    created_at: datetime
    updated_at: datetime
