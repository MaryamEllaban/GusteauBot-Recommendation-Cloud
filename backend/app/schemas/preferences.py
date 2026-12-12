from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class UserPreferencesUpdate(BaseModel):
    budget_min_egp: Decimal | None = Field(default=None, ge=0)
    budget_max_egp: Decimal | None = Field(default=None, ge=0)

    preferred_categories: list[str] = Field(default_factory=list)
    dietary_preferences: list[str] = Field(default_factory=list)

    preferred_language: str = Field(default="en", max_length=10)

    @model_validator(mode="after")
    def validate_budget(self):
        if (
            self.budget_min_egp is not None
            and self.budget_max_egp is not None
            and self.budget_min_egp > self.budget_max_egp
        ):
            raise ValueError(
                "Minimum budget cannot exceed maximum budget"
            )

        return self


class UserPreferencesResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user_id: int
    budget_min_egp: Decimal | None
    budget_max_egp: Decimal | None
    preferred_categories: list[str]
    dietary_preferences: list[str]
    preferred_language: str
