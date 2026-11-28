"""Request and response schemas for the serving API.

The Literal types below are generated from the category domains in
src.features, so the API accepts exactly the categories the model was
trained on and rejects anything else with a 422 before it reaches the
model. Numeric fields carry the ranges observed in the training data.
"""

from typing import Literal

from pydantic import BaseModel, Field

from src.features import CATEGORY_DOMAINS, NUMERIC_RANGES

Workclass = Literal[tuple(CATEGORY_DOMAINS["workclass"])]  # type: ignore[valid-type]
Education = Literal[tuple(CATEGORY_DOMAINS["education"])]  # type: ignore[valid-type]
MaritalStatus = Literal[tuple(CATEGORY_DOMAINS["marital-status"])]  # type: ignore[valid-type]
Occupation = Literal[tuple(CATEGORY_DOMAINS["occupation"])]  # type: ignore[valid-type]
Relationship = Literal[tuple(CATEGORY_DOMAINS["relationship"])]  # type: ignore[valid-type]
Race = Literal[tuple(CATEGORY_DOMAINS["race"])]  # type: ignore[valid-type]
Sex = Literal[tuple(CATEGORY_DOMAINS["sex"])]  # type: ignore[valid-type]
NativeCountry = Literal[tuple(CATEGORY_DOMAINS["native-country"])]  # type: ignore[valid-type]

AGE_MIN, AGE_MAX = NUMERIC_RANGES["age"]
GAIN_MIN, GAIN_MAX = NUMERIC_RANGES["capital-gain"]
LOSS_MIN, LOSS_MAX = NUMERIC_RANGES["capital-loss"]
HOURS_MIN, HOURS_MAX = NUMERIC_RANGES["hours-per-week"]


class IncomeFeatures(BaseModel):
    """One census record to score. Field names are snake_case; the
    translation to dataset column names happens in src.features."""

    age: int = Field(ge=AGE_MIN, le=AGE_MAX, description="Age in years")
    workclass: Workclass
    education: Education
    marital_status: MaritalStatus
    occupation: Occupation
    relationship: Relationship
    race: Race
    sex: Sex
    capital_gain: int = Field(ge=GAIN_MIN, le=GAIN_MAX)
    capital_loss: int = Field(ge=LOSS_MIN, le=LOSS_MAX)
    hours_per_week: int = Field(ge=HOURS_MIN, le=HOURS_MAX)
    native_country: NativeCountry


class BatchPredictRequest(BaseModel):
    instances: list[IncomeFeatures] = Field(min_length=1, max_length=100)


class Prediction(BaseModel):
    label: str = Field(description="'>50K' or '<=50K'")
    income_over_50k: bool
    probability: float = Field(description="Model probability of >50K")
    threshold: float
    model_name: str
    model_version: str


class BatchPredictResponse(BaseModel):
    predictions: list[Prediction]
    count: int
