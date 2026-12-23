
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.prediction_service import predict_email

router = APIRouter(tags=["prediction"])


class PredictionRequest(BaseModel):
    email_text: str = Field(
        ...,
        min_length=1,
        description="Raw email content to analyse",
    )


class PredictionResponse(BaseModel):
    prediction: str
    decision_score: float
    model: str


@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        return predict_email(request.email_text)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Email prediction failed.",
        ) from exc
