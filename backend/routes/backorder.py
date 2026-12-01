
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.backorder_service import predict_backorder, FEATURES


router = APIRouter(
    prefix="/api/backorder",
    tags=["Backorder Prediction"]
)


class BackorderRequest(BaseModel):
    sku_id: str
    warehouse_id: str
    features: dict[str, float] = Field(
        description="Dictionary containing all 21 model input features"
    )


@router.post("/predict")
def predict(request: BackorderRequest):
    try:
        missing_features = [
            feature for feature in FEATURES
            if feature not in request.features
        ]

        if missing_features:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Missing required model features",
                    "missing_features": missing_features
                }
            )

        result = predict_backorder(
            sku_id=request.sku_id,
            warehouse_id=request.warehouse_id,
            features=request.features
        )

        return result

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Backorder prediction failed: {str(error)}"
        )
