from fastapi import FastAPI
from routes.backorder import router as backorder_router

app = FastAPI(
    title="Supply Chain Intelligence - Backorder API",
    description="Backorder prediction and explainable AI service",
    version="1.0.0"
)

# Register the backorder prediction endpoints
app.include_router(backorder_router)


@app.get("/")
def home():
    return {
        "message": "Supply Chain Backorder API is running",
        "module": "Backorder Prediction & Explainable AI"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }