"""
FastAPI application for ML model inference.
"""
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import sys
from loguru import logger

from ml_engineer_exam.prediction import run_prediction
from ml_engineer_exam.config import MLConfig

# Configure logger
logger.remove()
logger.add(sys.stdout, level="INFO")

app = FastAPI(
    title="ML Engineer Exam - Inference API",
    description="API for California housing price predictions using trained ML models",
    version="0.3.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionInput(BaseModel):
    """Input data model for predictions."""
    MedInc: float = Field(..., description="Median income in block group")
    HouseAge: float = Field(..., description="Median house age in block group")
    AveRooms: float = Field(..., description="Average number of rooms per household")
    AveBedrms: float = Field(..., description="Average number of bedrooms per household")
    Population: float = Field(..., description="Block group population")
    AveOccup: float = Field(..., description="Average number of household members")
    Latitude: float = Field(..., description="Block group latitude")
    Longitude: float = Field(..., description="Block group longitude")

    class Config:
        json_schema_extra = {
            "example": {
                "MedInc": 1.6812,
                "HouseAge": 25.0,
                "AveRooms": 4.192200557103064,
                "AveBedrms": 1.0222841225626742,
                "Population": 1392.0,
                "AveOccup": 3.877437325905293,
                "Latitude": 36.06,
                "Longitude": -119.01
            }
        }


class BatchPredictionInput(BaseModel):
    """Input data model for batch predictions."""
    data: List[PredictionInput] = Field(..., description="List of input data for batch predictions")


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    prediction: float = Field(..., description="Predicted house price (in $100,000s)")
    model_name: str = Field(..., description="Name of the model used")
    input_data: Dict = Field(..., description="Echo of input data")


class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[float] = Field(..., description="List of predicted house prices (in $100,000s)")
    model_name: str = Field(..., description="Name of the model used")
    count: int = Field(..., description="Number of predictions made")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    version: str
    models_loaded: Dict[str, bool]


class ModelInfo(BaseModel):
    """Model metadata."""
    name: str
    path: str
    exists: bool
    size_bytes: Optional[int] = None


# Model cache
_models_cache = {}
_scalers_cache = {}
_available_models = ["linear", "ridge", "random_forest"]


def load_model(model_name: str):
    """Load model and scaler into cache if not already loaded."""
    if model_name not in _models_cache:
        try:
            config = MLConfig(model_name=model_name)
            logger.info(f"Loading model: {model_name} from {config.model_path}")

            if not config.model_path.exists():
                raise FileNotFoundError(f"Model file not found: {config.model_path}")

            model = joblib.load(config.model_path)
            scaler_path = config.model_path.with_name('scaler.joblib')

            if not scaler_path.exists():
                raise FileNotFoundError(f"Scaler file not found: {scaler_path}")

            scaler = joblib.load(scaler_path)

            _models_cache[model_name] = model
            _scalers_cache[model_name] = scaler

            logger.info(f"Successfully loaded model: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {str(e)}")
            raise


@app.on_event("startup")
async def startup_event():
    """Load all models on startup."""
    logger.info("Starting up ML Inference API...")
    for model_name in _available_models:
        try:
            load_model(model_name)
            logger.info(f"Preloaded model: {model_name}")
        except Exception as e:
            logger.warning(f"Failed to preload model {model_name}: {str(e)}")
    logger.info("Startup complete!")


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "ML Engineer Exam - Inference API",
        "version": "0.3.0",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "predict": "/predict/{model_name}",
            "batch_predict": "/batch-predict/{model_name}",
            "models": "/models"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint."""
    models_status = {}
    for model_name in _available_models:
        models_status[model_name] = model_name in _models_cache

    return HealthResponse(
        status="healthy",
        version="0.3.0",
        models_loaded=models_status
    )


@app.get("/models", tags=["Models"])
async def list_models():
    """List available models and their status."""
    models_info = []

    for model_name in _available_models:
        config = MLConfig(model_name=model_name)
        model_path = config.model_path
        exists = model_path.exists()
        size = model_path.stat().st_size if exists else None

        models_info.append(
            ModelInfo(
                name=model_name,
                path=str(model_path),
                exists=exists,
                size_bytes=size
            )
        )

    return {
        "available_models": _available_models,
        "loaded_models": list(_models_cache.keys()),
        "models_info": models_info
    }


@app.post("/predict/{model_name}", response_model=PredictionResponse, tags=["Prediction"])
async def predict(model_name: str, input_data: PredictionInput):
    """
    Make a prediction using the specified model.

    Args:
        model_name: Name of the model to use (linear, ridge, random_forest)
        input_data: Input features for prediction

    Returns:
        Predicted house price and metadata
    """
    if model_name not in _available_models:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_name}' not found. Available models: {_available_models}"
        )

    try:
        # Load model if not in cache
        if model_name not in _models_cache:
            load_model(model_name)

        # Convert input to DataFrame
        data_dict = input_data.dict()
        data = pd.DataFrame([data_dict])

        # Make prediction
        model = _models_cache[model_name]
        scaler = _scalers_cache[model_name]

        predictions = run_prediction(model=model, data=data, scaler=scaler)

        return PredictionResponse(
            prediction=float(predictions[0]),
            model_name=model_name,
            input_data=data_dict
        )

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/batch-predict/{model_name}", response_model=BatchPredictionResponse, tags=["Prediction"])
async def batch_predict(model_name: str, batch_input: BatchPredictionInput):
    """
    Make batch predictions using the specified model.

    Args:
        model_name: Name of the model to use (linear, ridge, random_forest)
        batch_input: List of input features for batch prediction

    Returns:
        List of predicted house prices and metadata
    """
    if model_name not in _available_models:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Model '{model_name}' not found. Available models: {_available_models}"
        )

    try:
        # Load model if not in cache
        if model_name not in _models_cache:
            load_model(model_name)

        # Convert input list to DataFrame
        data_dicts = [item.dict() for item in batch_input.data]
        data = pd.DataFrame(data_dicts)

        # Make predictions
        model = _models_cache[model_name]
        scaler = _scalers_cache[model_name]

        predictions = run_prediction(model=model, data=data, scaler=scaler)

        return BatchPredictionResponse(
            predictions=[float(p) for p in predictions],
            model_name=model_name,
            count=len(predictions)
        )

    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
