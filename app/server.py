# Written by Zane Zhe An Wu, September 2025

from fastapi import FastAPI, HTTPException
import joblib
import numpy as np
import pandas as pd
import polars as pl
from typing import List, Union, Dict
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

model = joblib.load("app/bpm_pred_lgbm_model.joblib")

# Expected features based on test.csv (all columns except 'id')
EXPECTED_FEATURES = [
    'RhythmScore', 'AudioLoudness', 'VocalContent', 'AcousticQuality', 
    'InstrumentalScore', 'LivePerformanceLikelihood', 'MoodScore', 
    'TrackDurationMs', 'Energy'
]

EXPECTED_FEATURE_COUNT = len(EXPECTED_FEATURES)

# Define reasonable ranges based on test.csv data analysis
FEATURE_RANGES = {
    'RhythmScore': (0, 1),                    # Rhythm score 0-1
    'AudioLoudness': (-60, 5),                # Loudness in dB
    'VocalContent': (0, 1),                   # Vocal content 0-1
    'AcousticQuality': (0, 1),                # Acoustic quality 0-1
    'InstrumentalScore': (0, 1),              # Instrumental score 0-1
    'LivePerformanceLikelihood': (0, 1),      # Live performance likelihood 0-1
    'MoodScore': (0, 1),                      # Mood score 0-1
    'TrackDurationMs': (10000, 600000),       # Duration 10s to 10min
    'Energy': (0, 1)                          # Energy 0-1
}

def apply_feature_engineering(input_data: Dict) -> np.ndarray:
    """
    Apply the same feature engineering pipeline as used in training.
    Transforms raw input features to match the model's expected input.
    
    Args:
        input_data: Dictionary with raw feature values
    
    Returns:
        np.ndarray: Engineered features array for model prediction
    """
    try:
        # Convert input to polars DataFrame
        df = pl.DataFrame([input_data])
        
        # 1. Interaction Features
        df = df.with_columns(
            (pl.col("MoodScore") * pl.col("RhythmScore")).alias("MoodRhythm"),
            (pl.col("LivePerformanceLikelihood") * pl.col("AudioLoudness")).alias("PerformanceIntensity"),
            (pl.col("RhythmScore") * pl.col("Energy")).alias("RhythmEnergy"),
            (pl.col("MoodScore") * pl.col("AcousticQuality")).alias("MoodAcoustic")
        )

        # 2. Polynomial Features
        df = df.with_columns((pl.col("Energy") ** 2).alias("Energy_squared"))

        # 5. Outlier Flags
        # Add binary columns indicating if a value is an outlier for each feature
        for col in [c for c in df.columns if c not in ["id"]]:
            mean = df[col].mean()
            std = df[col].std()
            
            # Handle single row case where std is None
            if std is None or std == 0:
                # For single row or constant values, mark as not outlier
                df = df.with_columns(
                    pl.lit(False).alias(f"{col}_is_outlier")
                )
            else:
                df = df.with_columns(
                    ((pl.col(col) - mean).abs() > 3 * std).alias(f"{col}_is_outlier")
                )

        # 6. Ratios
        df = df.with_columns((pl.col("Energy") / (pl.col("TrackDurationMs") + 1)).alias("Energy_per_Duration"))

        # 8. Log Transformations
        log_transform_cols = [
            "AudioLoudness",
            "VocalContent",
            "AcousticQuality",
            "InstrumentalScore",
            "LivePerformanceLikelihood"
        ]

        for col_name in log_transform_cols:
            # If the column contains negative values, use log1p(abs(x)) * sign(x)
            if df[col_name].min() <= 0:
                df = df.with_columns(
                    (pl.col(col_name).abs().log1p() * pl.col(col_name).sign()).alias(f"log_{col_name}")
                )
            else:
                df = df.with_columns(
                    (pl.col(col_name).log1p()).alias(f"log_{col_name}")
                )

        # 9. Temporal Features
        df = df.with_columns(
            (pl.col("TrackDurationMs") / 60000).alias("TrackDurationMinutes")
        )
        
        # Drop the id column if present and convert to numpy array
        feature_df = df.drop(['id']) if 'id' in df.columns else df
        features_array = feature_df.to_numpy()
        
        logger.info(f"Feature engineering completed. Final shape: {features_array.shape}")
        return features_array
        
    except Exception as e:
        logger.error(f"Feature engineering error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Feature engineering failed: {str(e)}"
        )

def validate_features(input_data: Dict) -> np.ndarray:
    """
    Validate feature integrity for input matching test.csv structure.
    
    Args:
        input_data: Dictionary with feature values (can include 'id' which will be ignored)
    
    Returns:
        np.ndarray: Validated features array for model prediction
    
    Raises:
        HTTPException: If validation fails
    """
    try:
        # Extract features in the correct order (excluding 'id' if present)
        features = []
        missing_features = []
        
        for feature_name in EXPECTED_FEATURES:
            if feature_name in input_data:
                features.append(input_data[feature_name])
            else:
                missing_features.append(feature_name)
        
        # Check if all required features are present
        if missing_features:
            raise HTTPException(
                status_code=400,
                detail=f"Missing required features: {missing_features}"
            )
        
        # Convert to numpy array
        features_array = np.array(features, dtype=float)
        
        # Check 1: Feature count validation
        if len(features) != EXPECTED_FEATURE_COUNT:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {EXPECTED_FEATURE_COUNT} features, got {len(features)}"
            )
        
        # Check 2: Missing values validation
        if np.any(np.isnan(features_array)) or np.any(np.isinf(features_array)):
            nan_indices = np.where(np.isnan(features_array) | np.isinf(features_array))[0]
            nan_features = [EXPECTED_FEATURES[i] for i in nan_indices]
            raise HTTPException(
                status_code=400,
                detail=f"Invalid values (NaN/Inf) found in features: {nan_features}"
            )
        
        # Check 3: Data type validation
        for i, (feature_name, value) in enumerate(zip(EXPECTED_FEATURES, features)):
            if not isinstance(value, (int, float)):
                raise HTTPException(
                    status_code=400,
                    detail=f"Feature '{feature_name}' has invalid type: {type(value).__name__}. Expected numeric value."
                )
        
        # Check 4: Range validation
        out_of_range = []
        for i, (feature_name, value) in enumerate(zip(EXPECTED_FEATURES, features)):
            if feature_name in FEATURE_RANGES:
                min_val, max_val = FEATURE_RANGES[feature_name]
                if not (min_val <= value <= max_val):
                    out_of_range.append({
                        'feature': feature_name,
                        'value': value,
                        'expected_range': [min_val, max_val]
                    })
        
        if out_of_range:
            raise HTTPException(
                status_code=400,
                detail=f"Features out of expected range: {out_of_range}"
            )
        
        logger.info(f"Feature validation passed for {len(features)} features")
        return features_array.reshape(1, -1)
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Feature validation error: {str(e)}"
        )

def log_prediction_info(features: np.ndarray, prediction: np.ndarray):
    """Log prediction information for monitoring."""
    logger.info(f"Prediction made - Features shape: {features.shape}, "
               f"Feature stats: min={features.min():.3f}, max={features.max():.3f}, "
               f"mean={features.mean():.3f}, std={features.std():.3f}")
    logger.info(f"Prediction result: {prediction}")

app = FastAPI(title="BPM Prediction API", version="1.0.0")

@app.get("/")
def read_root():
    return {
        "message": "BPM Prediction API with Feature Engineering", 
        "version": "1.0.0",
        "status": "healthy",
        "endpoints": ["/predict", "/model-info", "/health", "/sample-input", "/debug-features"],
        "description": "API expects raw input features matching test.csv structure. Feature engineering is applied automatically.",
        "note": "Input 9 raw features, API applies transformations, model receives ~35+ engineered features"
    }

@app.get("/sample-input")
def get_sample_input():
    """Get a sample input format for the prediction endpoint."""
    return {
        "description": "Sample input format for /predict endpoint",
        "sample_input": {
            "RhythmScore": 0.410013005,
            "AudioLoudness": -16.79496685,
            "VocalContent": 0.0235,
            "AcousticQuality": 0.232909636,
            "InstrumentalScore": 0.01268883,
            "LivePerformanceLikelihood": 0.271585461,
            "MoodScore": 0.664321456,
            "TrackDurationMs": 302901.5498,
            "Energy": 0.424866667
        },
        "note": "Values should match the ranges and types from test.csv. 'id' field is optional and will be ignored if provided.",
        "feature_engineering_note": "Raw features will be automatically transformed using the same pipeline as training"
    }

@app.post("/debug-features")
def debug_features(data: dict):
    """
    Debug endpoint to see what engineered features look like for given input.
    Shows the feature engineering transformation without making a prediction.
    """
    try:
        # Validate raw input
        validate_features(data)
        
        # Apply feature engineering
        engineered_features = apply_feature_engineering(data)
        
        # Convert back to polars for inspection
        df = pl.DataFrame([data])
        
        # Apply the same transformations to get column names
        df = df.with_columns(
            (pl.col("MoodScore") * pl.col("RhythmScore")).alias("MoodRhythm"),
            (pl.col("LivePerformanceLikelihood") * pl.col("AudioLoudness")).alias("PerformanceIntensity"),
            (pl.col("RhythmScore") * pl.col("Energy")).alias("RhythmEnergy"),
            (pl.col("MoodScore") * pl.col("AcousticQuality")).alias("MoodAcoustic")
        )
        df = df.with_columns((pl.col("Energy") ** 2).alias("Energy_squared"))
        
        for col in [c for c in df.columns if c not in ["id"]]:
            mean = df[col].mean()
            std = df[col].std()
            
            # Handle single row case where std is None
            if std is None or std == 0:
                # For single row or constant values, mark as not outlier
                df = df.with_columns(
                    pl.lit(False).alias(f"{col}_is_outlier")
                )
            else:
                df = df.with_columns(
                    ((pl.col(col) - mean).abs() > 3 * std).alias(f"{col}_is_outlier")
                )
        
        df = df.with_columns((pl.col("Energy") / (pl.col("TrackDurationMs") + 1)).alias("Energy_per_Duration"))
        
        log_transform_cols = ["AudioLoudness", "VocalContent", "AcousticQuality", "InstrumentalScore", "LivePerformanceLikelihood"]
        for col_name in log_transform_cols:
            if df[col_name].min() <= 0:
                df = df.with_columns(
                    (pl.col(col_name).abs().log1p() * pl.col(col_name).sign()).alias(f"log_{col_name}")
                )
            else:
                df = df.with_columns(
                    (pl.col(col_name).log1p()).alias(f"log_{col_name}")
                )
        
        df = df.with_columns(
            (pl.col("TrackDurationMs") / 60000).alias("TrackDurationMinutes")
        )
        
        # Drop id if present
        feature_df = df.drop(['id']) if 'id' in df.columns else df
        feature_dict = feature_df.to_pandas().iloc[0].to_dict()
        
        return {
            "raw_input": {feature: data.get(feature) for feature in EXPECTED_FEATURES},
            "engineered_features": feature_dict,
            "raw_feature_count": len(EXPECTED_FEATURES),
            "engineered_feature_count": len(feature_dict),
            "feature_array_shape": engineered_features.shape
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Debug features error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Debug features failed: {str(e)}"
        )

@app.get("/health")
def health_check():
    """Comprehensive health check including model validation with feature engineering."""
    try:
        # Test model with dummy data matching test.csv structure
        dummy_data = {
            'RhythmScore': 0.5,
            'AudioLoudness': -10.0,
            'VocalContent': 0.1,
            'AcousticQuality': 0.3,
            'InstrumentalScore': 0.2,
            'LivePerformanceLikelihood': 0.4,
            'MoodScore': 0.6,
            'TrackDurationMs': 200000.0,
            'Energy': 0.7
        }
        
        # Validate raw features
        validate_features(dummy_data)
        
        # Apply feature engineering
        engineered_features = apply_feature_engineering(dummy_data)
        
        # Test prediction
        test_prediction = model.predict(engineered_features)
        
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_accessible": True,
            "test_prediction_successful": True,
            "feature_engineering_working": True,
            "expected_raw_features": EXPECTED_FEATURES,
            "expected_raw_feature_count": EXPECTED_FEATURE_COUNT,
            "engineered_feature_count": engineered_features.shape[1],
            "test_prediction_value": float(test_prediction[0]) if isinstance(test_prediction, np.ndarray) else float(test_prediction),
            "timestamp": "2025-09-15"
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"System unhealthy: {str(e)}"
        )

@app.post("/predict")
def predict(data: dict):
    """
    Predict BPM from audio features matching test.csv structure.
    
    Expected input format (can include 'id' which will be ignored):
    {
        "RhythmScore": 0.41,
        "AudioLoudness": -16.79,
        "VocalContent": 0.0235,
        "AcousticQuality": 0.232,
        "InstrumentalScore": 0.012,
        "LivePerformanceLikelihood": 0.271,
        "MoodScore": 0.664,
        "TrackDurationMs": 302901.5,
        "Energy": 0.424
    }
    """
    try:
        # First validate the raw input features
        validate_features(data)
        
        # Apply feature engineering pipeline
        engineered_features = apply_feature_engineering(data)
        
        # Make prediction with engineered features
        prediction = model.predict(engineered_features)
        
        # Log prediction info
        log_prediction_info(engineered_features, prediction)
        
        # Process prediction result
        if isinstance(prediction, np.ndarray) and len(prediction) > 0:
            predicted_bpm = float(prediction[0])
        else:
            predicted_bpm = float(prediction)
        
        # Extract input values for response
        input_features = {feature: data.get(feature) for feature in EXPECTED_FEATURES}
        
        return {
            "predicted_bpm": predicted_bpm,
            "input_features": input_features,
            "raw_feature_count": len(EXPECTED_FEATURES),
            "engineered_feature_count": engineered_features.shape[1],
            "model_confidence": "high" if 60 <= predicted_bpm <= 200 else "low",
            "validation_passed": True,
            "feature_engineering_applied": True
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.get("/model-info")
def get_model_info():
    """Get information about the model and expected features."""
    return {
        "model_type": type(model).__name__,
        "expected_raw_features": EXPECTED_FEATURES,
        "expected_raw_feature_count": EXPECTED_FEATURE_COUNT,
        "supported_feature_ranges": FEATURE_RANGES,
        "model_loaded": True,
        "data_format": "Same as test.csv (excluding 'id' column)",
        "feature_engineering": {
            "description": "Raw features are automatically transformed using feature engineering pipeline",
            "transformations": [
                "Interaction features (MoodRhythm, PerformanceIntensity, RhythmEnergy, MoodAcoustic)",
                "Polynomial features (Energy_squared)",
                "Outlier flags for all features",
                "Ratios (Energy_per_Duration)",
                "Log transformations for AudioLoudness, VocalContent, AcousticQuality, InstrumentalScore, LivePerformanceLikelihood",
                "Temporal features (TrackDurationMinutes)"
            ]
        }
    }

