# FastAPI Integration - Docker Containerization - AWS EC2 Deployment of the Kaggle Playground Series S5E9 Project

A FastAPI-based REST API for predicting BeatsPerMinute(BPM) for the Kaggle Playground Series S5E9 competition.

Docker image building and pushing to DockerHub instructions in "Docker Build/Run/Push to DockerHub Handbook.pdf".

Running on AWS EC2 instance instructions in "AWS EC2 Docker Pull Handbook.pdf".

## Features

- **High-Performance Prediction**: Uses a trained LightGBM model for accurate BPM prediction
- **Feature Engineering Pipeline**: Automatically applies 35+ engineered features from 9 raw inputs
- **Comprehensive Validation**: Input validation with detailed error messages
- **Health Monitoring**: Built-in health checks and system monitoring
- **Debug Tools**: Feature inspection endpoints for development
- **Docker Ready**: Containerized deployment with Docker

## API Endpoints

### Core Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API information and available endpoints |
| `/predict` | POST | Predict BPM from audio features |
| `/health` | GET | System health check with model validation |
| `/model-info` | GET | Model details and feature specifications |
| `/sample-input` | GET | Example input format |
| `/debug-features` | POST | Debug feature engineering transformations |

### Making Predictions

**Endpoint**: `POST /predict`

**Input Format**:
```json
{
    "RhythmScore": 0.410013005,
    "AudioLoudness": -16.79496685,
    "VocalContent": 0.0235,
    "AcousticQuality": 0.232909636,
    "InstrumentalScore": 0.01268883,
    "LivePerformanceLikelihood": 0.271585461,
    "MoodScore": 0.664321456,
    "TrackDurationMs": 302901.5498,
    "Energy": 0.424866667
}
```

**Response**:
```json
{
    "predicted_bpm": 125.3,
    "input_features": { ... },
    "raw_feature_count": 9,
    "engineered_feature_count": 35,
    "model_confidence": "high",
    "validation_passed": true,
    "feature_engineering_applied": true
}
```

## Testing the API

### Quick Test

```bash
# Health check
curl http://localhost:8000/health

# Get sample input format
curl http://localhost:8000/sample-input

# Make a prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "RhythmScore": 0.41,
       "AudioLoudness": -16.79,
       "VocalContent": 0.0235,
       "AcousticQuality": 0.23,
       "InstrumentalScore": 0.012,
       "LivePerformanceLikelihood": 0.27,
       "MoodScore": 0.66,
       "TrackDurationMs": 302901.5,
       "Energy": 0.42
     }'
```

### Python Client Example

```python
import requests
import json

# API endpoint
url = "http://localhost:8000/predict"

# Sample data
data = {
    "RhythmScore": 0.410013005,
    "AudioLoudness": -16.79496685,
    "VocalContent": 0.0235,
    "AcousticQuality": 0.232909636,
    "InstrumentalScore": 0.01268883,
    "LivePerformanceLikelihood": 0.271585461,
    "MoodScore": 0.664321456,
    "TrackDurationMs": 302901.5498,
    "Energy": 0.424866667
}

# Make request
response = requests.post(url, json=data)
result = response.json()

print(f"Predicted BPM: {result['predicted_bpm']}")
print(f"Confidence: {result['model_confidence']}")
```

## Development

### Project Structure

```
Docker Handbook/
├── app/
│   ├── server.py              # FastAPI application
│   └── bpm_pred_lgbm_model.joblib  # Trained LightGBM model
├── test.csv                   # Sample test data
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Docker configuration
└── README.md                  # This file
```

### Key Technologies

- **FastAPI**: Modern web framework for building APIs
- **LightGBM**: Gradient boosting framework for ML
- **Polars**: Fast DataFrame library for feature engineering
- **Uvicorn**: ASGI server for FastAPI
- **Docker**: Containerization platform

## Monitoring and Debugging

### Health Monitoring

The `/health` endpoint provides comprehensive system checks:
- Model loading status
- Feature engineering pipeline validation
- Test prediction execution
- System resource status

### Debug Tools

Use `/debug-features` to inspect feature engineering:
- See all engineered features for given input
- Understand transformation pipeline
- Debug prediction issues

## Troubleshooting

### Common Issues

1. **"Missing required features"**
   - Ensure all 9 required features are included in request
   - Check feature names match exactly (case-sensitive)

2. **"Features out of expected range"**
   - Verify feature values are within specified ranges
   - Check data types (must be numeric)

3. **"Feature engineering failed"**
   - Ensure Polars library is properly installed
   - Check for NaN or infinite values in input

4. **Docker deployment issues**
   - Verify port 8000 is available
   - Check Docker daemon is running
   - Ensure model file is included in build context

### Logs

Enable detailed logging by setting log level:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📄 License

**Developer**: Zane Zhe An Wu
**Project**: Kaggle Playground Series S5E9 - BPM Prediction