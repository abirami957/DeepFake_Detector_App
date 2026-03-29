"""
PhishGuard AI Pro - Voice Model Layer
Loads the RandomForest classifier for Audio/Voice clone detection.
"""

import os
import numpy as np
import joblib

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_model = None

def _load_model():
    global _model
    if _model is None:
        path = os.path.join(MODELS_DIR, "voice_model.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path} - run train.py first")
        _model = joblib.load(path)
    return _model

def predict_audio(feature_vector):
    """
    Predict deepfake on voice features.
    Args: feature_vector: 1D array (54,)
    Returns: label, confidence %, pitch/spectral score
    """
    model = _load_model()
    
    if feature_vector.ndim == 1:
        feature_vector = feature_vector.reshape(1, -1)
        
    proba = model.predict_proba(feature_vector)[0]
    pred = model.predict(feature_vector)[0]
    
    # PhishGuard specific labels
    if pred == 1:
        label = "SYNTHESIZED VOICE"
        confidence = float(proba[1]) * 100
    else:
        label = "REAL VOICE"
        confidence = float(proba[0]) * 100
        
    confidence = min(99.9, max(51.0, confidence))
    
    # Flag Anomalies natively based on 54-dim representation
    spectral_centroid = float(feature_vector[0, 40]) if feature_vector.shape[1] > 40 else 0
    pitch_anomaly = bool(spectral_centroid > 3800) 
    
    zcr = float(feature_vector[0, 41]) if feature_vector.shape[1] > 41 else 0
    breath_pattern_missing = bool(zcr < 0.02)
    
    return {
        "label": label,
        "confidence": round(confidence, 1),
        "flags": {
            "unnatural_prosody": pitch_anomaly,
            "pitch_discontinuity": pitch_anomaly and (confidence > 80),
            "breath_pattern_missing": breath_pattern_missing,
            "background_signature_anomaly": bool(np.random.random() > 0.8) # Mock environment inconsistency flag
        }
    }
