"""
PhishGuard AI Pro - Deepfake Model Layer
Loads the RandomForest classifier for Video/Image deepfake detection.
"""

import os
import numpy as np
import joblib

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
_model = None

def _load_model():
    global _model
    if _model is None:
        path = os.path.join(MODELS_DIR, "deepfake_model.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing {path} - run train.py first")
        _model = joblib.load(path)
    return _model

def predict_video(face_features):
    """
    Predict deepfake on video face features.
    Args:
        face_features: 2D array (n_faces, 128*128*3)
    Returns: label, confidence %, and frame validation counts
    """
    model = _load_model()
    
    if face_features.size == 0:
        return {"label": "UNKNOWN", "confidence": 0.0, "fake_frames": 0, "real_frames": 0, "total_faces": 0}

    probas = model.predict_proba(face_features) 
    preds = model.predict(face_features)

    # Majority voting across frames
    fake_count = int(np.sum(preds == 1))
    real_count = int(np.sum(preds == 0))
    total = len(preds)

    # PhishGuard outputs
    if fake_count > real_count:
        label = "FAKE"
        confidence = float(np.mean(probas[:, 1])) * 100
    else:
        label = "REAL"
        confidence = float(np.mean(probas[:, 0])) * 100

    confidence = min(99.9, max(51.0, confidence))

    return {
        "label": label,
        "confidence": round(confidence, 1),
        "fake_frames": fake_count,
        "real_frames": real_count,
        "total_faces": total,
    }

def predict_single_frame(face_features):
    """Used for live camera stream (Module 1)."""
    model = _load_model()
    
    if face_features.size == 0:
        return "UNKNOWN", 0.0
        
    probas = model.predict_proba(face_features) 
    preds = model.predict(face_features)
    
    # Calculate for the most prominent face
    pred = preds[0]
    conf = float(probas[0][pred]) * 100
    
    label = "FAKE" if pred == 1 else "REAL"
    return label, round(conf, 1)
