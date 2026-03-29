"""
PhishGuard AI Pro — Model Training Script
Trains 2 RandomForest classifiers on synthetic data and saves them as .pkl files.
"""

import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
RANDOM_STATE = 42
N_ESTIMATORS = 100
MAX_DEPTH = 20
N_SAMPLES = 200  # per class

def ensure_models_dir():
    os.makedirs(MODELS_DIR, exist_ok=True)

def train_video_model():
    """Train PhishGuard deepfake_model.pkl on synthetic 128×128×3 flattened face arrays."""
    print("[+] Training PhishGuard video deepfake model...")
    rng = np.random.RandomState(RANDOM_STATE)
    feature_dim = 128 * 128 * 3  # 49152

    real_base = rng.uniform(0.2, 0.8, size=(N_SAMPLES, feature_dim)).astype(np.float32)
    fake_base = rng.uniform(0.15, 0.85, size=(N_SAMPLES, feature_dim)).astype(np.float32)
    
    for i in range(N_SAMPLES):
        fake_base[i] += rng.normal(0, 0.15, feature_dim)

    real_base = np.clip(real_base, 0, 1)
    fake_base = np.clip(fake_base, 0, 1)

    X = np.vstack([real_base, fake_base])
    y = np.array([0] * N_SAMPLES + [1] * N_SAMPLES)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, random_state=RANDOM_STATE, n_jobs=-1)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"    Validation accuracy: {acc:.4f}")

    path = os.path.join(MODELS_DIR, "deepfake_model.pkl")
    joblib.dump(clf, path)
    print(f"    Saved -> {path}")

def train_voice_model():
    """Train PhishGuard voice_model.pkl on synthetic 54-dim MFCC/spectral arrays."""
    print("[+] Training PhishGuard voice deepfake model...")
    rng = np.random.RandomState(RANDOM_STATE + 1)
    feature_dim = 54

    real_features = rng.normal(0, 10, size=(N_SAMPLES, feature_dim))
    fake_features = rng.normal(2, 7, size=(N_SAMPLES, feature_dim))

    X = np.vstack([real_features, fake_features]).astype(np.float32)
    y = np.array([0] * N_SAMPLES + [1] * N_SAMPLES)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, random_state=RANDOM_STATE, n_jobs=-1)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"    Validation accuracy: {acc:.4f}")

    path = os.path.join(MODELS_DIR, "voice_model.pkl")
    joblib.dump(clf, path)
    print(f"    Saved -> {path}")

if __name__ == "__main__":
    ensure_models_dir()
    train_video_model()
    train_voice_model()
    print("[*] All PhishGuard AI Pro models successfully spawned.")
