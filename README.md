# PhishGuard AI Pro 🛡️

**Multi-Modal AI-Based Deepfake & Identity Fraud Detection Platform**

PhishGuard AI Pro is a robust, full-stack cybersecurity web application wrapped in a premium dark cyberpunk UI. The platform is designed to identify real-time facial deepfakes, synthetic voice clones, phone call anomalies, and virtual interview imposters.

---

## 🎯 Modules Overview

### 1. Live Facial Deepfake Detection (Webcam)
Streams frames directly from your browser's webcam every 500ms to the server for facial boundary artifact and texture inconsistency analysis using a RandomForest classifier.

### 2. Live Voice Deepfake Detection (Microphone)
Captures live audio using the Web Audio API (with an interactive Canvas waveform). Audio is chunked and analyzed via `librosa` for synthetic prosody patterns and abnormal pitch.

### 3. Call Recording Analysis
Upload call recordings (MP3, WAV, WEBM) to generate an interactive timeline evaluating confidence segment-by-segment, alongside mock diarization and anomaly flagging.

### 4. Virtual Interview Fraud Detection
Upload interview videos to extract and evaluate facial identity consistency, eye gaze tracking, and lip-sync alignment over 1-second intervals.

### 5. Unified File Scanner
A robust batch scanning module accepting any media (Image, Video, Audio) and delivering a composite risk score based on both physical and spectral anomalies.

---

## 🏗️ Architecture

- **Backend Route Handlers:** Flask 2.3+
- **Machine Learning Layer:** scikit-learn (`RandomForestClassifier`)
- **Computer Vision:** OpenCV (`haarcascade_frontalface_default.xml`)
- **Audio Processing:** `librosa` & `pydub`
- **Frontend Interactivity:** Vanilla JS / Media devices API / Chart.js

---

## 🚀 Quick Setup

1. **Prerequisite (Audio Processing):** Ensure `ffmpeg` is installed on your OS and available in your system PATH to enable `pydub` conversions.
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Train Synthetic Models:**
   ```bash
   python train.py
   ```
4. **Launch Server:**
   ```bash
   python app.py
   ```
5. Navigate to `http://localhost:5001`.

---

## ⚠️ Disclaimer
> PhishGuard AI Pro utilizes synthetic mock training caches. The `train.py` architecture serves solely for demonstration workflows. 

*Designed with Cyberpunk aesthetics. "System Online."*
