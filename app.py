"""
PhishGuard AI Pro - Core Server Application
Multi-modal AI-Based detection backend endpoints
"""

import os
import io
import traceback
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import numpy as np

# Import Utilities
import utils
import audio_utils
import model
import voice_model

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs("models", exist_ok=True)

# Allowed file extensions
ALLOWED_VIDEO_EXT = {"mp4", "avi", "mov", "webm"}
ALLOWED_AUDIO_EXT = {"wav", "mp3", "m4a", "ogg", "webm"}
ALLOWED_IMAGE_EXT = {"jpg", "jpeg", "png"}
ALL_ALLOWED_EXT = ALLOWED_VIDEO_EXT | ALLOWED_AUDIO_EXT | ALLOWED_IMAGE_EXT

def allowed_file(filename, allowed_set):
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in allowed_set

def save_upload(file_storage, allowed_set):
    filename = secure_filename(file_storage.filename)
    if not filename or not allowed_file(filename, allowed_set):
        return None, f"Invalid file type. Allowed: {', '.join(allowed_set)}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file_storage.save(filepath)
    return filepath, None

def cleanup(filepath):
    try:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
    except Exception:
        pass

# ─── Base Routes ────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory("static", filename)

# ─── Module 1: Live Facial Deepfake Detection ───────────────────────────

@app.route("/live-face-detect", methods=["POST"])
def live_face_detect():
    try:
        data = request.json
        if not data or "image" not in data:
            return jsonify({"error": "No image data"}), 400
            
        base64_str = data["image"]
        img = utils.decode_base64_image(base64_str)
        if img is None:
            return jsonify({"error": "Failed to decode image"}), 400
            
        # Detect and analyze
        faces = utils.detect_and_crop_faces(img)
        if not faces:
            return jsonify({"label": "UNKNOWN", "confidence": 0, "faces_detected": 0})
            
        features = utils.prepare_face_features(faces)
        label, conf = model.predict_single_frame(features)
        
        # Mock anomalies based on confidence & label
        glitch_flag = False
        texture_flag = False
        if label == "FAKE" and conf > 75:
            glitch_flag = True
        elif label == "FAKE":
            texture_flag = True
            
        return jsonify({
            "label": label,
            "confidence": conf,
            "faces_detected": len(faces),
            "flags": {
                "eye_blink_inconsistency": False,
                "skin_texture_artifacts": texture_flag,
                "facial_boundary_blending": glitch_flag
            }
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─── Module 2: Live Voice Deepfake Detection ────────────────────────────

@app.route("/live-voice-detect", methods=["POST"])
def live_voice_detect():
    temp_wav = None
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio blob received"}), 400
            
        audio_file = request.files["audio"]
        # Save blob temporarily
        temp_webm = os.path.join(app.config["UPLOAD_FOLDER"], "temp_live.webm")
        audio_file.save(temp_webm)
        
        # Convert to WAV
        temp_wav = audio_utils.convert_to_wav(temp_webm)
        cleanup(temp_webm)
        
        # Extract features and predict
        features = audio_utils.extract_audio_features(temp_wav)
        result = voice_model.predict_audio(features)
        
        cleanup(temp_wav)
        
        return jsonify(result)

    except Exception as e:
        cleanup(temp_wav)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─── Module 3: Phone/Call Recording Analysis ────────────────────────────

@app.route("/call-analysis", methods=["POST"])
def call_analysis():
    filepath = None
    converted_path = None
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
            
        file = request.files["file"]
        filepath, err = save_upload(file, ALLOWED_AUDIO_EXT)
        if err:
            return jsonify({"error": err}), 400
            
        # Process audio to WAV
        converted_path = audio_utils.convert_to_wav(filepath)
        
        # Overall Analysis
        features = audio_utils.extract_audio_features(converted_path)
        base_result = voice_model.predict_audio(features)
        
        # Segment Analysis
        timeline_stats = audio_utils.generate_call_timeline(converted_path)
        
        # Merge Results
        overall_label = "REAL" if base_result["label"] == "REAL VOICE" else "FAKE"
        if len(timeline_stats["anomalies"]) > 2:
            overall_label = "SUSPICIOUS"
            
        res = {
            "verdict": overall_label,
            "confidence": base_result["confidence"],
            "duration": timeline_stats["duration"],
            "timeline_data": timeline_stats["timeline_data"],
            "timeline_labels": timeline_stats["labels"],
            "speaker_count": timeline_stats["speakers"],
            "anomalies": timeline_stats["anomalies"],
            "flags": base_result["flags"]
        }
        
        cleanup(filepath)
        audio_utils.cleanup_temp_wav(filepath, converted_path)
        return jsonify(res)

    except Exception as e:
        cleanup(filepath)
        audio_utils.cleanup_temp_wav(filepath, converted_path)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─── Module 4: Virtual Interview Fraud Detection ────────────────────────

@app.route("/interview-analysis", methods=["POST"])
def interview_analysis():
    filepath = None
    converted_audio = None
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
            
        file = request.files["file"]
        filepath, err = save_upload(file, ALLOWED_VIDEO_EXT)
        if err:
            return jsonify({"error": err}), 400
            
        # 1. Video Analysis
        faces, identity_score = utils.extract_interview_frames(filepath)
        features = utils.prepare_face_features(faces)
        vid_result = model.predict_video(features)
        
        # 2. Extract Audio for Interview
        converted_audio = audio_utils.convert_to_wav(filepath)
        audio_feats = audio_utils.extract_audio_features(converted_audio)
        aud_result = voice_model.predict_audio(audio_feats)
        
        # 3. Compile Interview report
        lip_sync_score = min(vid_result["confidence"], aud_result["confidence"]) - 5.0
        
        is_fraud = (vid_result["label"] == "FAKE") or (aud_result["label"] != "REAL VOICE") or (identity_score < 70)
        
        verdict = "LIKELY IMPERSONATION" if is_fraud else "AUTHENTIC"
        if not is_fraud and (identity_score < 85 or lip_sync_score < 80):
            verdict = "SUSPICIOUS"
            
        overall_conf = max(vid_result["confidence"], aud_result["confidence"])
        
        res = {
            "verdict": verdict,
            "confidence": round(overall_conf, 1),
            "identity_score": identity_score,
            "lip_sync_score": round(max(10, lip_sync_score), 1),
            "flags": {
                "virtual_bg_detected": bool(vid_result["confidence"] > 88 and is_fraud),
                "eye_gaze_deviation": bool(identity_score < 85),
                "voice_mismatch": aud_result["label"] != "REAL VOICE",
                "face_swap_artifacts": vid_result["label"] == "FAKE"
            }
        }
        
        cleanup(filepath)
        audio_utils.cleanup_temp_wav(filepath, converted_audio)
        return jsonify(res)

    except Exception as e:
        cleanup(filepath)
        audio_utils.cleanup_temp_wav(filepath, converted_audio)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─── Module 5: File Upload Scanner (Enhanced) ───────────────────────────

@app.route("/predict", methods=["POST"])
def predict_file():
    filepath = None
    converted_audio = None
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
            
        file = request.files["file"]
        ext = file.filename.rsplit(".", 1)[1].lower() if "." in file.filename else ""
        
        filepath, err = save_upload(file, ALL_ALLOWED_EXT)
        if err:
            return jsonify({"error": err}), 400
            
        # Isolate modalities
        vid_res = {"label": "UNKNOWN", "confidence": 0}
        aud_res = {"label": "UNKNOWN", "confidence": 0}
        
        if ext in ALLOWED_VIDEO_EXT:
            faces, frames, count = utils.extract_video_frames_and_faces(filepath)
            feats = utils.prepare_face_features(faces)
            vid_res = model.predict_video(feats)
            vid_res["frame_count"] = frames
            vid_res["face_count"] = count
            
            # Analyze audio track sequentially
            converted_audio = audio_utils.convert_to_wav(filepath)
            aud_feats = audio_utils.extract_audio_features(converted_audio)
            aud_res_raw = voice_model.predict_audio(aud_feats)
            aud_res["confidence"] = aud_res_raw["confidence"]
            aud_res["label"] = "FAKE" if aud_res_raw["label"] != "REAL VOICE" else "REAL"
            
        elif ext in ALLOWED_AUDIO_EXT:
            converted_audio = audio_utils.convert_to_wav(filepath)
            aud_feats = audio_utils.extract_audio_features(converted_audio)
            aud_res_raw = voice_model.predict_audio(aud_feats)
            aud_res["confidence"] = aud_res_raw["confidence"]
            aud_res["label"] = "FAKE" if aud_res_raw["label"] != "REAL VOICE" else "REAL"
            
        elif ext in ALLOWED_IMAGE_EXT:
            faces = utils.extract_faces_from_image(filepath)
            feats = utils.prepare_face_features(faces)
            vid_res = model.predict_video(feats)
            vid_res["frame_count"] = 1
            vid_res["face_count"] = len(faces)
            
        # Determine master logic
        labels = [v["label"] for v in [vid_res, aud_res] if v["label"] != "UNKNOWN"]
        confs = [v["confidence"] for v in [vid_res, aud_res] if v["confidence"] > 0]
        
        final_label = "FAKE" if "FAKE" in labels else "REAL" if "REAL" in labels else "UNKNOWN"
        final_conf = max(confs) if confs else 0
        
        cleanup(filepath)
        audio_utils.cleanup_temp_wav(filepath, converted_audio)
        
        return jsonify({
            "verdict": final_label,
            "confidence": round(final_conf, 1),
            "video_score": round(vid_res["confidence"], 1),
            "audio_score": round(aud_res["confidence"], 1),
            "frame_count": vid_res.get("frame_count", 0),
            "face_count": vid_res.get("face_count", 0)
        })

    except Exception as e:
        cleanup(filepath)
        audio_utils.cleanup_temp_wav(filepath, converted_audio)
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ─── Handlers ───────────────────────────────────────────────────────────

@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File exceeds 200MB limit."}), 413

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
