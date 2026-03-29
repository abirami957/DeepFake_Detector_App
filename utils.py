"""
PhishGuard AI Pro - Utility Functions
Handles frame extraction, base64 image decoding, face detection, and video analysis preprocessing.
"""

import os
import cv2
import base64
import numpy as np
from PIL import Image
import io

# Haar cascade path
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
FACE_CASCADE = cv2.CascadeClassifier(CASCADE_PATH)

FACE_SIZE = 128
MAX_FRAMES = 30

def decode_base64_image(base64_string):
    """Decode base64 string (from frontend canvas) to OpenCV BGR image."""
    try:
        # Remove data URI header if present
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]
            
        img_data = base64.b64decode(base64_string)
        nparr = np.frombuffer(img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"Error decoding base64 image: {e}")
        return None

def detect_and_crop_faces(frame, face_size=FACE_SIZE):
    """
    Detect faces in a BGR frame and return list of normalized cropped face arrays.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )
    cropped = []
    for (x, y, w, h) in faces:
        face_roi = frame[y : y + h, x : x + w]
        face_resized = cv2.resize(face_roi, (face_size, face_size))
        face_normalized = face_resized.astype(np.float32) / 255.0
        cropped.append(face_normalized)
    return cropped

def extract_faces_from_image(image_path, face_size=FACE_SIZE):
    """Detect and extract faces from an image file."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    return detect_and_crop_faces(img, face_size)

def extract_video_frames_and_faces(video_path, max_frames=MAX_FRAMES, frame_skip=5):
    """
    Extract frames from video (Module 5), detect faces.
    Returns: (list_of_face_arrays, total_frame_count, total_face_count)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    all_faces = []
    frame_idx = 0
    extracted_frames = 0

    while cap.isOpened() and extracted_frames < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_skip == 0:
            faces = detect_and_crop_faces(frame)
            all_faces.extend(faces)
            extracted_frames += 1
        frame_idx += 1

    cap.release()
    return all_faces, extracted_frames, len(all_faces)

def extract_interview_frames(video_path):
    """
    For Module 4 (Interview Fraud Detection). 
    Extracts frames every 1 second.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_skip = int(fps) # Every 1 second
    if frame_skip == 0:
        frame_skip = 30

    all_faces = []
    face_positions = []
    frame_idx = 0

    while cap.isOpened() and len(all_faces) < 60: # Max 60 seconds parsed for interview mock
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx % frame_skip == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = FACE_CASCADE.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
            )
            
            if len(faces) > 0:
                # Use largest face
                faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
                x, y, w, h = faces[0]
                face_positions.append((x, y, w, h))
                
                face_roi = frame[y : y + h, x : x + w]
                face_resized = cv2.resize(face_roi, (128, 128))
                face_normalized = face_resized.astype(np.float32) / 255.0
                all_faces.append(face_normalized)
                
        frame_idx += 1

    cap.release()
    
    # Calculate mock metrics for Interview features
    identity_consistency = 95.0
    if len(face_positions) > 1:
        # Variance in face locations over time (mock consistency)
        pos = np.array(face_positions)
        variance = np.var(pos[:, 0]) + np.var(pos[:, 1])
        # If variance is highly unnatural -> likely identity swapping over frames
        if variance > 5000:
            identity_consistency = max(10, 100 - (variance / 1000.0))
            
    return all_faces, round(identity_consistency, 1)

def prepare_face_features(faces):
    """Flatten face arrays for model prediction."""
    if not faces:
        return np.array([])
    features = []
    for face in faces:
        features.append(face.flatten())
    return np.array(features, dtype=np.float32)
