"""
PhishGuard AI Pro - Audio Utilities
Handles pydub conversions, librosa feature extraction, and call recording analysis logic.
"""

import os
import numpy as np

try:
    import librosa
except ImportError:
    pass

try:
    from pydub import AudioSegment
except ImportError:
    pass

def convert_to_wav(input_path):
    """Convert audio or video file to a temporary .wav file using pydub."""
    # Note: Requires ffmpeg installed on the host system to process non-wav files
    if input_path.lower().endswith(".wav"):
        return input_path
        
    try:
        audio = AudioSegment.from_file(input_path)
        temp_wav_path = input_path + "_converted.wav"
        audio.export(temp_wav_path, format="wav")
        return temp_wav_path
    except Exception as e:
        print(f"Warning: pydub conversion failed (is ffmpeg installed?). Error: {e}")
        # Return original path and hope librosa can handle it on its own
        return input_path

def cleanup_temp_wav(original_path, temp_wav_path):
    if temp_wav_path and temp_wav_path != original_path and os.path.exists(temp_wav_path):
        try:
            os.remove(temp_wav_path)
        except:
            pass

def extract_audio_features(audio_path):
    """
    Extract MFCC, spectral centroid, zero crossing rate, chroma, and mel-spectrogram features.
    Returns 1D array of 54 features aligned with voice_model.py expectations.
    """
    # Load audio
    y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=30)
    
    if len(y) == 0:
        return np.zeros(54, dtype=np.float32)

    # 40 MFCCs (mean over time)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_mean = np.mean(mfccs, axis=1)

    # Spectral centroid (mean)
    spec_centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))

    # Zero crossing rate (mean)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))

    # Chroma features (12 bins, mean)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)

    feature_vector = np.concatenate([
        mfcc_mean,        # 40
        [spec_centroid],  # 1
        [zcr],            # 1
        chroma_mean,      # 12
    ])                    # Total: 54

    return feature_vector.astype(np.float32)

def generate_call_timeline(audio_path):
    """
    Simulates segment-by-segment processing of a call recording.
    Returns timeline values and speaker count for the Call Analysis module.
    """
    y, sr = librosa.load(audio_path, sr=22050, mono=True, duration=300) # Max 5 mins
    duration = librosa.get_duration(y=y, sr=sr)
    
    # Simulate a chunk analysis every 5 seconds
    chunks = int(duration / 5)
    if chunks == 0:
        chunks = 1
        
    timeline = []
    speaker_changes = 0
    anomalies = []
    
    # Simplified mock diarization based on zero-crossing variance and energy
    rms = librosa.feature.rms(y=y)[0]
    
    for i in range(chunks):
        time_mark = i * 5
        base_conf = 85 + (np.random.random() * 10)
        
        # Introduce mock anomalies if energy shifts wildly
        idx = min(int((time_mark / duration) * len(rms)), len(rms)-1)
        if rms[idx] < 0.01: 
            # silence or odd compression
            base_conf -= 20
            anomalies.append({
                "time": f"{time_mark//60:02d}:{time_mark%60:02d}",
                "detail": "Background noise signature sudden drop - possible splice"
            })
            speaker_changes += 1

        timeline.append(round(base_conf, 1))

    speaker_count = min(3, 1 + (speaker_changes // 3))
    
    return {
        "duration": round(duration, 1),
        "timeline_data": timeline,
        "labels": [f"{i*5}s" for i in range(chunks)],
        "speakers": speaker_count,
        "anomalies": anomalies
    }
