from flask import Flask, render_template, request, jsonify
import numpy as np
import librosa
import pickle
import os
import soundfile as sf
import tempfile
import subprocess
from werkzeug.utils import secure_filename

app = Flask(__name__)
MODEL_PATH = 'model.pkl'

# Load your trained model
try:
    with open(MODEL_PATH, 'rb') as f:
        model_data = pickle.load(f)
    model = model_data['classifier']
    scaler = model_data['scaler']
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Model file not found. Please run train_model.py first.")
    model = None
    scaler = None


def convert_webm_to_wav(input_path, output_path):
    """Convert webm to wav using multiple methods"""
    try:
        # Method 1: Try using ffmpeg first (most reliable)
        result = subprocess.run([
            'ffmpeg', '-i', input_path, '-acodec', 'pcm_s16le', 
            '-ar', '22050', '-ac', '1', output_path, '-y'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            return True
    except FileNotFoundError:
        pass
    
    # Method 2: Try using librosa with different parameters
    try:
        # Try loading with different sample rates
        for sr in [22050, 44100, 16000]:
            try:
                y, _ = librosa.load(input_path, sr=sr)
                if len(y) > 0:
                    # Resample to target rate if needed
                    if sr != 22050:
                        y = librosa.resample(y, orig_sr=sr, target_sr=22050)
                    sf.write(output_path, y, 22050)
                    return True
            except:
                continue
    except Exception as e:
        print(f"Librosa conversion failed: {e}")
    
    # Method 3: Try direct soundfile reading
    try:
        y, sr = sf.read(input_path)
        if len(y.shape) > 1:  # Convert stereo to mono
            y = np.mean(y, axis=1)
        # Resample if needed
        if sr != 22050:
            y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        sf.write(output_path, y, 22050)
        return True
    except Exception as e:
        print(f"Soundfile conversion failed: {e}")
    
    return False


def extract_features(file_path):
    """Extract comprehensive audio features for scream detection"""
    temp_wav_path = None
    
    try:
        # Handle different audio formats
        if file_path.endswith('.webm'):
            print(f"Processing WebM file: {file_path}")
            # For WebM files, use a more direct approach
            y, sr = None, None
            
            # Try multiple direct loading approaches for WebM
            loading_methods = [
                # Method 1: Direct loading with no parameters
                lambda: librosa.load(file_path),
                # Method 2: With mono=True
                lambda: librosa.load(file_path, mono=True),
                # Method 3: With specific sample rate
                lambda: librosa.load(file_path, sr=22050),
                # Method 4: With mono and sample rate
                lambda: librosa.load(file_path, sr=22050, mono=True),
                # Method 5: With duration limit
                lambda: librosa.load(file_path, duration=3.0),
                # Method 6: With all parameters
                lambda: librosa.load(file_path, sr=22050, mono=True, duration=3.0),
                # Method 7: Try with soundfile as fallback
                lambda: sf.read(file_path)
            ]
            
            for i, method in enumerate(loading_methods):
                try:
                    print(f"Trying method {i+1}...")
                    result = method()
                    
                    if len(result) == 2:  # librosa.load returns (y, sr)
                        y, sr = result
                    else:  # soundfile.read returns (y, sr)
                        y, sr = result
                        if len(y.shape) > 1:  # Convert stereo to mono
                            y = np.mean(y, axis=1)
                    
                    if len(y) > 0:
                        print(f"Successfully loaded WebM with method {i+1}")
                        break
                    else:
                        print(f"Method {i+1} returned empty audio")
                except Exception as e:
                    print(f"Method {i+1} failed: {str(e)[:100]}...")
                    continue
            
            # If all methods failed, try one last approach with error handling
            if y is None or len(y) == 0:
                print("All direct methods failed, trying last resort...")
                try:
                    # Try loading with minimal parameters and handle any errors
                    y, sr = librosa.load(file_path, sr=None)
                    if sr is None:
                        sr = 22050  # Default sample rate
                    print(f"Last resort successful: sr={sr}")
                except Exception as e:
                    print(f"Last resort failed: {e}")
                    return None
        else:
            # For other formats, use standard approach
            try:
                y, sr = librosa.load(file_path, sr=22050, duration=3.0)
            except Exception as e:
                print(f"Standard loading failed: {e}")
                # Fallback to soundfile
                try:
                    y, sr = sf.read(file_path)
                    if len(y.shape) > 1:  # Convert stereo to mono
                        y = np.mean(y, axis=1)
                    # Resample if needed
                    if sr != 22050:
                        y = librosa.resample(y, orig_sr=sr, target_sr=22050)
                        sr = 22050
                except Exception as e2:
                    print(f"Soundfile loading failed: {e2}")
                    return None
        
        if y is None or len(y) == 0 or sr is None:
            print("No audio data loaded or invalid sample rate")
            return None
        
        print(f"Audio loaded: length={len(y)}, sr={sr}, duration={len(y)/sr:.2f}s")
        
        # Ensure minimum length (0.5 seconds)
        min_length = int(sr * 0.5)
        if len(y) < min_length:
            y = np.pad(y, (0, int(min_length - len(y))), 'constant')
        
        # Limit to 3 seconds
        max_length = int(sr * 3.0)
        if len(y) > max_length:
            y = y[:max_length]
        
        # Extract MFCC features
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=512)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        # Extract spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
        
        # Extract zero crossing rate
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]
        
        # Extract RMS energy
        rms = librosa.feature.rms(y=y)[0]
        
        # Combine all features
        features = np.concatenate([
            mfcc_mean,
            mfcc_std,
            [np.mean(spectral_centroids), np.std(spectral_centroids)],
            [np.mean(spectral_rolloff), np.std(spectral_rolloff)],
            [np.mean(spectral_bandwidth), np.std(spectral_bandwidth)],
            [np.mean(zero_crossing_rate), np.std(zero_crossing_rate)],
            [np.mean(rms), np.std(rms)]
        ])
        
        print(f"Features extracted successfully: shape={features.shape}")
        return features.reshape(1, -1)
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None
    
    finally:
        # Clean up temporary file
        if temp_wav_path and os.path.exists(temp_wav_path):
            try:
                os.unlink(temp_wav_path)
            except:
                pass

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/favicon.ico')
def favicon():
    return '', 204  # No content response

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({'error': 'Model not loaded. Please run train_model.py first.'}), 500
    
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided'}), 400
    
    file = request.files['audio']
    if file.filename == '' or file.filename is None:
        return jsonify({'error': 'No file selected'}), 400
    
    filename = secure_filename(file.filename or 'audio_file')
    file_path = os.path.join('uploads', filename)
    
    try:
        # Ensure uploads directory exists
        os.makedirs('uploads', exist_ok=True)
        
        # Save the uploaded file
        file.save(file_path)
        print(f"Saved uploaded file: {file_path} (size: {os.path.getsize(file_path)} bytes)")
        
        # Extract features
        features = extract_features(file_path)
        
        if features is None:
            return jsonify({'error': 'Failed to extract features from audio file. Please try a different audio file or format.'}), 400
        
        print(f"Successfully extracted features: {features.shape}")
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        pred = model.predict(features_scaled)[0]
        confidence = model.predict_proba(features_scaled)[0]
        
        result = 'Scream Detected' if pred == 1 else 'No Scream Detected'
        confidence_score = max(confidence) * 100
        
        print(f"Prediction: {result} (confidence: {confidence_score:.1f}%)")
        
        return jsonify({
            'result': result,
            'confidence': f"{confidence_score:.1f}%",
            'prediction': int(pred)
        })
        
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500
    
    finally:
        # Clean up uploaded file
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except:
                pass

if __name__ == '__main__':
    os.makedirs('uploads', exist_ok=True)
    app.run(debug=True)
