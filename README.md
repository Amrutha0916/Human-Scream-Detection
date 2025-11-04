# 🎤 Human Scream Detection System

A Flask-based web application that uses machine learning to detect human screams in audio recordings. The system can analyze both uploaded audio files and real-time recordings from your microphone.

## 🚀 Features

- **Real-time Recording**: Record audio directly from your microphone (3-second clips)
- **File Upload**: Upload audio files in various formats (WAV, MP3, WebM, etc.)
- **Machine Learning**: Uses Random Forest classifier with MFCC and spectral features
- **Web Interface**: Modern, responsive web UI with real-time feedback
- **Confidence Scoring**: Shows prediction confidence for each analysis

## 📋 Requirements

- Python 3.8+
- Flask
- librosa
- scikit-learn
- numpy
- soundfile
- werkzeug

## 🛠️ Installation

1. **Clone or download the project**
   ```bash
   git clone <repository-url>
   cd human-scream-detection
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Train the model** (if not already trained)
   ```bash
   python train_model.py
   ```

4. **Run the application**
   ```bash
   python app.py
   ```

5. **Open your browser**
   Navigate to `http://127.0.0.1:5000`

## 📁 Project Structure

```
human scream/
├── app.py                 # Flask web application
├── train_model.py         # Model training script
├── test_model.py          # Model testing script
├── model.pkl              # Trained model file
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── data/                 # Training data
│   ├── screams/          # Scream audio files
│   └── non_screams/      # Non-scream audio files
├── templates/            # HTML templates
│   └── index.html        # Main web interface
└── uploads/              # Temporary upload directory
```

## 🎯 Usage

### Web Interface

1. **Real-time Recording**:
   - Click the "🎤 Record (3s)" button
   - Allow microphone access when prompted
   - Speak or make sounds for 3 seconds
   - View the detection results

2. **File Upload**:
   - Click "Choose File" to select an audio file
   - Click "Upload & Detect" to analyze
   - View the detection results

### API Usage

The application also provides a REST API endpoint:

```bash
POST /predict
Content-Type: multipart/form-data

# Send audio file in 'audio' field
curl -X POST -F "audio=@your_audio_file.wav" http://127.0.0.1:5000/predict
```

**Response:**
```json
{
  "result": "Scream Detected",
  "confidence": "95.2%",
  "prediction": 1
}
```

## 🔧 Model Details

### Features Extracted
- **MFCC (Mel-frequency cepstral coefficients)**: 13 mean + 13 std values
- **Spectral Features**: Centroid, rolloff, and bandwidth (mean + std)
- **Zero Crossing Rate**: Mean and standard deviation
- **RMS Energy**: Mean and standard deviation

### Model Architecture
- **Algorithm**: Random Forest Classifier
- **Cross-validation**: 5-fold
- **Feature Scaling**: StandardScaler
- **Total Features**: 33

### Training Data
The model is trained on:
- **Screams**: Various human scream recordings
- **Non-screams**: Speech, music, environmental sounds

## 🐛 Troubleshooting

### Common Issues

1. **"Model not loaded" error**
   - Run `python train_model.py` to create the model
   - Ensure `model.pkl` exists in the project directory

2. **Audio processing errors**
   - Try different audio formats (WAV works best)
   - Ensure audio files are not corrupted
   - Check file size (max 10MB)

3. **Microphone access denied**
   - Allow microphone access in your browser
   - Check browser permissions
   - Try refreshing the page

4. **Import errors**
   - Install all dependencies: `pip install -r requirements.txt`
   - Check Python version (3.8+ required)

### Audio Format Support

**Best supported formats:**
- WAV (recommended)
- MP3
- WebM (browser recordings)

**Features:**
- Automatic format conversion
- Stereo to mono conversion
- Resampling to 22.05 kHz
- Duration normalization (0.5-3 seconds)

## 🔬 Testing

Run the test script to verify model functionality:

```bash
python test_model.py
```

This will test the model with sample audio files and show prediction results.

## 📊 Performance

The model typically achieves:
- **Accuracy**: 90%+ on test data
- **Precision**: High for both scream and non-scream detection
- **Recall**: Good balance between false positives and negatives

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📝 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Audio processing: librosa library
- Machine learning: scikit-learn
- Web framework: Flask
- Audio file handling: soundfile

## 📞 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section
2. Review the console logs
3. Test with the provided test script
4. Open an issue on the repository

---

**Note**: This system is designed for educational and research purposes. Always respect privacy and obtain proper consent when recording audio. 