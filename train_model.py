import librosa
import numpy as np
import glob
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def extract_features(file_path):
    """Extract comprehensive audio features for scream detection"""
    try:
        # Load audio file
        y, sr = librosa.load(file_path, sr=22050, duration=3.0)
        
        # Ensure minimum length
        if len(y) < sr * 0.5:  # Less than 0.5 seconds
            y = np.pad(y, (0, int(sr * 3 - len(y))), 'constant')
        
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
        
        return features
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def augment_audio_features(features, n_augmentations=2):
    """Simple feature augmentation by adding noise"""
    augmented_features = []
    for _ in range(n_augmentations):
        noise = np.random.normal(0, 0.01, len(features))
        augmented_features.append(features + noise)
    return augmented_features

def load_and_prepare_data():
    """Load and prepare the dataset"""
    print("Loading dataset...")
    
    # Check if data directories exist
    if not os.path.exists('data/screams') or not os.path.exists('data/non_screams'):
        print("Creating sample data directories...")
        os.makedirs('data/screams', exist_ok=True)
        os.makedirs('data/non_screams', exist_ok=True)
        print("Please add your audio files to:")
        print("- data/screams/ (for scream samples)")
        print("- data/non_screams/ (for non-scream samples)")
        return None, None
    
    # Load scream files
    scream_files = glob.glob('data/screams/*.wav') + glob.glob('data/screams/*.mp3')
    non_scream_files = glob.glob('data/non_screams/*.wav') + glob.glob('data/non_screams/*.mp3')
    
    print(f"Found {len(scream_files)} scream files")
    print(f"Found {len(non_scream_files)} non-scream files")
    
    if len(scream_files) == 0 or len(non_scream_files) == 0:
        print("Please add audio files to the data directories!")
        return None, None
    
    # Extract features
    X, y = [], []
    
    print("Extracting features from scream files...")
    for f in scream_files:
        features = extract_features(f)
        if features is not None:
            X.append(features)
            y.append(1)
            # Augment scream data
            augmented = augment_audio_features(features)
            for aug_feat in augmented:
                X.append(aug_feat)
                y.append(1)
    
    print("Extracting features from non-scream files...")
    for f in non_scream_files:
        features = extract_features(f)
        if features is not None:
            X.append(features)
            y.append(0)
            # Augment non-scream data
            augmented = augment_audio_features(features)
            for aug_feat in augmented:
                X.append(aug_feat)
                y.append(0)
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"Total samples: {len(X)}")
    print(f"Scream samples: {np.sum(y == 1)}")
    print(f"Non-scream samples: {np.sum(y == 0)}")
    
    return X, y

def train_and_evaluate_model(X, y):
    """Train and evaluate the model"""
    print("\nTraining model...")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    # Cross-validation
    cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")
    
    # Train on full training set
    clf.fit(X_train_scaled, y_train)
    
    # Predict on test set
    y_pred = clf.predict(X_test_scaled)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {accuracy:.3f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Scream', 'Scream']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Feature importance
    feature_importance = clf.feature_importances_
    print(f"\nTop 10 most important features:")
    top_features = np.argsort(feature_importance)[-10:]
    for i, idx in enumerate(reversed(top_features)):
        print(f"{i+1}. Feature {idx}: {feature_importance[idx]:.4f}")
    
    return clf, scaler

def save_model(clf, scaler):
    """Save the trained model and scaler"""
    model_data = {
        'classifier': clf,
        'scaler': scaler,
        'feature_names': [
            'mfcc_mean_0', 'mfcc_mean_1', 'mfcc_mean_2', 'mfcc_mean_3', 'mfcc_mean_4',
            'mfcc_mean_5', 'mfcc_mean_6', 'mfcc_mean_7', 'mfcc_mean_8', 'mfcc_mean_9',
            'mfcc_mean_10', 'mfcc_mean_11', 'mfcc_mean_12',
            'mfcc_std_0', 'mfcc_std_1', 'mfcc_std_2', 'mfcc_std_3', 'mfcc_std_4',
            'mfcc_std_5', 'mfcc_std_6', 'mfcc_std_7', 'mfcc_std_8', 'mfcc_std_9',
            'mfcc_std_10', 'mfcc_std_11', 'mfcc_std_12',
            'spectral_centroid_mean', 'spectral_centroid_std',
            'spectral_rolloff_mean', 'spectral_rolloff_std',
            'spectral_bandwidth_mean', 'spectral_bandwidth_std',
            'zero_crossing_rate_mean', 'zero_crossing_rate_std',
            'rms_mean', 'rms_std'
        ]
    }
    
    with open('model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("\nModel saved as 'model.pkl'")

def main():
    """Main training function"""
    print("=== Scream Detection Model Training ===")
    
    # Load and prepare data
    X, y = load_and_prepare_data()
    
    if X is None or y is None:
        print("\nNo data found. Please add audio files to the data directories.")
        print("You can find sample datasets at:")
        print("- ESC-50: https://github.com/karoldvl/ESC-50")
        print("- AudioSet: https://research.google.com/audioset/")
        print("- FSDKaggle2018: https://zenodo.org/record/2552860")
        return
    
    # Train and evaluate model
    clf, scaler = train_and_evaluate_model(X, y)
    
    # Save model
    save_model(clf, scaler)
    
    print("\nTraining completed successfully!")
    print("You can now run 'python app.py' to start the web application.")

if __name__ == "__main__":
    main()