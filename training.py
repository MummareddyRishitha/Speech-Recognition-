import librosa
import numpy as np
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Function to extract MFCC features from an audio file
def extract_features(audio_data):
    try:
        y, sr = librosa.load(audio_data, sr=None)  # Load the audio file
        # Extract MFCC features
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        # Return the mean of the MFCC coefficients over time
        return np.mean(mfccs.T, axis=0)
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None  # Return None if there's an error

# Function to load and balance data
def load_and_balance_data(data_dir):
    X = []  # Feature vectors
    y = []  # Labels

    # Loop through each subdirectory in the dataset (each word class)
    for label in os.listdir(data_dir):
        label_dir = os.path.join(data_dir, label)
        if os.path.isdir(label_dir):

            # Loop through each audio file in the label's directory
            for file in os.listdir(label_dir):
                file_path = os.path.join(label_dir, file)
                if file_path.endswith('.wav'):
                    # Extract MFCC features and add them to the dataset
                    features = extract_features(file_path)
                    if features is not None:  # Ensure features are not None
                        X.append(features)
                        y.append(label)

    X = np.array(X)
    y = np.array(y)

    # Normalize the features using StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Apply SMOTE to balance the dataset
    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_scaled, y)

    return X_balanced, y_balanced

# Define the path to your dataset directory
data_dir = r'C:\Users\Lakshmitha\Desktop\4C8\Mlproject\voice'  # Update this to your actual dataset directory

# Load balanced data from the directory
X_balanced, y_balanced = load_and_balance_data(data_dir)

# Split the balanced dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_balanced, y_balanced, test_size=0.2, random_state=42)

# Initialize Random Forest Classifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)

# Fit the model
rf.fit(X_train, y_train)

# Test the model on the test set
y_pred = rf.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# Detailed classification report with zero_division=1 to suppress warnings
print(classification_report(y_test, y_pred, zero_division=1))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Visualize the confusion matrix
plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=np.unique(y_balanced), yticklabels=np.unique(y_balanced))
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

# Save the trained model
model_filename = 'random_forest_speech_recognition.pkl'
joblib.dump(rf, model_filename)
print(f"Model saved as {model_filename}")
