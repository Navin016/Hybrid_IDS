import os
import joblib
import json
import numpy as np

from tensorflow.keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from phase1_training.data_preprocessing import load_and_preprocess
from phase1_training.feature_selection_rf import select_features
from phase1_training.train_gru_model import train_gru
from phase1_training.train_anomaly_model import train_anomaly


# ---------------- PATHS ---------------- #
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
dataset_path = "dataset/UNSW_NB15_training-set.parquet"

model_path = "saved_models"

gru_model_file = os.path.join(model_path, "gru_model.keras")
rf_model_file = os.path.join(model_path, "rf_selector.pkl")
anomaly_model_file = os.path.join(model_path, "anomaly_model.pkl")
feature_file = os.path.join(model_path, "selected_features.json")


# ---------------- LOAD DATA ---------------- #

print("Loading dataset...\n")
X, y = load_and_preprocess(dataset_path)


# ---------------- CHECK MODELS ---------------- #

models_exist = (
    os.path.exists(gru_model_file)
    and os.path.exists(rf_model_file)
    and os.path.exists(anomaly_model_file)
    and os.path.exists(feature_file)
)


# ---------------- MODEL EXISTS → EVALUATE ---------------- #

if models_exist:

    print("Models already trained. Loading models for evaluation...\n")

    # load selected features
    with open(feature_file) as f:
        selected_features = json.load(f)

    X_selected = X[selected_features]

    # split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y, test_size=0.2, random_state=42
    )

    # ---------------- LOAD MODELS ---------------- #

    print("Loading GRU model...")
    gru_model = load_model(gru_model_file, compile=False)

    print("Loading Random Forest model...")
    rf_model = joblib.load(rf_model_file)

    print("Loading Isolation Forest model...")
    anomaly_model = joblib.load(anomaly_model_file)

    # ---------------- GRU EVALUATION ---------------- #

    print("\nEvaluating GRU Model...\n")

    X_test_rnn = np.array(X_test).reshape(X_test.shape[0], X_test.shape[1], 1)

    y_pred_gru = gru_model.predict(X_test_rnn)
    y_pred_gru = (y_pred_gru > 0.5).astype(int).flatten()

    print("GRU Accuracy:", accuracy_score(y_test, y_pred_gru))
    print("\nGRU Classification Report\n")
    print(classification_report(y_test, y_pred_gru))

    print("GRU Confusion Matrix\n")
    print(confusion_matrix(y_test, y_pred_gru))


    # ---------------- RANDOM FOREST EVALUATION ---------------- #

    print("\nEvaluating Random Forest Model...\n")

    y_pred_rf = rf_model.predict(X_test)

    print("RF Accuracy:", accuracy_score(y_test, y_pred_rf))
    print("\nRF Classification Report\n")
    print(classification_report(y_test, y_pred_rf))


    # ---------------- ANOMALY DETECTION ---------------- #

    print("\nRunning Isolation Forest (Anomaly Detection)...\n")

    anomaly_preds = anomaly_model.predict(X_test)

    anomaly_count = np.sum(anomaly_preds == -1)

    print("Anomalies Detected:", anomaly_count)


# ---------------- MODELS NOT FOUND → TRAIN ---------------- #

else:

    print("Models not found. Training models...\n")

    # Feature selection
    X_selected = select_features(X, y, model_path)

    # Train GRU
    print("Calling GRU training...")
    train_gru(X_selected, y, model_path)
    print("complete GRU training...")

    # Train anomaly detection
    train_anomaly(X_selected, model_path)

    print("\nTraining completed successfully.")