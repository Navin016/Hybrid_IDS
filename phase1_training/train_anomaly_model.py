# train_anomaly_model.py
from sklearn.ensemble import IsolationForest
import joblib

def train_anomaly(X,save_path):

    model = IsolationForest(contamination=0.1)

    model.fit(X)

    joblib.dump(model,save_path+"/anomaly_model.pkl")