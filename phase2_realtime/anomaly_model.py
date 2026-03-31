import joblib
import pandas as pd

# load model
iso_model = joblib.load("../saved_models/anomaly_model.pkl")

# feature names (same as training)
feature_names = [
    "rate", "ackdat", "synack", "tcprtt", "dmean", "sload", "dload",
    "sbytes", "dur", "dinpkt", "dbytes", "smean", "dpkts", "sinpkt",
    "sjit", "state", "ct_dst_sport_ltm", "ct_src_dport_ltm", "djit", "spkts"
]

def predict_anomaly(features):

    # convert to dataframe (FIXES WARNING)
    df = pd.DataFrame([features], columns=feature_names)

    # prediction
    result = iso_model.predict(df)

    return 1 if result[0] == -1 else 0