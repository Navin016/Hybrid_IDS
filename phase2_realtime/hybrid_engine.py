from gru_model import predict_gru
from anomaly_model import predict_anomaly

def hybrid_decision(gru_input, raw_features):
    g = predict_gru(gru_input)
    a = predict_anomaly(raw_features)

    if g == 1 or a == 1:
        return "ATTACK"
    return "NORMAL"