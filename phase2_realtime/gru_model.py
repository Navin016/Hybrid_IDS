from tensorflow.keras.models import load_model

# 🔥 correct path
model = load_model("../saved_models/gru_model.keras")

def predict_gru(data):
    pred = model.predict(data, verbose=0)
    return 1 if pred[0][0] > 0.5 else 0