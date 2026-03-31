import numpy as np
import json

# 🔥 LOAD FROM saved_models
with open("../saved_models/selected_features.json") as f:
    selected_features = json.load(f)


def compute_features(flow):
    features = {}

    duration = flow["last_time"] - flow["start_time"] if flow["start_time"] else 0
    spkts = flow["spkts"]
    sbytes = flow["sbytes"]

    features["dur"] = duration
    features["spkts"] = spkts
    features["sbytes"] = sbytes

    features["rate"] = spkts / duration if duration > 0 else 0
    features["smean"] = sbytes / spkts if spkts > 0 else 0

    features["dbytes"] = flow.get("dbytes", 0)
    features["dpkts"] = flow.get("dpkts", 0)

    features["dmean"] = (
        features["dbytes"] / features["dpkts"]
        if features["dpkts"] > 0 else 0
    )

    # inter-packet time
    timestamps = flow["timestamps"]
    if len(timestamps) > 1:
        diffs = np.diff(timestamps)
        features["sinpkt"] = float(np.mean(diffs))
    else:
        features["sinpkt"] = 0

    # placeholders
    default_features = [
        "ackdat", "synack", "tcprtt", "sload", "dload",
        "dinpkt", "sjit", "state",
        "ct_dst_sport_ltm", "ct_src_dport_ltm", "djit"
    ]

    for f in default_features:
        features[f] = 0

    return features


def get_feature_vector(feature_dict):
    return [feature_dict.get(f, 0) for f in selected_features]