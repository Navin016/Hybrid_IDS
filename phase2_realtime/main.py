from capture import start_sniffing
from flow_tracker import update_flow
from feature_extractor import compute_features, get_feature_vector
from hybrid_engine import hybrid_decision
from config import MIN_PACKETS

# 🔥 NEW IMPORT
from sequence_buffer import add_to_sequence


def process_packet(packet):
    result = update_flow(packet)

    if result is None:
        return

    key, flow = result

    # wait for minimum packets
    if flow["spkts"] < MIN_PACKETS:
        return

    try:
        # Step 1: extract features
        feature_dict = compute_features(flow)
        feature_vector = get_feature_vector(feature_dict)

        # Step 2: build GRU sequence
        gru_input = add_to_sequence(feature_vector)

        if gru_input is None:
            return  # wait until 20 flows collected

        # Step 3: hybrid prediction
        print("GRU INPUT SHAPE:", gru_input.shape)
        decision = hybrid_decision(gru_input, feature_vector)

        print(f"[FLOW]: {decision} | {feature_vector}")

    except Exception as e:
        print("Error:", e)


if __name__ == "__main__":
    print("🚀 Hybrid IDS (Sequence-Based) Started...")
    start_sniffing(process_packet)