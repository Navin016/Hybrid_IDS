from collections import deque
import numpy as np

SEQ_LENGTH = 20
buffer = deque(maxlen=SEQ_LENGTH)

def add_to_sequence(feature_vector):
    buffer.append(feature_vector)

    if len(buffer) < SEQ_LENGTH:
        return None

    seq = np.array(buffer)  # shape: (20, features)

    # 🔥 CRITICAL FIX
    # Reduce features → single value per timestep
    seq = np.mean(seq, axis=1)   # shape: (20,)

    # reshape → (1, 20, 1)
    return seq.reshape(1, SEQ_LENGTH, 1)