import time
from collections import defaultdict

flows = defaultdict(lambda: {
    "start_time": None,
    "last_time": None,
    "spkts": 0,
    "dpkts": 0,
    "sbytes": 0,
    "dbytes": 0,
    "timestamps": []
})


def get_flow_key(packet):
    if packet.haslayer("IP"):
        ip = packet["IP"]

        sport = packet.sport if hasattr(packet, "sport") else 0
        dport = packet.dport if hasattr(packet, "dport") else 0

        return (ip.src, ip.dst, sport, dport, ip.proto)
    return None


def update_flow(packet):
    key = get_flow_key(packet)
    if key is None:
        return None

    flow = flows[key]
    now = time.time()

    if flow["start_time"] is None:
        flow["start_time"] = now

    flow["last_time"] = now
    flow["timestamps"].append(now)

    flow["spkts"] += 1
    flow["sbytes"] += len(packet)

    return key, flow