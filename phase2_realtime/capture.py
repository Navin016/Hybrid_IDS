from scapy.all import sniff
from config import INTERFACE

def start_sniffing(callback):
    sniff(
        iface=INTERFACE,
        prn=callback,
        store=False
    )