from scapy.all import *

def process_packet(packet):
    print(packet.summary())

sniff(
    iface="\\Device\\NPF_{D0AC910F-1B31-405E-8A70-F67101EA6BD1}",
    prn=process_packet,
    count=20
)