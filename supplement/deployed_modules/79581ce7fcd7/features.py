"""Causal 3-second bidirectional flow chunks, schema v1 (30 values).

No IP, port, absolute time, label, capture identity, or future-flow statistic is a
predictor. First observed endpoint defines forward direction inside each chunk.
The same Stream.feed implementation is used offline and in timed replay.
"""
from collections import Counter
import math
import socket
import dpkt
import numpy as np

FEATURE_SCHEMA_VERSION = 'online_flow_chunk_v2_ip_lengths'
FEATURES = ['duration_s', 'forward_packets', 'reverse_packets', 'forward_bytes',
 'reverse_bytes', 'length_min', 'length_max', 'length_mean', 'length_std',
 'iat_mean_s', 'iat_std_s', 'iat_max_s', 'ttl_mean', 'ttl_std', 'ttl_min', 'ttl_max',
 'syn_fraction', 'ack_fraction', 'fin_fraction', 'rst_fraction', 'psh_fraction',
 'urg_fraction', 'is_tcp', 'is_udp', 'is_icmp', 'is_other', 'tcp_window_mean',
 'tcp_window_std', 'payload_mean', 'payload_std']


class Moments:
    def __init__(self):
        self.n = 0; self.mean = self.m2 = self.minimum = self.maximum = 0.

    def add(self, v):
        self.n += 1
        delta = v-self.mean; self.mean += delta/self.n; self.m2 += delta*(v-self.mean)
        self.minimum = v if self.n == 1 else min(self.minimum, v)
        self.maximum = max(self.maximum, v)

    @property
    def std(self):
        return math.sqrt(max(0., self.m2/max(1, self.n)))


def decode(raw, link):
    if link == 1:
        ip = dpkt.ethernet.Ethernet(raw).data
    elif link in (101, 228, 229):
        ip = dpkt.ip.IP(raw) if raw[0] >> 4 == 4 else dpkt.ip6.IP6(raw)
    elif link == 113:
        ip = dpkt.sll.SLL(raw).data
    else:
        raise ValueError(f'unsupported datalink {link}')
    if not isinstance(ip, (dpkt.ip.IP, dpkt.ip6.IP6)):
        return None, 'non_ip'
    if isinstance(ip, dpkt.ip.IP) and (ip.mf or ip.offset):
        return None, 'ipv4_fragment_requires_reassembly'
    transport = ip.data
    proto = 6 if isinstance(transport, dpkt.tcp.TCP) else 17 if isinstance(transport, dpkt.udp.UDP) else getattr(ip, 'p', getattr(ip, 'nxt', 0))
    if proto not in (6, 17):
        return None, 'non_tcp_udp_requires_label_contract'
    if not isinstance(transport, (dpkt.tcp.TCP, dpkt.udp.UDP)):
        return None, 'incomplete_transport_header'
    family = socket.AF_INET if len(ip.src) == 4 else socket.AF_INET6
    src = (socket.inet_ntop(family, ip.src), transport.sport)
    dst = (socket.inet_ntop(family, ip.dst), transport.dport)
    key = (*min(src, dst), *max(src, dst), proto)
    ip_length=ip.len if isinstance(ip,dpkt.ip.IP) else 40+ip.plen
    return (key, src, getattr(ip, 'ttl', getattr(ip, 'hlim', 0)),
            getattr(transport, 'flags', 0), getattr(transport, 'win', 0), len(transport.data),ip_length), None


class Flow:
    def __init__(self, ts, origin, proto):
        self.first = self.last = ts; self.origin = origin; self.proto = proto
        self.count = [0, 0]; self.size = [0, 0]; self.flags = np.zeros(6)
        self.length = Moments(); self.iat = Moments(); self.ttl = Moments()
        self.window = Moments(); self.payload = Moments()

    def add(self, ts, src, ttl, flags, win, payload, wire):
        direction = int(src != self.origin)
        if sum(self.count):
            self.iat.add(max(0., ts-self.last))
        self.first = min(self.first, ts); self.last = max(self.last, ts)
        self.count[direction] += 1; self.size[direction] += wire
        self.length.add(wire); self.ttl.add(ttl); self.payload.add(payload)
        if self.proto == 6:
            self.window.add(win)
        self.flags += [(flags & bit) != 0 for bit in (2,16,1,4,8,32)]

    def vector(self):
        return np.array([self.last-self.first, *self.count, *self.size,
            self.length.minimum, self.length.maximum, self.length.mean, self.length.std,
            self.iat.mean, self.iat.std, self.iat.maximum, self.ttl.mean, self.ttl.std,
            self.ttl.minimum, self.ttl.maximum, *(self.flags/sum(self.count)),
            self.proto == 6, self.proto == 17, self.proto in (1,58), self.proto not in (6,17,1,58),
            self.window.mean, self.window.std, self.payload.mean, self.payload.std], dtype=np.float32)


class Stream:
    def __init__(self, seconds=3., max_flows=100000):
        self.seconds = seconds; self.max_flows = max_flows
        self.bin = None; self.flows = {}; self.stats = Counter()

    def flush(self):
        rows = [(key, flow.first, flow.last, (self.bin+1)*self.seconds, flow.vector())
                for key, flow in self.flows.items()]
        self.flows = {}
        return rows

    def feed(self, ts, raw, link, wire):
        bucket = math.floor(ts/self.seconds)
        if self.bin is None:
            self.bin = bucket
        rows = []
        if bucket < self.bin:
            self.stats['late_packet_excluded'] += 1
            return rows
        if bucket > self.bin:
            rows = self.flush(); self.bin = bucket
        self.stats['packets_seen'] += 1
        try:
            decoded, reason = decode(raw, link)
        except (dpkt.UnpackError, IndexError):
            decoded, reason = None, 'malformed_packet'
        if decoded is None:
            self.stats[reason] += 1
            return rows
        key, src, ttl, flags, win, payload, ip_length = decoded
        if key not in self.flows:
            if len(self.flows) >= self.max_flows:
                raise RuntimeError('flow capacity exceeded; run invalid, do not silently discard flows')
            self.flows[key] = Flow(ts, src, key[-1])
        self.flows[key].add(ts, src, ttl, flags, win, payload, ip_length)
        self.stats['packets_featurized'] += 1
        return rows
