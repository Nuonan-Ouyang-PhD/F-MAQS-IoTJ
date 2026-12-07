"""One immutable feature prefix per eligible packet, without window waiting.

Flow identity is metadata only. Arrival order defines causality. Event timestamp
reversals are counted and clamped to the preceding timestamp. Flows expire after
30 seconds idle; the 3-second model scheduling period never resets features.
TCP/UDP coverage and fragmentation exclusions currently match the v2 decoder.
"""
from collections import Counter, OrderedDict
import dpkt
from features import Flow, FEATURES, decode

FEATURE_SCHEMA_VERSION='online_flow_prefix_v3_ip_lengths_idle30'


class PrefixStream:
    def __init__(self, max_flows=100000):
        self.flows=OrderedDict();self.stats=Counter();self.latest=None
        self.max_flows=max_flows

    def feed(self, ts, raw, link, wire):
        self.stats['packets_seen']+=1
        if self.latest is not None and ts<self.latest:
            self.stats['timestamp_reversal_clamped']+=1;ts=self.latest
        self.latest=ts
        while self.flows and next(iter(self.flows.values())).last+30<=ts:
            self.flows.popitem(last=False);self.stats['idle_flows_expired']+=1
        try:decoded,reason=decode(raw,link)
        except (dpkt.UnpackError,IndexError):decoded,reason=None,'malformed_packet'
        if decoded is None:
            self.stats[reason]+=1;return []
        key,src,ttl,flags,win,payload,length=decoded
        if key not in self.flows:
            if len(self.flows)>=self.max_flows:
                raise RuntimeError('flow capacity exceeded; run invalid')
            self.flows[key]=Flow(ts,src,key[-1])
        flow=self.flows[key];flow.add(ts,src,ttl,flags,win,payload,length)
        self.flows.move_to_end(key);self.stats['packets_featurized']+=1
        return [(key,flow.first,flow.last,ts,flow.vector())]


import math
import numpy as np

MOMENTS=('length','iat','ttl','window','payload')
VALUES=('n','mean','m2','minimum','maximum')


def restore(value):
    if (value['schema']!='causal_prefix_state_v1' or value['max_flows']!=100000 or
            len(value['flows'])>value['max_flows']):
        raise ValueError('Unsupported causal prefix state')
    stream=PrefixStream()
    stream.latest=value['latest']
    stream.stats=Counter(value['stats'])
    last=-math.inf
    for row in value['flows']:
        key=tuple(row['key'])
        if (len(key)!=5 or key in stream.flows or row['proto']!=key[-1] or
            len(row['count'])!=2 or len(row['size'])!=2 or len(row['flags'])!=6 or
            not all(math.isfinite(v) for v in (row['first'],row['last'],stream.latest)) or
            not row['first']<=row['last']<=stream.latest or row['last']<last or
            row['last']+30<=stream.latest or sum(row['count'])<=0):
            raise ValueError('Invalid causal flow state')
        flow=Flow(row['first'],tuple(row['origin']),row['proto'])
        flow.last=row['last']
        flow.count=list(row['count'])
        flow.size=list(row['size'])
        flow.flags=np.asarray(row['flags'],dtype=np.float64)
        for tag,observations in zip(MOMENTS,row['moments'],strict=True):
            for a,n in zip(VALUES,observations,strict=True):
                if not math.isfinite(n):
                    raise ValueError('Non-finite causal moment')
                setattr(getattr(flow,tag),a,n)
        stream.flows[key]=flow
        last=row['last']
    return stream
