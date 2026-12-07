"""Critic-only update codec and aggregation. Three clients do not establish
Byzantine robustness; robustness experiments require the larger simulated cohort.
"""
import hashlib
import json
import math
import struct
import numpy as np


def encode(delta, residual):
    values=np.asarray(delta,dtype=np.float32)+np.asarray(residual,dtype=np.float32)
    if values.ndim != 1 or len(values) > 65535 or not np.isfinite(values).all():
        raise ValueError('invalid critic delta')
    k=math.ceil(.1*len(values))
    # Stable tie handling makes the wire representation reproducible.
    indices=np.argsort(-np.abs(values),kind='stable')[:k]
    scale=np.float32(np.max(np.abs(values[indices]))/15)
    quant=np.zeros(k,dtype=np.int64) if scale == 0 else np.rint(values[indices]/scale).astype(np.int64)
    codes=quant+15
    bits=((codes[:,None] >> np.arange(4,-1,-1)) & 1).astype(np.uint8).flatten()
    wire=struct.pack('!IIf',len(values),k,float(scale))+indices.astype('>u2').tobytes()+np.packbits(bits).tobytes()
    reconstructed=decode(wire,len(values))
    return wire, values-reconstructed


def decode(wire, expected_dim):
    if len(wire) < 12:
        raise ValueError('short codec header')
    dim,k,scale=struct.unpack('!IIf',wire[:12])
    if dim != expected_dim or not 0 < dim <= 65535 or k != math.ceil(.1*dim):
        raise ValueError('wrong codec dimensions')
    if not np.isfinite(scale) or scale < 0 or len(wire) != 12+2*k+math.ceil(5*k/8):
        raise ValueError('invalid scale or payload length')
    indices=np.frombuffer(wire[12:12+2*k],dtype='>u2').astype(int)
    if len(np.unique(indices)) != k or np.max(indices) >= dim:
        raise ValueError('invalid sparse indices')
    bits=np.unpackbits(np.frombuffer(wire[12+2*k:],dtype=np.uint8))
    codes=bits[:5*k].reshape(k,5) @ (1 << np.arange(4,-1,-1))
    if np.any(codes == 31) or np.any(bits[5*k:] != 0):
        raise ValueError('invalid quantization code/padding')
    result=np.zeros(dim,dtype=np.float32); result[indices]=(codes-15)*scale
    return result


def envelope(client, round_id, base_hash, payload):
    header=json.dumps(dict(client=client,round=round_id,base_sha256=base_hash,
                           payload_sha256=hashlib.sha256(payload).hexdigest()),sort_keys=True,separators=(',',':')).encode()
    return struct.pack('!I',len(header))+header+payload


class RoundReceiver:
    def __init__(self, round_id, base_hash, selected, dimension):
        self.round=round_id; self.base=base_hash; self.selected=set(selected)
        self.dimension=dimension; self.accepted={}; self.received_application_bytes=0

    def receive(self, frame):
        self.received_application_bytes += len(frame)  # rejected/retried attempts also count
        if len(frame) < 4:
            raise ValueError('truncated envelope')
        n=struct.unpack('!I',frame[:4])[0]
        if n > 4096 or len(frame) < 4+n:
            raise ValueError('invalid envelope header')
        header=json.loads(frame[4:4+n]); payload=frame[4+n:]
        client=header['client']
        if client not in self.selected or client in self.accepted:
            raise ValueError('unselected or duplicate client')
        if header['round'] != self.round or header['base_sha256'] != self.base:
            raise ValueError('stale or wrong base model')
        if hashlib.sha256(payload).hexdigest() != header['payload_sha256']:
            raise ValueError('payload checksum mismatch')
        self.accepted[client]=decode(payload,self.dimension)


def aggregate(updates, method='driftguard', threshold=.3):
    x=np.asarray(updates,dtype=np.float32)
    if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError('finite updates and nonempty quorum required')
    if method == 'mean':
        return x.mean(0),np.arange(len(x))
    if method == 'median':
        if len(x) < 3:
            raise ValueError('median robustness comparator requires at least three participants')
        return np.median(x,axis=0),np.arange(len(x))
    if method == 'trim20':
        trim=math.floor(.2*len(x))
        if trim < 1 or 2*trim >= len(x):
            raise ValueError('invalid trimmed-mean quorum')
        return np.sort(x,axis=0)[trim:-trim].mean(0),np.arange(len(x))
    if method != 'driftguard':
        raise ValueError('unknown aggregator')
    reference=np.median(x,axis=0); norm=np.linalg.norm(reference)
    norms=np.linalg.norm(x,axis=1)
    if norm == 0:
        keep=np.flatnonzero(norms == 0)
    else:
        cos=np.divide(x@reference,norms*norm,out=np.full(len(x),-1.),where=norms>0)
        keep=np.flatnonzero(cos >= threshold)
    if not len(keep):
        raise ValueError('all updates rejected; retain previous global model')
    return x[keep].mean(0),keep


def select_clients(metadata, count, fairness, rng=None):
    # All score components must already be bounded/normalized by the caller.
    eligible={k:v for k,v in metadata.items() if v['eligible']}
    if not 0 < count <= len(eligible):
        raise ValueError('insufficient eligible clients')
    for key in eligible:
        fairness[key]=fairness.get(key,0.)+count/len(eligible)
    weights=dict(utility=1.,sample_score=1.,energy=-1.,temperature=-1.,link_cost=-1.)
    def score(key):
        values=eligible[key]
        if any(not np.isfinite(values[w]) or not 0 <= values[w] <= 1 for w in weights):
            raise ValueError('normalized score inputs required')
        return sum(weights[w]*values[w] for w in weights)+fairness[key]
    tie_order = sorted(eligible)
    if rng is not None:
        tie_order = rng.permutation(tie_order).tolist()
    chosen = sorted(tie_order, key=lambda name: -score(name))[:count]
    for key in chosen:
        fairness[key]-=1
    return chosen


def gossip(parameters, weights):
    x=np.asarray(parameters); w=np.asarray(weights)
    if w.shape != (len(x),len(x)) or np.any(w<0) or not np.isfinite(w).all() or not np.allclose(w.sum(1),1):
        raise ValueError('row-stochastic peer weights required')
    return w@x
