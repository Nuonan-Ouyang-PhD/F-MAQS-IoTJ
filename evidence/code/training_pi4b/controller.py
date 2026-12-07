"""Corrected development DDQN core. Physical cost/thermal forecasts are inputs,
not fabricated here. State dimension is 39; only the critic is federated.
"""
from collections import deque
import copy
import numpy as np
import torch
from torch import nn

N_ACTIONS = 4
STATE_DIM = 39


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(39,128), nn.LayerNorm(128), nn.ReLU(),
                                    nn.Linear(128,128), nn.ReLU(), nn.Linear(128,32),
                                    nn.ReLU(), nn.Linear(32,4))

    def forward(self, x):
        return self.layers(x)


class Feedback:
    def __init__(self):
        self.confusion = np.zeros((4,2,2), dtype=np.int64)
        self.confidence = np.zeros(4); self.latency_ms = np.zeros(4); self.energy_j = np.zeros(4)
        self.last_observed_step = np.full(4,-1,dtype=np.int64)
        self.resources = [deque(maxlen=10) for _ in range(4)]
        self.confirmed_windows = [{} for _ in range(4)]
        self.legacy_confirm_step = 0

    def observe(self, action, probability, latency_ms, energy_j, step):
        if not 0 <= probability <= 1 or min(latency_ms, energy_j) < 0:
            raise ValueError('invalid measured feedback')
        if step <= self.last_observed_step[action]:raise ValueError('resource windows must advance')
        self.resources[action].append((max(probability,1-probability),latency_ms,energy_j))
        self.confidence[action],self.latency_ms[action],self.energy_j[action]=np.mean(self.resources[action],axis=0)
        self.last_observed_step[action] = step

    def confirm_window(self,action,predictions,labels,observed_step):
        predictions=np.asarray(predictions);labels=np.asarray(labels)
        if labels.shape!=predictions.shape or not labels.size or not np.isin(labels,[0,1]).all() or not np.isin(predictions,[0,1]).all():
            raise ValueError('nonempty paired binary labels and predictions required')
        history=self.confirmed_windows[action]
        if observed_step in history:raise ValueError('duplicate confirmed window')
        matrix=np.zeros((2,2),dtype=np.int64)
        np.add.at(matrix,(labels.astype(int),predictions.astype(int)),1)
        self.confusion[action]+=matrix  # cumulative audit count, not the rolling state
        tp=matrix[1,1];denominator=2*tp+matrix[0,1]+matrix[1,0]
        history[observed_step]=float(2*tp/denominator) if denominator else 0.
        # Delayed/out-of-order labels cannot make an older window displace a newer one.
        while len(history)>10:del history[min(history)]

    def confirm(self,action,prediction,label):
        # Legacy single-event replay fixture: one event is one observed window.
        self.confirm_window(action,[prediction],[label],self.legacy_confirm_step)
        self.legacy_confirm_step+=1

    def f1(self):
        return np.array([sum(h.values()) / len(h) if h else 0. for h in self.confirmed_windows])

    def state(self, temperature, forecast, budget, violations, switch_cost_ms,
              last_action, progress, battery, link, risk, switch_age, energy_scale_j=.7):
        state=np.empty(39,dtype=np.float32)
        state[0]=temperature/100
        if isinstance(forecast, float):
            state[1:11]=forecast/100
        else:
            if len(forecast) != 10:
                raise ValueError('ten thermal horizons required')
            state[1:11]=np.asarray(forecast)/100
        state[11:13]=(budget,min(violations/10,1))
        state[13:17]=self.f1()
        state[17:21]=self.confidence
        state[21:25]=self.latency_ms/25
        state[25:29]=self.energy_j/energy_scale_j
        state[29]=switch_cost_ms/25
        state[30:34]=0
        if last_action is not None:
            state[30+last_action]=1
        state[34:]=(progress,battery,link,risk,min(switch_age/100,1))
        if not np.isfinite(state).all():
            raise ValueError('invalid 39-dimensional state')
        return state


def feasible(forecast_10_c, latency_ms, controller_ms, next_budget, margin_c=3.):
    values=np.asarray([forecast_10_c,latency_ms,controller_ms,next_budget],dtype=float)
    if values.shape != (4,4) or not np.isfinite(values).all():
        raise ValueError('finite per-action forecasts required')
    return ((values[0] <= 80-margin_c) & (values[1] <= 25) &
            (values[2] <= 2) & (values[3] >= .15))


def reward_terms(label, prediction, energy_j, latency_ms, temperature, switch_cost_ms,
                 latency_multiplier=1., thermal_multiplier=1., energy_scale_j=.7):
    utility = 1. if label == prediction else (-1. if label == 1 else -.5)
    return dict(utility=.4*utility, energy=-.2*min(energy_j/energy_scale_j,2),
                latency=-.2*latency_multiplier*min(latency_ms/25,2),
                thermal=float(-.15*thermal_multiplier*np.clip((temperature-70)/10,0,2)),
                switch=-.05*min(switch_cost_ms/25,2))


def reward(*args, **kwargs):
    return float(sum(reward_terms(*args, **kwargs).values()))


class PenaltySchedule:
    """Escalate after the current measured violation; linear five-window decay."""
    def __init__(self):
        self.consecutive_latency_violations=0
        self.latency_remaining=0; self.thermal_remaining=0

    def observe(self, latency_ms, temperature):
        self.consecutive_latency_violations=self.consecutive_latency_violations+1 if latency_ms>25 else 0
        self.latency_remaining=5 if self.consecutive_latency_violations>3 else max(0,self.latency_remaining-1)
        self.thermal_remaining=5 if temperature>75 else max(0,self.thermal_remaining-1)
        return dict(latency_multiplier=1+self.latency_remaining/5,thermal_multiplier=1+2*self.thermal_remaining/5)


def cached_confidence_fallback(action, feedback, mask, step, max_age=5):
    # Causal repair: use only a sufficiently recent cached observation. A second
    # inference cannot be free, and labels are not a source of confidence.
    if action is None:return None
    age=step-feedback.last_observed_step[action]
    if feedback.last_observed_step[action]>=0 and age<=max_age and feedback.confidence[action]<.55 and mask[0]:
        return 0
    return action


class DelayedReplay:
    def __init__(self, capacity=10000):
        self.pending={}; self.completed=set(); self.ready=deque(maxlen=capacity)

    def stage(self, event_id, state, action, prediction, next_state, next_mask, terminal, costs, due_step):
        if event_id in self.pending or event_id in self.completed:
            raise ValueError('duplicate event')
        if len(self.pending) >= 10000:
            raise RuntimeError('pending label capacity exceeded')
        self.pending[event_id]=(np.array(state,copy=True),int(action),int(prediction),
            np.array(next_state,copy=True),np.array(next_mask,copy=True,dtype=bool),bool(terminal),
            dict(costs),int(due_step))

    def arrive(self, event_id, label, current_step, feedback):
        item=self.pending[event_id]
        if current_step < item[-1]:
            raise ValueError('label arrived before configured release time')
        s,a,p,ns,mask,terminal,costs,_=item
        feedback.confirm(a,p,label)
        transition=(s,a,reward(label,p,**costs),ns,mask,terminal)
        self.ready.append(transition); del self.pending[event_id]; self.completed.add(event_id)
        return transition


class DDQN:
    def __init__(self, seed):
        torch.manual_seed(seed)
        streams = np.random.SeedSequence(seed).spawn(4)
        names = ('exploration', 'replay', 'local_epoch', 'client_selection')
        self.streams = {name: np.random.default_rng(value) for name, value in zip(names, streams)}
        self.rng = self.streams['replay']
        self.last_sample = []
        self.frozen_q = None
        self.online=Critic(); self.target=copy.deepcopy(self.online).eval()
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=2.5e-4)
        self.updates=0

    @staticmethod
    def epsilon(step):
        return 1. if step < 500 else max(.05,1-.95*(step-500)/9500)

    def q_values(self, state):
        return self.frozen_q(state) if self.frozen_q is not None else self.reference_q_values(state)

    def reference_q_values(self, state):
        with torch.inference_mode():
            return self.online(torch.as_tensor(state,dtype=torch.float32)).numpy()

    def decision_q(self,state,mask):
        return self.q_values(state), ('numpy_float64_frozen' if self.frozen_q is not None else 'torch')

    def action(self, state, mask, step, explore=True, q=None):
        if not explore and q is not None:
            return max((a for a, allowed in enumerate(mask) if allowed), key=q.__getitem__, default=None)
        candidates=[action for action, allowed in enumerate(mask) if allowed]
        if not candidates:
            return None
        rng = self.streams['exploration']
        if explore and rng.random() < self.epsilon(step):
            return candidates[int(rng.integers(len(candidates)))]
        if q is None:
            q = self.q_values(state)
        return int(candidates[np.argmax(q[candidates])])

    def update(self, transitions, batch_size=64):
        if batch_size not in (32,64):raise ValueError('online batch 64 or federated batch 32 required')
        self.last_sample = []
        if len(transitions) < batch_size:
            return None
        self.last_sample = self.rng.choice(len(transitions),batch_size,replace=False).tolist()
        batch = [transitions[i] for i in self.last_sample]
        s,a,r,ns,mask,terminal=map(np.asarray,zip(*batch))
        s=torch.as_tensor(s,dtype=torch.float32); ns=torch.as_tensor(ns,dtype=torch.float32)
        mask=torch.as_tensor(mask,dtype=torch.bool); done=torch.as_tensor(terminal,dtype=torch.bool)
        with torch.no_grad():
            valid=mask.any(1) & ~done
            choice=self.online(ns).masked_fill(~mask,-torch.inf).argmax(1)
            bootstrap=self.target(ns).gather(1,choice[:,None]).flatten()
            bootstrap=torch.where(valid,bootstrap,torch.zeros_like(bootstrap))
            target=torch.as_tensor(r,dtype=torch.float32)+.95*bootstrap
        predicted=self.online(s).gather(1,torch.as_tensor(a)[:,None]).flatten()
        loss=nn.functional.smooth_l1_loss(predicted,target)
        self.optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.online.parameters(),1.)
        self.optimizer.step(); self.updates+=1
        with torch.no_grad():
            for t,p in zip(self.target.parameters(),self.online.parameters()):
                t.lerp_(p,.005)
        # Preserve both mechanisms stated in the paper, explicitly rather than silently choosing one.
        if self.updates % 200 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())
