"""Causal window-level scheduler integration. Measurements/calibrated forecasts
are mandatory caller inputs: there are no random or fixed fake hardware costs.
"""
from collections import deque
from time import perf_counter_ns
import numpy as np
from controller import DDQN, Feedback, PenaltySchedule, feasible, reward_terms, cached_confidence_fallback
from methods import METHODS, deterministic_action


class Experiences:
    """A transition becomes trainable only after BOTH a real next state and labels.
    Label arrival updates F1 immediately, but cannot rewrite an earlier next state.
    """
    def __init__(self, feedback, store_replay=True, allow_all_unknown=False):
        self.feedback=feedback; self.pending={}; self.finished=set(); self.ready=deque(maxlen=10000)
        self.store_replay = store_replay
        self.allow_all_unknown = allow_all_unknown
        self.ready_labels = deque(maxlen=self.ready.maxlen)

    def begin(self,key,state,action,predictions,costs,due_step,observed_step):
        if key in self.pending or key in self.finished:raise ValueError('duplicate event')
        if len(self.pending)>=10000:raise RuntimeError('pending replay capacity exceeded')
        p=np.asarray(predictions,dtype=np.int8)
        if not np.isin(p,[0,1]).all():raise ValueError('invalid predictions')
        self.pending[key]=dict(state=np.array(state,copy=True),action=action,predictions=p.copy(),
            costs=dict(costs),due_step=due_step,observed_step=observed_step,next_state=None,reward=None,terminal=False,next_mask=None)

    def bind_next(self,key,state,mask,terminal=False):
        event=self.pending[key]
        if event['next_state'] is not None:raise ValueError('next state is immutable')
        event.update(next_state=np.array(state,copy=True),next_mask=np.array(mask,copy=True,dtype=bool),terminal=terminal)
        self.finalize(key)

    def labels_arrived(self,key,labels,step):
        event=self.pending[key]; labels=np.asarray(labels)
        if step<event['due_step']:raise ValueError('early label delivery')
        if 'labelled_rows' in event:raise ValueError('duplicate labels')
        if labels.shape!=event['predictions'].shape or not np.isin(labels,[-1,0,1]).all():raise ValueError('invalid labels')
        valid=labels>=0
        if not valid.any():
            if not self.allow_all_unknown:
                raise ValueError('no known labels: cannot fabricate a training reward')
            event['labelled_rows']=0
            self.finalize(key)
            return dict(event=key,available_step=step,labelled_rows=0,reward_terms=None,
                        total_reward=None,ready=len(self.ready))
        self.feedback.confirm_window(event['action'],event['predictions'][valid],labels[valid],event['observed_step'])
        terms = [reward_terms(int(y),int(p),**event['costs'])
                 for y,p in zip(labels[valid],event['predictions'][valid])]
        means = {name: float(np.mean([item[name] for item in terms])) for name in terms[0]}
        event['labelled_rows'] = int(valid.sum())
        event['reward'] = sum(means.values())
        self.finalize(key)
        return dict(event=key, available_step=step, labelled_rows=int(valid.sum()), reward_terms=means,
                    total_reward=sum(means.values()), ready=len(self.ready))

    def finalize(self,key):
        event=self.pending[key]
        if event['next_state'] is not None and 'labelled_rows' in event:
            if self.store_replay and event['labelled_rows']:
                self.ready_labels.append((key, event['labelled_rows']))
                self.ready.append((event['state'],event['action'],event['reward'],event['next_state'],event['next_mask'],event['terminal']))
            self.finished.add(key);del self.pending[key]


class Engine:
    def __init__(self,seed,label_delay_windows,mode="train",energy_scale_j=.7,
                 method=None,quality=None,costs=None):
        if mode not in ('train', 'evaluate') or not np.isfinite(energy_scale_j) or energy_scale_j <= 0:
            raise ValueError('Explicit train/evaluate mode and positive energy scale required')
        self.mode = mode
        self.seed = seed
        self.energy_scale_j = energy_scale_j
        self.feedback=Feedback();self.ddqn=DDQN(seed);self.penalties=PenaltySchedule()
        self.experience=Experiences(self.feedback,store_replay=mode=="train",
                                    allow_all_unknown=method is not None and mode=='evaluate');self.delay=label_delay_windows
        self.previous_event=None;self.previous_action=None;self.switch_age=0;self.events=[]
        self.risk=0.;self.decision=None
        self.method, self.quality, self.costs = method, quality, costs
        self.fixed_resource_mask = None
        if method is not None:
            kind,_,_ = METHODS[method]
            if kind != 'critic' and mode != 'evaluate':
                raise ValueError('A deterministic detector policy must be frozen')
            if min(len(quality),len(costs)) != 4 or max(len(quality),len(costs)) != 4:
                raise ValueError('Every detector needs pinned development quality and costs')

    def decide(self,step,temperature,forecasts,latency_ms,controller_ms,next_budget,
               budget,progress,battery,link,switch_cost_ms):
        before=perf_counter_ns()
        kind,shielded,_ = METHODS[self.method] if self.method else ('critic',True,None)
        if forecasts is None:
            # Only the explicitly configured persistence model has the same
            # live temperature at every horizon and for every action.
            if self.fixed_resource_mask is None:
                raise ValueError('Persistence requires a configured resource mask')
            if shielded:
                if next_budget.shape != (4,) or not np.isfinite(next_budget).all():
                    raise ValueError('finite per-action budget fractions required')
                mask = self.fixed_resource_mask & (temperature <= 77.) & (next_budget >= .15)
            else:
                mask = np.ones(4,dtype=bool)
            state_forecast = temperature
        else:
            forecasts=np.asarray(forecasts)
            if forecasts.shape!=(4,10):raise ValueError('four action-specific ten-horizon forecasts required')
            thermal = forecasts.max(axis=1) if self.method else forecasts[:,-1]
            mask=feasible(thermal,latency_ms,controller_ms,next_budget) if shielded else np.ones(4,dtype=bool)
            reference=0 if self.previous_action is None else self.previous_action
            state_forecast = forecasts[reference]
        state=self.feedback.state(temperature,state_forecast,budget,
            self.penalties.consecutive_latency_violations,switch_cost_ms,self.previous_action,
            progress,battery,link,self.risk,self.switch_age,self.energy_scale_j)
        state_done=perf_counter_ns()
        if self.previous_event is not None:
            self.experience.bind_next(self.previous_event,state,mask)
            self.previous_event=None
        bound=perf_counter_ns()
        explore = self.mode == 'train'
        q,q_backend = self.ddqn.decision_q(state,mask) if kind=='critic' else (None,None)
        if explore and self.ddqn.frozen_q is not None:
            q_backend = 'numpy_float64_train_snapshot'
        q_done=perf_counter_ns()
        if kind=='critic':
            initial = self.ddqn.action(state,mask,step,explore=explore,q=q)
            action = cached_confidence_fallback(initial,self.feedback,mask,step)
        else:
            initial = action = deterministic_action(kind,self.quality,self.costs,mask)
        self.decision=dict(step=step,state=state,action=action,mask=mask)
        self.events.append(dict(kind='decision',step=step,action=action,mask=mask.tolist(),
            initial_action=initial, q=q.tolist() if q is not None else None, state=state.tolist(), q_backend=q_backend,
            epsilon=self.ddqn.epsilon(step) if explore else 0.,
            fallback_reason='recent_low_confidence_to_TinyDL' if action != initial else None,
            emergency=action is None,feedback_age=(step-self.feedback.last_observed_step).tolist()))
        end=perf_counter_ns()
        self.profile_ns=dict(engine_start_ns=before,state_mask_ns=state_done-before,
            transition_ns=bound-state_done,q_ns=q_done-bound,selection_record_ns=end-q_done)
        return action

    def observe(self,event_id,probabilities,energy_j,latency_ms,temperature,switch_cost_ms):
        if self.decision is None:raise RuntimeError('no decision awaiting observation')
        d=self.decision; action=d['action']
        if action is None:raise RuntimeError('cannot execute an infeasible action')
        p=np.asarray(probabilities)
        if p.size==0 or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('invalid detector output')
        if not np.isfinite([energy_j,latency_ms,temperature,switch_cost_ms]).all() or min(energy_j,latency_ms,switch_cost_ms)<0:
            raise ValueError('valid measured or separately calibrated costs required')
        # Mean individual confidence, not confidence of the mean probability.
        confidence=float(np.maximum(p,1-p).mean())
        self.feedback.observe(action,confidence,latency_ms,energy_j,d['step'])
        self.risk=.9*self.risk+.1*float(p.mean())
        costs=dict(energy_j=energy_j,energy_scale_j=self.energy_scale_j,latency_ms=latency_ms,temperature=temperature,switch_cost_ms=switch_cost_ms,
                   **self.penalties.observe(latency_ms,temperature))
        self.experience.begin(event_id,d['state'],action,(p>=.5).astype(int),costs,d['step']+self.delay,d['step'])
        self.previous_event=event_id
        self.switch_age=self.switch_age+1 if action==self.previous_action else 0
        self.previous_action=action;self.decision=None

    def finish(self):
        if self.previous_event is not None:
            self.experience.bind_next(self.previous_event,np.zeros(39,dtype=np.float32),np.zeros(4,dtype=bool),True)
            self.previous_event=None

    def learn(self):
        if self.mode != 'train':
            return None
        return self.ddqn.update(list(self.experience.ready))
