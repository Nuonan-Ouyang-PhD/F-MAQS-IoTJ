"""Episode accounting for calibrated whole-board joule estimates."""
import numpy as np


class Budget:
    def __init__(self, contract):
        self.initial_j = float(contract['budget_initial_j'])
        self.cost_j = np.asarray(contract['frozen_estimated_cost_j'],dtype=float)
        if (self.cost_j.shape!=(4,) or not np.isfinite(self.cost_j).all()
            or min(self.cost_j)<=0 or not np.isfinite(self.initial_j)
            or self.initial_j<=0 or contract['reserve_fraction']!=.15):
            raise ValueError('Invalid development budget contract')
        self.remaining_j=self.initial_j

    @property
    def fraction(self):
        return self.remaining_j/self.initial_j

    @property
    def next_fraction(self):
        return (self.remaining_j-self.cost_j)/self.initial_j

    def charge(self, action):
        value=float(self.cost_j[action])
        if self.remaining_j<value:
            raise ValueError('Episode resource allocation exhausted')
        self.remaining_j-=value
        return value

