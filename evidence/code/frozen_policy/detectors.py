import numpy as np
import torch
from torch import nn


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(1,10,5),nn.ReLU(),nn.Conv1d(10,20,3),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(20,56),nn.ReLU(),nn.Linear(56,1))

    def forward(self,x):
        return self.head(self.conv(x.unsqueeze(1)).mean(dim=2)).flatten()


def model(name,dimension):
    if name=='CNN':return CNN()
    dimensions={'TinyDL':[dimension,18,4,1],'FFNN':[dimension,32,16,8,1]}[name]
    layers=[]
    for i,(a,b) in enumerate(zip(dimensions[:-1],dimensions[1:])):
        layers.append(nn.Linear(a,b))
        if i < len(dimensions)-2:layers.append(nn.ReLU())
    layers.append(nn.Flatten(0))
    return nn.Sequential(*layers)


def transform(x,mean,std):
    x=np.asarray(x,dtype=np.float32)
    if not np.isfinite(x).all() or np.any(x<0):
        raise ValueError('nonnegative finite online features required')
    return ((np.log1p(x)-mean)/std).astype(np.float32)


class FISVDD:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as artifact:
            self.sv=artifact['sv']; self.alpha=artifact['alpha']
            self.score=float(artifact['score']); self.sigma=float(artifact['sigma'])
            self.margin_scale=float(artifact['margin_scale'])

    def margin(self,x):
        x=np.asarray(x,dtype=np.float64)
        similarity=np.exp(-np.square(x[:,None,:]-self.sv[None,:,:]).sum(2)/(2*self.sigma**2))
        return self.score-similarity@self.alpha

    def probability(self,x):
        # Bounded anomaly score used as UNCALIBRATED confidence, not a calibrated probability claim.
        return 1/(1+np.exp(-np.clip(self.margin(x)/self.margin_scale,-30,30)))
