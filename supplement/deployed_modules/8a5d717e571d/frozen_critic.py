"""Single-process frozen float64 evaluator for trained float32 critic weights, from installed PyTorch parameters."""
import numpy as np


class FrozenCritic:
    def __init__(self, critic):
        layers=critic.layers
        if tuple(type(layer).__name__ for layer in layers)!=(
            'Linear','LayerNorm','ReLU','Linear','ReLU','Linear','ReLU','Linear'):
            raise ValueError('Unexpected critic architecture')
        self.first=self.parameters(layers[0])
        self.affine=self.parameters(layers[1])
        self.epsilon=float(layers[1].eps)
        self.hidden=[self.parameters(layers[i]) for i in (3,5)]
        self.output=self.parameters(layers[7])

    @staticmethod
    def parameters(layer):
        return (layer.weight.detach().cpu().numpy().astype(np.float64),layer.bias.detach().cpu().numpy().astype(np.float64))

    @staticmethod
    def linear(x, params):
        w,b=params
        result=np.dot(w,x)
        result+=b
        return result

    def __call__(self, state):
        x=self.linear(np.asarray(state,dtype=np.float64),self.first)
        x-=x.mean()
        variance=np.dot(x,x)/x.size
        x/=np.sqrt(variance+self.epsilon)
        x*=self.affine[0]
        x+=self.affine[1]
        np.maximum(x,0,out=x)
        for layer in self.hidden:
            x=self.linear(x,layer)
            np.maximum(x,0,out=x)
        return self.linear(x,self.output)

