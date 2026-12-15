import numpy as np
from nn.activation import Activation

class Layer:
    def __init__(self, inputsize, outputsize, activation='sigmoid', init='random', seed=None):
        self.inputsize = inputsize
        self.outputsize = outputsize
        self.actname = activation
        self.activation = Activation(activation)
        self.init = init

        rng = np.random.default_rng(seed)

        if init == 'xavier':
            lim = np.sqrt(6.0 / (inputsize + outputsize))
            self.w = rng.uniform(-lim, lim, size=(outputsize, inputsize))
        elif init == 'he':
            s = np.sqrt(2.0 / inputsize)
            self.w = rng.normal(0.0, s, size=(outputsize, inputsize))
        elif init == 'zeros':
            self.w = np.zeros((outputsize, inputsize))
        else:
            self.w = rng.uniform(-0.5, 0.5, size=(outputsize, inputsize))

        self.b = np.zeros(outputsize)
        self.lastinput = None
        self.lastnet = None
        self.lastout = None


    def forward(self, x):
        self.lastinput = x
        if x.ndim == 1:
            net = np.dot(self.w, x) + self.b
        else:
            net = np.dot(x, self.w.T) + self.b
        self.lastnet = net
        out = self.activation.forward(net)
        self.lastout = out
        return out

    def backward(self, grad, skipactivation=False):
        if skipactivation:
            delta = grad
        else:
            delta = grad * self.activation.derivative(self.lastnet)
        self.dw = np.dot(delta.T, self.lastinput)
        self.db = np.sum(delta, axis=0)
        return np.dot(delta, self.w)
    def update(self, lr):
        self.w -= lr*self.dw
        self.b -= lr*self.db
