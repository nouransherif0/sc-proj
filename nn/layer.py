import numpy as np
from nn.activation import Activation


class Layer:
    #init layer weights and bias
    def __init__(self, inputsize, outputsize, activation='sigmoid', init='random', seed=None):
        self.inputsize = inputsize
        self.outputsize = outputsize
        self.actname = activation
        self.activation = Activation(activation)
        self.init = init

        rng = np.random.default_rng(seed)

        #weights shape is outputsize x inputsize
        if init == 'xavier':
            lim = np.sqrt(6.0 / (inputsize + outputsize))
            self.w = rng.uniform(-lim, lim, size=(outputsize, inputsize))
        elif init == 'he':
            std = np.sqrt(2.0 / inputsize)
            self.w = rng.normal(0.0, std, size=(outputsize, inputsize))
        elif init == 'zeros':
            self.w = np.zeros((outputsize, inputsize), dtype=np.float64)
        else:
            self.w = rng.uniform(-0.5, 0.5, size=(outputsize, inputsize))


        self.b = np.zeros(outputsize, dtype=np.float64)

        #save values for backprop later
        self.lastinput = None
        self.lastnet = None
        self.lastout = None


    #compute layer output from input x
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
