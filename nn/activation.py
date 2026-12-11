import numpy as np


class Activation:
    #save activation name
    def __init__(self, name='sigmoid'):
        self.name = name.lower().strip()


    #apply activation function on x
    def forward(self, x):
        if self.name == 'sigmoid':
            xc = np.clip(x, -500, 500)
            return 1.0 / (1.0 + np.exp(-xc))

        elif self.name == 'tanh':
            xc = np.clip(x, -250, 250)
            #tanh formula using exp
            return (2.0 / (1.0 + np.exp(-2.0 * xc))) - 1.0


        elif self.name == 'relu':
            return np.maximum(0.0, x)

        elif self.name == 'softmax':
            if x.ndim == 1:
                exps = np.exp(x - np.max(x))
                return exps / np.sum(exps)
            else:
                exps = np.exp(x - np.max(x, axis=1, keepdims=True))
                return exps / np.sum(exps, axis=1, keepdims=True)

        elif self.name == 'linear':
            return x
        else:
            raise ValueError('unknown activation: ' + self.name)


    #calculate derivative for backprop
    def derivative(self, x):
        if self.name == 'sigmoid':
            s = self.forward(x)
            return s * (1.0 - s)

        elif self.name == 'tanh':
            t = self.forward(x)
            return 1.0 - t * t

        elif self.name == 'relu':
            return (x > 0).astype(np.float64)

        elif self.name == 'softmax':
            #used with cross entropy later
            return np.ones_like(x)

        elif self.name == 'linear':
            return np.ones_like(x)

        else:
            raise ValueError('unknown activation: ' + self.name)
