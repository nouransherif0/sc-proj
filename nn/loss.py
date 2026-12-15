import numpy as np

class Loss:
    def __init__(self, name='bce'):
        self.name = name.lower()
        self.eps = 1e-12

    def forward(self, pred, y):
        if self.name == 'mse':
            return float(np.mean((pred - y)**2))
        p = np.clip(pred, self.eps, 1.0-self.eps)
        if self.name == 'bce':
            return float(-np.mean(y*np.log(p) + (1.0-y)*np.log(1.0-p)))
        return float(-np.sum(y*np.log(p)) / pred.shape[0])


    def derivative(self, pred, y):
        if self.name == 'mse':
            return 2.0*(pred - y) / pred.size
        p = np.clip(pred, self.eps, 1.0-self.eps)
        if self.name == 'bce':
            return (-(y/p) + (1.0-y)/(1.0-p)) / pred.size
        return -(y/p) / pred.shape[0]

    def simplifies(self, actname):
        if self.name == 'bce' and actname == 'sigmoid':
            return True
        if self.name == 'crossentropy' and actname == 'softmax':
            return True
        return False
    # shortcut gradient before output activation
    def simplegrad(self, pred, y):
        if self.name == 'bce':
            return (pred - y) / pred.size
        return (pred - y) / pred.shape[0]
