import numpy as np

neurons = [4, 8, 12, 16, 24, 32, 48, 64]
lrs = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
acts = ['relu', 'tanh']
hiddenopts = [1, 2]

def bitstoint(bits):
    val = 0
    for b in bits:
        val = val*2 + int(b)
    return val


class ChromosomeEncoder:
    def __init__(self, numfeatures=30):
        self.numfeatures = numfeatures
        self.length = numfeatures + 8

    def decode(self, genes):
        if len(genes) != self.length:
            raise ValueError('wrong chromosome length')
        n = self.numfeatures
        mask = np.array(genes[:n], dtype=bool)
        numhidden = hiddenopts[bitstoint(genes[n:n+1])]
        nneurons = neurons[bitstoint(genes[n+1:n+4])]
        lr = lrs[bitstoint(genes[n+4:n+7])]
        act = acts[bitstoint(genes[n+7:n+8])]
        return {'mask': mask, 'numselected': int(mask.sum()), 'numhidden': numhidden,
                'neurons': nneurons, 'lr': lr, 'activation': act}


    def layerspec(self, sol):
        cur = sol['numselected']
        layers = []
        for i in range(sol['numhidden']):
            if i == 0:
                size = sol['neurons']
            else:
                size = max(4, sol['neurons']//2)
            layers.append((cur, size, sol['activation']))
            cur = size
        layers.append((cur, 1, 'sigmoid'))
        return layers
