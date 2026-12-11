import json
import os
import numpy as np
from nn.layer import Layer


class NeuralNetwork:
    #setup network hyperparams and layers
    def __init__(self, layers=None, lr=0.01, epochs=100, batchsize=32, init='xavier', seed=42):
        self.lr = lr
        self.epochs = epochs
        self.batchsize = batchsize
        self.init = init
        self.seed = seed
        self.layers = []

        if layers is not None:
            for i, item in enumerate(layers):
                insize, outsize, act = item
                layerseed = None if seed is None else seed + i
                self.addlayer(insize, outsize, act, init=init, seed=layerseed)


    #add a new layer to the network
    def addlayer(self, inputsize, outputsize, activation='sigmoid', init=None, seed=None):
        useinit = self.init if init is None else init
        if seed is None and self.seed is not None:
            seed = self.seed + len(self.layers)
        layer = Layer(inputsize, outputsize, activation=activation, init=useinit, seed=seed)
        self.layers.append(layer)


    #update training settings
    def setconfig(self, lr=None, epochs=None, batchsize=None, init=None):
        if lr is not None:
            self.lr = lr
        if epochs is not None:
            self.epochs = epochs
        if batchsize is not None:
            self.batchsize = batchsize
        if init is not None:
            self.init = init


    #return settings dict
    def getconfig(self):
        return {
            'lr': self.lr,
            'epochs': self.epochs,
            'batchsize': self.batchsize,
            'init': self.init,
            'seed': self.seed
        }


    #pass input through all layers
    def forward(self, x):
        cur = x
        for layer in self.layers:
            cur = layer.forward(cur)
        return cur


    #get predicted output values
    def predict(self, x):
        return self.forward(x)


    #convert predictions to class labels
    def predictclasses(self, x, threshold=0.5):
        out = self.predict(x)
        if out.ndim == 1:
            if len(out) == 1:
                return (out >= threshold).astype(int)
            return np.argmax(out)
        if out.shape[1] == 1:
            return (out >= threshold).astype(int)
        return np.argmax(out, axis=1)


    #save model weights and config to json
    def savemodel(self, filepath):
        folder = os.path.dirname(filepath)
        if folder != '' and not os.path.exists(folder):
            os.makedirs(folder)

        data = {
            'config': self.getconfig(),
            'layers': []
        }

        for layer in self.layers:
            layerdata = {
                'inputsize': layer.inputsize,
                'outputsize': layer.outputsize,
                'activation': layer.actname,
                'init': layer.init,
                'w': layer.w.tolist(),
                'b': layer.b.tolist()
            }
            data['layers'].append(layerdata)

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)


    #load model back from json file
    @classmethod
    def loadmodel(cls, filepath):
        with open(filepath, 'r') as f:
            data = json.load(f)

        cfg = data['config']
        net = cls(
            lr=cfg.get('lr', 0.01),
            epochs=cfg.get('epochs', 100),
            batchsize=cfg.get('batchsize', 32),
            init=cfg.get('init', 'xavier'),
            seed=cfg.get('seed', 42)
        )

        for ld in data['layers']:
            layer = Layer(
                ld['inputsize'],
                ld['outputsize'],
                activation=ld['activation'],
                init=ld.get('init', 'random')
            )
            layer.w = np.array(ld['w'], dtype=np.float64)
            layer.b = np.array(ld['b'], dtype=np.float64)
            net.layers.append(layer)

        return net
