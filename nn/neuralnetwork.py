import json
import os
import numpy as np
from nn.layer import Layer
from nn.loss import Loss
from nn import metrics


class NeuralNetwork:
    def __init__(self, layers=None, lr=0.01, epochs=100, batchsize=32, init='xavier', seed=42, loss='bce'):
        self.lr = lr
        self.epochs = epochs
        self.batchsize = batchsize
        self.init = init
        self.seed = seed
        self.lossname = loss
        self.loss = Loss(loss)
        self.layers = []
        self.history = {'trainloss': [], 'valloss': [], 'trainacc': [], 'valacc': []}

        if layers is not None:
            for i in range(len(layers)):
                insize, outsize, act = layers[i]
                s = seed + i if seed is not None else None
                self.addlayer(insize, outsize, act, init=init, seed=s)

    def addlayer(self, inputsize, outputsize, activation='sigmoid', init=None, seed=None):
        initmode = self.init if init is None else init
        if seed is None and self.seed is not None:
            seed = self.seed + len(self.layers)
        self.layers.append(Layer(inputsize, outputsize, activation=activation, init=initmode, seed=seed))

    def setconfig(self, lr=None, epochs=None, batchsize=None, init=None, loss=None):
        if lr is not None: self.lr = lr
        if epochs is not None: self.epochs = epochs
        if batchsize is not None: self.batchsize = batchsize
        if init is not None: self.init = init
        if loss is not None:
            self.lossname = loss
            self.loss = Loss(loss)

    def getconfig(self):
        return {'lr': self.lr, 'epochs': self.epochs, 'batchsize': self.batchsize,
                'init': self.init, 'seed': self.seed, 'loss': self.lossname}

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def predict(self, x):
        return self.forward(x)

    def predictclasses(self, x, threshold=0.5):
        out = self.predict(x)
        if out.ndim == 1:
            return (out >= threshold).astype(int) if len(out) == 1 else np.argmax(out)
        if out.shape[1] == 1:
            return (out >= threshold).astype(int)
        return np.argmax(out, axis=1)


    def backward(self, y):
        last = self.layers[-1]
        pred = last.lastout
        # bce+sigmoid and crossentropy+softmax simplify directly to (pred - y)
        if self.loss.simplifies(last.actname):
            grad = last.backward(self.loss.simplegrad(pred, y), skipactivation=True)
        else:
            grad = last.backward(self.loss.derivative(pred, y))

        for layer in reversed(self.layers[:-1]):
            grad = layer.backward(grad)

    def updateweights(self):
        for layer in self.layers:
            layer.update(self.lr)

    def trainbatch(self, x, y):
        pred = self.forward(x)
        bloss = self.loss.forward(pred, y)
        self.backward(y)
        self.updateweights()
        return bloss

    def train(self, xtrain, ytrain, xval=None, yval=None, patience=None, verbose=False):
        rng = np.random.default_rng(self.seed)
        n = len(xtrain)
        self.history = {'trainloss': [], 'valloss': [], 'trainacc': [], 'valacc': []}

        bestloss = np.inf
        bestw = None
        wait = 0

        for ep in range(self.epochs):
            idx = rng.permutation(n)
            for start in range(0, n, self.batchsize):
                b = idx[start:start+self.batchsize]
                self.trainbatch(xtrain[b], ytrain[b])

            tpred = self.predict(xtrain)
            self.history['trainloss'].append(self.loss.forward(tpred, ytrain))
            self.history['trainacc'].append(self.accuracyof(tpred, ytrain))

            if xval is not None:
                vpred = self.predict(xval)
                vloss = self.loss.forward(vpred, yval)
                self.history['valloss'].append(vloss)
                self.history['valacc'].append(self.accuracyof(vpred, yval))

                if patience is not None:
                    if vloss < bestloss:
                        bestloss = vloss
                        bestw = [(l.w.copy(), l.b.copy()) for l in self.layers]
                        wait = 0
                    else:
                        wait += 1
                        if wait >= patience:
                            if verbose:
                                print("early stop at epoch", ep + 1)
                            break

            if verbose and ((ep + 1) % 10 == 0 or ep == 0):
                if xval is not None:
                    print("epoch", ep + 1, "trainloss", round(self.history['trainloss'][-1], 4),
                          "valloss", round(self.history['valloss'][-1], 4))
                else:
                    print("epoch", ep + 1, "trainloss", round(self.history['trainloss'][-1], 4))

        if bestw is not None:
            for i in range(len(self.layers)):
                self.layers[i].w = bestw[i][0]
                self.layers[i].b = bestw[i][1]

        return self.history


    def accuracyof(self, pred, y):
        if pred.shape[1] == 1:
            preds = (pred >= 0.5).astype(int).flatten()
        else:
            preds = np.argmax(pred, axis=1)
        return metrics.accuracy(metrics.toclasses(y), preds)

    def evaluate(self, x, y, positive=1):
        pred = self.predict(x)
        if pred.shape[1] == 1:
            preds = (pred >= 0.5).astype(int).flatten()
            numclasses = 2
        else:
            preds = np.argmax(pred, axis=1)
            numclasses = pred.shape[1]

        yt = metrics.toclasses(y)
        cm = metrics.confusionmatrix(yt, preds, numclasses)
        p, r, f1 = metrics.prf(cm, positive)
        mse = float(np.mean((pred - y)**2))

        return {
            'loss': self.loss.forward(pred, y),
            'accuracy': metrics.accuracy(yt, preds),
            'precision': p,
            'recall': r,
            'f1': f1,
            'mse': mse,
            'rmse': float(np.sqrt(mse)),
            'confusion_matrix': cm.tolist()
        }

    def savemodel(self, filepath):
        folder = os.path.dirname(filepath)
        if folder:
            os.makedirs(folder, exist_ok=True)

        layerslist = []
        for layer in self.layers:
            layerslist.append({
                'inputsize': layer.inputsize, 'outputsize': layer.outputsize,
                'activation': layer.actname, 'init': layer.init,
                'w': layer.w.tolist(), 'b': layer.b.tolist()
            })

        with open(filepath, 'w') as f:
            json.dump({'config': self.getconfig(), 'layers': layerslist}, f, indent=2)

    @classmethod
    def loadmodel(cls, filepath):
        with open(filepath, 'r') as f:
            data = json.load(f)

        cfg = data['config']
        net = cls(lr=cfg.get('lr', 0.01), epochs=cfg.get('epochs', 100), batchsize=cfg.get('batchsize', 32),
                  init=cfg.get('init', 'xavier'), seed=cfg.get('seed', 42), loss=cfg.get('loss', 'bce'))

        for d in data['layers']:
            layer = Layer(d['inputsize'], d['outputsize'], activation=d['activation'], init=d.get('init', 'random'))
            layer.w = np.array(d['w'])
            layer.b = np.array(d['b'])
            net.layers.append(layer)
        return net
