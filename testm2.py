import numpy as np
from data.dataloader import DataLoader
from nn.loss import Loss
from nn.neuralnetwork import NeuralNetwork

def numericgrad(net, x, y, layer, which, eps=1e-6):
    arr = layer.w if which == 'w' else layer.b
    g = np.zeros_like(arr)
    for i in np.ndindex(arr.shape):
        old = arr[i]
        arr[i] = old + eps
        lp = net.loss.forward(net.forward(x), y)
        arr[i] = old - eps
        lm = net.loss.forward(net.forward(x), y)
        arr[i] = old
        g[i] = (lp - lm) / (2*eps)
    return g

def gradcheck(layers, loss, y, name):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, layers[0][0]))
    net = NeuralNetwork(layers=layers, loss=loss, seed=1)
    net.forward(x)
    net.backward(y)
    worst = 0.0
    for layer in net.layers:
        for which, ana in (('w', layer.dw), ('b', layer.db)):
            num = numericgrad(net, x, y, layer, which)
            diff = np.max(np.abs(num - ana))
            if diff > worst:
                worst = diff
    print('gradcheck', name, 'max diff:', worst)
    assert worst < 1e-6, 'backprop gradient is wrong for ' + name

ybin = np.array([[0], [1], [1], [0], [1], [0]], dtype=float)
yone = np.eye(3)[[0, 1, 2, 0, 1, 2]]

gradcheck([(4, 5, 'tanh'), (5, 1, 'sigmoid')], 'bce', ybin, 'bce + sigmoid')
gradcheck([(4, 5, 'relu'), (5, 1, 'sigmoid')], 'mse', ybin, 'mse + sigmoid')
gradcheck([(4, 5, 'sigmoid'), (5, 3, 'softmax')], 'crossentropy', yone, 'crossentropy + softmax')
gradcheck([(4, 5, 'tanh'), (5, 1, 'linear')], 'mse', ybin, 'mse + linear')

assert abs(Loss('bce').forward(np.array([[0.5]]), np.array([[1.0]])) - np.log(2)) < 1e-9
assert Loss('mse').forward(np.array([[1.0]]), np.array([[0.0]])) == 1.0

# test xor learning
x = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y = np.array([[0],[1],[1],[0]], dtype=float)
xor = NeuralNetwork(layers=[(2, 4, 'tanh'), (4, 1, 'sigmoid')], lr=0.5, epochs=2000, batchsize=4, seed=3)
hist = xor.train(x, y)
print('xor loss', round(hist['trainloss'][0], 4), '->', round(hist['trainloss'][-1], 4))
assert hist['trainloss'][-1] < hist['trainloss'][0]
assert xor.evaluate(x, y)['accuracy'] == 1.0

dl = DataLoader('data/breastcancer.csv', seed=42)
xtrain, ytrain, xval, yval, xtest, ytest = dl.loaddata()

nn = NeuralNetwork(layers=[(30, 16, 'relu'), (16, 8, 'tanh'), (8, 1, 'sigmoid')],
                   lr=0.05, epochs=60, batchsize=32, init='xavier', seed=42)
hist = nn.train(xtrain, ytrain, xval, yval)
assert hist['trainloss'][-1] < hist['trainloss'][0]
res = nn.evaluate(xtest, ytest, positive=0)
print('test result:', res['accuracy'], res['f1'])
assert res['accuracy'] > 0.9

nn.savemodel('models/m2testmodel.json')
loaded = NeuralNetwork.loadmodel('models/m2testmodel.json')
assert np.allclose(nn.predict(xtest), loaded.predict(xtest))
assert loaded.getconfig() == nn.getconfig()
assert loaded.evaluate(xtest, ytest, positive=0)['accuracy'] == res['accuracy']

print('all member 2 tests passed!')
