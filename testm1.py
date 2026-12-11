import numpy as np
from data.dataloader import DataLoader
from nn.activation import Activation
from nn.layer import Layer
from nn.neuralnetwork import NeuralNetwork


#1. test data loader
loader = DataLoader('data/breastcancer.csv', seed=42)
xtrain, ytrain, xval, yval, xtest, ytest = loader.loaddata()

print('train shape:', xtrain.shape, ytrain.shape)
print('val shape:', xval.shape, yval.shape)
print('test shape:', xtest.shape, ytest.shape)

assert xtrain.shape[1] == 30
assert len(xtrain) + len(xval) + len(xtest) == 569

batches = loader.getbatches(xtrain, ytrain, batchsize=32)
print('num batches:', len(batches), 'first batch:', batches[0][0].shape)


#2. test activations
v = np.array([-1.5, 0.0, 2.0])
for name in ['relu', 'sigmoid', 'tanh', 'softmax']:
    act = Activation(name)
    res = act.forward(v)
    print(name, '->', np.round(res, 4))

assert np.isclose(np.sum(Activation('softmax').forward(v)), 1.0)


#3. check xnor forward pass example
testnn = NeuralNetwork(lr=0.3, epochs=1, batchsize=1)
h = Layer(2, 2, activation='sigmoid')
h.w = np.array([[-0.9, 1.0], [1.0, 1.0]])
h.b = np.array([0.3, -1.2])

o = Layer(2, 1, activation='sigmoid')
o.w = np.array([[1.0, 0.8]])
o.b = np.array([0.0])

testnn.layers = [h, o]
outval = testnn.predict(np.array([0.0, 1.0]))
print('xnor example output (expected ~0.759):', round(float(outval[0]), 3))
assert abs(float(outval[0]) - 0.759) < 0.005


#4. test nn config, predict, save and load
nn = NeuralNetwork(
    layers=[(30, 16, 'relu'), (16, 8, 'tanh'), (8, 1, 'sigmoid')],
    lr=0.01,
    epochs=50,
    batchsize=32,
    init='xavier',
    seed=42
)

preds1 = nn.predict(xtest[:10])
cls1 = nn.predictclasses(xtest[:10])
print('sample preds:', np.round(preds1.flatten(), 4))
print('sample classes:', cls1.flatten())


modelpath = 'models/m1testmodel.json'
nn.savemodel(modelpath)
loadednn = NeuralNetwork.loadmodel(modelpath)

preds2 = loadednn.predict(xtest[:10])
assert np.allclose(preds1, preds2), 'reloaded model predictions do not match!'
assert nn.getconfig() == loadednn.getconfig(), 'config mismatch after load!'

print('all nouran sherif tests passed!')
