import numpy as np
from data.dataloader import DataLoader
from ga_toolbox.chromosomes import BinaryChromosome
from hybrid.encoding import ChromosomeEncoder
from hybrid.fitness import FitnessEvaluator
from hybrid.gaoptimizer import GAOptimizer
from nn.activation import Activation
from nn.layer import Layer
from nn.loss import Loss
from nn.neuralnetwork import NeuralNetwork


#test data loader, activations, forward pass and save/load
def testpart1():
    loader = DataLoader('data/breastcancer.csv', seed=42)
    xtrain, ytrain, xval, yval, xtest, ytest = loader.loaddata()

    assert xtrain.shape[1] == 30
    assert len(xtrain) + len(xval) + len(ytest) == 569

    batches = loader.getbatches(xtrain, ytrain, batchsize=32)
    assert len(batches) > 0

    v = np.array([-1.5, 0.0, 2.0])
    for name in ['relu', 'sigmoid', 'tanh', 'softmax']:
        act = Activation(name)
        res = act.forward(v)
        assert res.shape == v.shape
    assert np.isclose(np.sum(Activation('softmax').forward(v)), 1.0)

    #check xnor forward pass example
    testnn = NeuralNetwork(lr=0.3, epochs=1, batchsize=1)
    h = Layer(2, 2, activation='sigmoid')
    h.w = np.array([[-0.9, 1.0], [1.0, 1.0]])
    h.b = np.array([0.3, -1.2])
    o = Layer(2, 1, activation='sigmoid')
    o.w = np.array([[1.0, 0.8]])
    o.b = np.array([0.0])
    testnn.layers = [h, o]
    outval = testnn.predict(np.array([0.0, 1.0]))
    assert abs(float(outval[0]) - 0.759) < 0.005

    nn = NeuralNetwork(
        layers=[(30, 16, 'relu'), (16, 8, 'tanh'), (8, 1, 'sigmoid')],
        lr=0.01, epochs=50, batchsize=32, init='xavier', seed=42
    )
    preds1 = nn.predict(xtest[:10])
    nn.savemodel('models/m1testmodel.json')
    loadednn = NeuralNetwork.loadmodel('models/m1testmodel.json')
    preds2 = loadednn.predict(xtest[:10])
    assert np.allclose(preds1, preds2)
    assert nn.getconfig() == loadednn.getconfig()
    print('part 1 core tests passed')


#numerical gradient helper for backprop check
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
        g[i] = (lp - lm) / (2 * eps)
    return g


#check analytical vs numerical gradients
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


#test backprop, loss, training and evaluation
def testbackprop():
    ybin = np.array([[0], [1], [1], [0], [1], [0]], dtype=float)
    yone = np.eye(3)[[0, 1, 2, 0, 1, 2]]

    gradcheck([(4, 5, 'tanh'), (5, 1, 'sigmoid')], 'bce', ybin, 'bce + sigmoid')
    gradcheck([(4, 5, 'relu'), (5, 1, 'sigmoid')], 'mse', ybin, 'mse + sigmoid')
    gradcheck([(4, 5, 'sigmoid'), (5, 3, 'softmax')], 'crossentropy', yone, 'crossentropy + softmax')
    gradcheck([(4, 5, 'tanh'), (5, 1, 'linear')], 'mse', ybin, 'mse + linear')

    assert abs(Loss('bce').forward(np.array([[0.5]]), np.array([[1.0]])) - np.log(2)) < 1e-9
    assert Loss('mse').forward(np.array([[1.0]]), np.array([[0.0]])) == 1.0

    #test xor learning
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([[0], [1], [1], [0]], dtype=float)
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
    print('baseline test result:', round(res['accuracy'], 4), round(res['f1'], 4))
    assert res['accuracy'] > 0.9

    nn.savemodel('models/m2testmodel.json')
    loaded = NeuralNetwork.loadmodel('models/m2testmodel.json')
    assert np.allclose(nn.predict(xtest), loaded.predict(xtest))
    assert loaded.getconfig() == nn.getconfig()
    assert loaded.evaluate(xtest, ytest, positive=0)['accuracy'] == res['accuracy']
    print('backprop and training tests passed')


#test ga encoding, fitness and hybrid optimization
def testga():
    dl = DataLoader('data/breastcancer.csv', seed=42)
    xtrain, ytrain, xval, yval, xtest, ytest = dl.loaddata()

    enc = ChromosomeEncoder(30)
    assert enc.length == 38
    genes = [1, 0] * 15 + [1] + [0, 1, 1] + [1, 0, 0] + [1]
    sol = enc.decode(genes)
    assert sol['numselected'] == 15
    assert sol['numhidden'] == 2
    assert sol['neurons'] == 16
    assert sol['lr'] == 0.05
    assert sol['activation'] == 'tanh'
    assert enc.layerspec(sol) == [(15, 16, 'tanh'), (16, 8, 'tanh'), (8, 1, 'sigmoid')]
    print('encoding ok')

    ev = FitnessEvaluator(xtrain, ytrain, xval, yval, enc, epochs=30)
    c = BinaryChromosome.random(38)
    f1 = ev.fitness(c)
    f2 = ev.fitness(c)
    assert f1 == f2 and ev.numtrained == 1
    assert 0.0 <= f1 <= 1.0
    empty = BinaryChromosome([0] * 38)
    assert ev.feasible(empty) is False and ev.fitness(empty) == 0.0
    print('fitness ok:', round(f1, 4))

    opt = GAOptimizer(xtrain, ytrain, xval, yval, featurenames=dl.features,
                      popsize=8, generations=3, epochs=30, seed=1)
    res = opt.run()
    assert res.best_history[-1] >= res.best_history[0]
    net, mask = opt.trainbest()
    test = net.evaluate(xtest[:, mask], ytest, positive=0)
    assert net.layers[0].inputsize == mask.sum()
    print('ga run ok: features', int(mask.sum()), 'test acc', round(test['accuracy'], 4))

    opt.savesummary('results/ga_test_summary.json')
    print('ga and hybrid tests passed')


if __name__ == '__main__':
    testpart1()
    testbackprop()
    testga()
    print('all project tests passed!')
