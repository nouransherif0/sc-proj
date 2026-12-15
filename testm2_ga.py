import numpy as np
from data.dataloader import DataLoader
from ga_toolbox.chromosomes import BinaryChromosome
from hybrid.encoding import ChromosomeEncoder
from hybrid.fitness import FitnessEvaluator
from hybrid.gaoptimizer import GAOptimizer

dl = DataLoader('data/breastcancer.csv', seed=42)
xtrain, ytrain, xval, yval, xtest, ytest = dl.loaddata()

enc = ChromosomeEncoder(30)
assert enc.length == 38
genes = [1, 0]*15 + [1] + [0, 1, 1] + [1, 0, 0] + [1]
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
empty = BinaryChromosome([0]*38)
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
print('all member 2 ga tests passed!')
