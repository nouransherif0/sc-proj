import time
from data.dataloader import DataLoader
from hybrid.gaoptimizer import GAOptimizer
from run_baseline import makebaseline, malignant

dl = DataLoader('data/breastcancer.csv', seed=42)
xtrain, ytrain, xval, yval, xtest, ytest = dl.loaddata()

t0 = time.time()
opt = GAOptimizer(xtrain, ytrain, xval, yval, featurenames=dl.features, popsize=20, generations=15, seed=42)
res = opt.run()

print("ga finished in", round(time.time() - t0, 1), "sec,", opt.evaluator.numtrained, "networks trained")
print("best fitness:", round(res.best.fitness, 4))
print("best history:", [round(v, 3) for v in res.best_history])
print("features used:", opt.best['numselected'], "of", opt.numfeatures)
print("selected:", opt.selectedfeatures())
print("hidden layers:", opt.best['numhidden'], "neurons:", opt.best['neurons'], "lr:", opt.best['lr'], "act:", opt.best['activation'])

net, mask = opt.trainbest()
hybrid = net.evaluate(xtest[:, mask], ytest, positive=malignant)

base = makebaseline()
base.train(xtrain, ytrain, xval, yval)
baseline = base.evaluate(xtest, ytest, positive=malignant)

for name, r in [('baseline', baseline), ('ga-nn', hybrid)]:
    print(name, 'acc', round(r['accuracy'], 4), 'prec', round(r['precision'], 4),
          'recall', round(r['recall'], 4), 'f1', round(r['f1'], 4), 'cm', r['confusion_matrix'])

opt.savesummary('results/ga_summary.json')
net.savemodel('models/ga_model.json')
