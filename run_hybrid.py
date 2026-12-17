"""takes the best chromosome from the ga, rebuilds the network, trains it and tests it."""
import json
import os

from data.dataloader import DataLoader
from hybrid.encoding import ChromosomeEncoder
from nn.neuralnetwork import NeuralNetwork

MALIGNANT = 0


def loadga(path='results/ga_summary.json'):
    with open(path) as f:
        return json.load(f)


def buildfromgenes(genes, numfeatures, lr=None, epochs=80, seed=42):
    enc = ChromosomeEncoder(numfeatures)
    sol = enc.decode(genes)
    net = NeuralNetwork(layers=enc.layerspec(sol), lr=sol['lr'] if lr is None else lr,
                        epochs=epochs, batchsize=32, init='xavier', seed=seed, loss='bce')
    return sol, net


def run():
    dl = DataLoader('data/breastcancer.csv', seed=42)
    xtrain, ytrain, xval, yval, xtest, ytest = dl.loaddata()

    ga = loadga()
    genes = ga['genes']
    sol, net = buildfromgenes(genes, xtrain.shape[1], epochs=80, seed=42)
    mask = sol['mask']

    print('GA selected %d of %d features' % (sol['numselected'], xtrain.shape[1]))
    print('architecture', [(l.inputsize, l.outputsize, l.actname) for l in net.layers])
    print('lr', sol['lr'], 'activation', sol['activation'])

    hist = net.train(xtrain[:, mask], ytrain, xval[:, mask], yval, patience=10, verbose=False)

    res = {
        'method': 'neuro-genetic (GA feature subset + GA network hyperparameters)',
        'strategy': 'auxiliary: the GA searches, the network classifies',
        'genes': genes,
        'num_features_used': int(sol['numselected']),
        'selected_features': [dl.features[i] for i in range(len(mask)) if mask[i]],
        'architecture': [(l.inputsize, l.outputsize, l.actname) for l in net.layers],
        'lr': sol['lr'],
        'activation': sol['activation'],
        'train': net.evaluate(xtrain[:, mask], ytrain, positive=MALIGNANT),
        'val': net.evaluate(xval[:, mask], yval, positive=MALIGNANT),
        'test': net.evaluate(xtest[:, mask], ytest, positive=MALIGNANT),
        'history': hist,
    }

    os.makedirs('results', exist_ok=True)
    net.savemodel('models/hybrid_model.json')
    with open('results/hybrid_results.json', 'w') as f:
        json.dump(res, f, indent=2)

    for split in ['train', 'val', 'test']:
        r = res[split]
        print(split, 'acc', round(r['accuracy'], 4), 'prec', round(r['precision'], 4),
              'recall', round(r['recall'], 4), 'f1', round(r['f1'], 4), 'cm', r['confusion_matrix'])

    return res


if __name__ == '__main__':
    run()
