import json
import os
from data.dataloader import DataLoader
from nn.neuralnetwork import NeuralNetwork

malignant = 0

def makebaseline():
    return NeuralNetwork(layers=[(30, 16, 'relu'), (16, 8, 'tanh'), (8, 1, 'sigmoid')],
                         lr=0.05, epochs=100, batchsize=32, init='xavier', seed=42, loss='bce')

if __name__ == '__main__':
    dl = DataLoader('data/breastcancer.csv', seed=42)
    xtrain, ytrain, xval, yval, xtest, ytest = dl.loaddata()

    nn = makebaseline()
    hist = nn.train(xtrain, ytrain, xval, yval, verbose=True)

    res = {
        'config': nn.getconfig(),
        'architecture': [(l.inputsize, l.outputsize, l.actname) for l in nn.layers],
        'num_features': xtrain.shape[1],
        'train': nn.evaluate(xtrain, ytrain, positive=malignant),
        'val': nn.evaluate(xval, yval, positive=malignant),
        'test': nn.evaluate(xtest, ytest, positive=malignant),
        'history': hist
    }

    os.makedirs('results', exist_ok=True)
    nn.savemodel('models/baseline_model.json')
    with open('results/baseline_results.json', 'w') as f:
        json.dump(res, f, indent=2)

    for split in ['train', 'val', 'test']:
        r = res[split]
        print(split, 'acc', round(r['accuracy'],4), 'prec', round(r['precision'],4),
              'recall', round(r['recall'],4), 'f1', round(r['f1'],4), 'cm', r['confusion_matrix'])

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 4))
        plt.plot(hist['trainloss'], label='train loss')
        plt.plot(hist['valloss'], label='val loss')
        plt.xlabel('epoch')
        plt.ylabel('binary cross entropy')
        plt.title('Baseline NN training curve')
        plt.legend()
        plt.tight_layout()
        plt.savefig('results/baseline_loss.png', dpi=150)
        print('saved results/baseline_loss.png')
    except ImportError:
        print('matplotlib not installed, skipped plot')
