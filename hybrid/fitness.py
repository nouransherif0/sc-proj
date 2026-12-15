from nn.neuralnetwork import NeuralNetwork
from hybrid.encoding import ChromosomeEncoder

malignant = 0

class FitnessEvaluator:
    def __init__(self, xtrain, ytrain, xval, yval, encoder=None, epochs=80, batchsize=32, patience=10, alpha=0.02, seed=42):
        self.xtrain = xtrain
        self.ytrain = ytrain
        self.xval = xval
        self.yval = yval
        self.encoder = encoder if encoder is not None else ChromosomeEncoder(xtrain.shape[1])
        self.epochs = epochs
        self.batchsize = batchsize
        self.patience = patience
        self.alpha = alpha
        self.seed = seed
        self.cache = {}
        self.numtrained = 0

    def buildnetwork(self, sol):
        return NeuralNetwork(layers=self.encoder.layerspec(sol), lr=sol['lr'],
                             epochs=self.epochs, batchsize=self.batchsize,
                             init='xavier', seed=self.seed, loss='bce')

    def fitness(self, chromosome):
        key = tuple(chromosome.genes)
        if key in self.cache:
            return self.cache[key]

        sol = self.encoder.decode(chromosome.genes)
        if sol['numselected'] == 0:
            return 0.0

        mask = sol['mask']
        net = self.buildnetwork(sol)
        net.train(self.xtrain[:, mask], self.ytrain, self.xval[:, mask], self.yval, patience=self.patience)
        f1 = net.evaluate(self.xval[:, mask], self.yval, positive=malignant)['f1']

        ratio = sol['numselected'] / self.encoder.numfeatures
        score = f1 - self.alpha * ratio

        self.cache[key] = score
        self.numtrained += 1
        return score
    def feasible(self, chromosome):
        return sum(chromosome.genes[:self.encoder.numfeatures]) > 0
