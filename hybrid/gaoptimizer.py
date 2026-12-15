import json
import os
from ga_toolbox.chromosomes import BinaryChromosome
from ga_toolbox.config import GAConfig
from ga_toolbox.ga import GeneticAlgorithm
from ga_toolbox.selection import TournamentSelection
from ga_toolbox.crossover import MultiPointCrossover
from ga_toolbox.mutation import BitFlipMutation
from ga_toolbox.replacement import GenerationalReplacement
from hybrid.encoding import ChromosomeEncoder
from hybrid.fitness import FitnessEvaluator

class GAOptimizer:
    def __init__(self, xtrain, ytrain, xval, yval, featurenames=None,
                 popsize=20, generations=15, crossrate=0.9, mutrate=0.3, generate=0.03,
                 elitism=2, tournament=3, epochs=80, patience=10, alpha=0.02, seed=42):
        self.numfeatures = xtrain.shape[1]
        self.featurenames = featurenames
        self.encoder = ChromosomeEncoder(self.numfeatures)
        self.evaluator = FitnessEvaluator(xtrain, ytrain, xval, yval, self.encoder,
                                          epochs=epochs, patience=patience, alpha=alpha, seed=seed)
        self.xtrain = xtrain
        self.ytrain = ytrain
        self.xval = xval
        self.yval = yval
        self.result = None
        self.best = None

        self.tournament = tournament
        self.generate = generate
        self.elitism = elitism
        self.config = GAConfig(population_size=popsize, max_generations=generations,
                               crossover_rate=crossrate, mutation_rate=mutrate,
                               elitism_count=elitism, tournament_size=tournament,
                               maximize=True, seed=seed)

    def run(self):
        length = self.encoder.length
        ga = GeneticAlgorithm(
            chromosome_factory=lambda: BinaryChromosome.random(length),
            fitness_fn=self.evaluator.fitness,
            feasibility_fn=self.evaluator.feasible,
            config=self.config,
            selection=TournamentSelection(self.tournament),
            crossover=MultiPointCrossover(points=2),
            mutation=BitFlipMutation(gene_rate=self.generate),
            replacement=GenerationalReplacement(self.elitism)
        )
        self.result = ga.run()
        self.best = self.encoder.decode(self.result.best.genes)
        return self.result

    def selectedfeatures(self):
        mask = self.best['mask']
        out = []
        for i in range(len(mask)):
            if mask[i]:
                out.append(i if self.featurenames is None else self.featurenames[i])
        return out

    def trainbest(self, epochs=None):
        mask = self.best['mask']
        net = self.evaluator.buildnetwork(self.best)
        if epochs is not None:
            net.setconfig(epochs=epochs)
        net.train(self.xtrain[:, mask], self.ytrain, self.xval[:, mask], self.yval, patience=self.evaluator.patience)
        return net, mask

    def savesummary(self, filepath):
        folder = os.path.dirname(filepath)
        if folder:
            os.makedirs(folder, exist_ok=True)

        data = {
            'best_fitness': self.result.best.fitness,
            'generations_run': self.result.generations_run,
            'networks_trained': self.evaluator.numtrained,
            'genes': self.result.best.genes,
            'num_selected_features': self.best['numselected'],
            'selected_features': self.selectedfeatures(),
            'num_hidden_layers': self.best['numhidden'],
            'neurons': self.best['neurons'],
            'lr': self.best['lr'],
            'hidden_activation': self.best['activation'],
            'best_history': self.result.best_history,
            'avg_history': self.result.avg_history,
            'ga_config': vars(self.config)
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
