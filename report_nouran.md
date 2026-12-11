# nouran sherif report

## setup and choices

we decided to use python because we already used it in assignment 1 and we have numpy and pandas installed. for the problem we picked breast cancer classification (predicting if a tumor is malignant or benign). the hybrid system will be neuro genetic, where we combine the neural network from part 1 with our ga toolbox from assignment 1. the strategy is auxiliary, so the ga will help pick better hyperparameters or features for the neural network.

## problem statement

in this project we want to classify breast cancer cases into malignant (0) or benign (1) using 30 numerical features measured from cell images like radius, texture, area, and smoothness. a normal neural network can learn these patterns, and using a genetic algorithm with it helps us find better settings instead of guessing them by hand.

## dataset and preprocessing

we used the breast cancer wisconsin dataset saved in data/breastcancer.csv. it has 569 rows and 30 features plus the target column.

in data/dataloader.py we made the dataloader class to do the preprocessing steps:

- remove any duplicate rows or rows with missing values
- convert any text columns to numbers just in case
- shuffle the rows with seed 42 and split them 70% train (398 rows), 15% validation (85 rows), and 15% test (86 rows)
- normalize the features using the mean and standard deviation of the training set only so we dont leak info from val or test
- added getbatches to split data into mini batches for member 2 when training

## neural network architecture and save/load

we built the neural network from scratch without any nn libraries, using simple matrix math:

in nn/activation.py we made the activation class with relu, sigmoid, tanh, softmax, and linear, along with their derivatives so member 2 can use them in backprop.

in nn/layer.py each layer stores a weight matrix w of shape (outputsize, inputsize) where each row has the weights going into one neuron, plus a bias vector b. weights can be initialized with random, xavier, he, or zeros. the forward function calculates net = w \* x + b and applies the activation function, and saves the input, net, and output for backprop.

in nn/neuralnetwork.py the neuralnetwork class holds the list of layers and the hyperparameters (lr, epochs, batchsize, init, seed). we can add layers using addlayer or pass them directly when creating the network. forward and predict pass the input through all layers to get the output values. savemodel writes the config, layer sizes, activations, weights, and biases into a json file, and loadmodel reads the json file back and rebuilds the exact same network. we tested this in testm1.py and checked that the loaded model gives the exact same predictions, and we also checked our forward pass against a hand-calculated xnor example (got 0.759).

## appendix (for member 3)

### initial design before using ai

before writing code with ai we drew a quick diagram of the classes we need:

```
dataloader ---> neuralnetwork ---> json file (weights + config)
                   |
                   v
                 layer ---> activation
```

dataloader loads and cleans the csv and gives train/val/test arrays. neuralnetwork has a list of layers, runs forward and predict, and saves/loads json. each layer has w and b and uses activation.

### ai prompts used by nouran sherif

1. write a simple python dataloader class with pandas and numpy to load data/breastcancer.csv, clean it, split 70/15/15, and normalize using train mean and std.
2. write an activation class in python with relu, sigmoid, tanh, softmax, and their derivatives.
3. write a layer class where w is (outputsize, inputsize) with random, xavier, and he init and forward pass for 1d and 2d inputs.
4. write a neuralnetwork class with layers, lr, epochs, batchsize, forward, predict, and json save/load.
