# ganna report

## my part (member 3)

nouran did the neural network from scratch, and part 2 covered the training, the backprop and the ga. my part comes after them: take the best chromosome the ga found, build that network again, train it, and compare it with a plain network to see if the hybrid is really better.

## how the hybrid works

the chromosome is 38 bits. the first 30 are a mask over the features, 1 keeps a column and 0 drops it. the last 8 are the network settings: hidden layers, neurons, learning rate and activation. hybrid/encoding.py turns those bits into a mask and a list of layer sizes.

the fitness is the f1 on the malignant class, measured on the validation set, minus a small penalty for the number of features used (alpha 0.02), so the ga prefers fewer features when the score is close. keep the best, crossover, mutate, repeat. that is the auxiliary strategy, the ga searches and the network classifies.

the search ran 15 generations and looked at 320 chromosomes, and 140 of them were actually trained because the rest were repeats already in the cache. the best one used 7 of the 30 features, one hidden layer of 12 neurons, relu, and learning rate 0.2.

## what i wrote

run_hybrid.py opens results/ga_summary.json, decodes the genes with the same encoder the ga used, builds the network again, trains it on the training split, and evaluates train, validation and test. it saves the model to models/hybrid_model.json.

i could not reuse the baseline model, because its input layer was built for 30 features and now we only give it 7. so the network has to be built again from the layer sizes the encoder returns.

run_compare.py reads both result files and writes the tables, the bar chart and the loss curves.

## results

test split, 86 rows:

| model | features | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|
| baseline | 30 | 0.9767 | 0.9394 | 1.0000 | 0.9688 |
| hybrid | 7 | 0.9884 | 0.9688 | 1.0000 | 0.9841 |

validation split, 85 rows:

| model | features | accuracy | precision | recall | f1 |
|---|---|---|---|---|---|
| baseline | 30 | 0.9412 | 0.9000 | 0.9310 | 0.9153 |
| hybrid | 7 | 0.9882 | 1.0000 | 0.9655 | 0.9825 |

both models catch all 31 malignant cases in the test set. the baseline marks two benign cases as malignant, the hybrid marks one.

## discussion

the hybrid is better on every metric, but the test split is only 86 rows. one row is 1.16%, so the whole difference is one case, and we should not say it is much more accurate.

the part we care about is that it did the same job with 7 features instead of 30, and with 12 hidden neurons instead of 16 and 8.

the validation column looks much better for the hybrid, but that is not a fair comparison, because the ga chose the chromosome by scoring on that same split. the test split is the honest one.

## conclusion

the hybrid worked. the ga found 7 features that a small network can classify as well as a bigger network using all 30, and it made one false positive less. the cost is the search time, 140 networks, so we save the model and load it instead of searching again every run.

## appendix

### design before ai

```
ga_summary.json (best genes)
        |
        v
  encoding.decode(genes)  --->  mask (30 bits) + layersizes + lr + activation
        |                                   |
        v                                   v
  xtrain[:, mask]  ------------------>  train(...)  --->  evaluate(xtest[:, mask])
                                                            |
                                                            v
                                            results/hybrid_results.json + models/hybrid_model.json
```

the integration is small, and that was on purpose. the ga already saves the chromosome and the encoder already turns a chromosome into a network, so my part is to call them in the right order and test the result on the test split. nothing in part 1 or part 2 had to change.

the comparison uses the same csv, the same seed 42, the same 70/15/15 split and the same normalisation from the training set only.

### where i used ai

in small steps, one script at a time, and i ran and edited every file myself.

### prompts i used

1. write run_hybrid.py that loads results/ga_summary.json, decodes the genes with hybrid.encoding.ChromosomeEncoder, builds the network from the layer spec, trains it on the training split and evaluates train, val and test.
2. write run_compare.py that reads both result files and makes a comparison table, a bar chart of the test scores and a plot of the loss curves.
3. on an 86 row test split, how many rows is a difference of 0.0117 in accuracy, and is the validation split a fair comparison if the ga selected on it.
