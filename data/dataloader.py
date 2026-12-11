import numpy as np
import pandas as pd


class DataLoader:
    #setup file path and seed
    def __init__(self, filepath='data/breastcancer.csv', seed=42):
        self.filepath = filepath
        self.seed = seed
        self.mean = None
        self.std = None
        self.features = []


    #load csv, clean, split and normalize data
    def loaddata(self, trainratio=0.7, valratio=0.15, norm='standard'):
        df = pd.read_csv(self.filepath)

        #remove duplicates and empty rows
        df = df.drop_duplicates()
        df = df.dropna()


        #convert text columns to numbers if any
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].astype('category').cat.codes

        self.features = [c for c in df.columns if c != 'target']
        x = df[self.features].values.astype(np.float64)
        y = df['target'].values.astype(np.float64).reshape(-1, 1)

        #shuffle data before splitting
        rng = np.random.default_rng(self.seed)
        idx = np.arange(len(x))
        rng.shuffle(idx)
        x = x[idx]
        y = y[idx]


        n = len(x)
        n1 = int(n * trainratio)
        n2 = int(n * (trainratio + valratio))

        xtrain, ytrain = x[:n1], y[:n1]
        xval, yval = x[n1:n2], y[n1:n2]
        xtest, ytest = x[n2:], y[n2:]


        #normalize with train mean and std
        if norm == 'standard':
            self.mean = np.mean(xtrain, axis=0)
            self.std = np.std(xtrain, axis=0)
            self.std[self.std == 0] = 1.0
            xtrain = (xtrain - self.mean) / self.std
            xval = (xval - self.mean) / self.std
            xtest = (xtest - self.mean) / self.std
        elif norm == 'minmax':
            mn = np.min(xtrain, axis=0)
            mx = np.max(xtrain, axis=0)
            diff = mx - mn
            diff[diff == 0] = 1.0
            xtrain = (xtrain - mn) / diff
            xval = (xval - mn) / diff
            xtest = (xtest - mn) / diff

        return xtrain, ytrain, xval, yval, xtest, ytest


    #split data into mini batches
    def getbatches(self, x, y, batchsize=32, shuffle=True):
        n = len(x)
        idx = np.arange(n)
        if shuffle:
            np.random.shuffle(idx)

        batches = []
        for start in range(0, n, batchsize):
            end = start + batchsize
            batchidx = idx[start:end]
            batches.append((x[batchidx], y[batchidx]))
        return batches
