import numpy as np

def toclasses(y):
    y = np.asarray(y)
    if y.ndim > 1 and y.shape[1] > 1:
        return np.argmax(y, axis=1)
    return y.reshape(-1).astype(int)

def confusionmatrix(ytrue, ypred, numclasses=2):
    cm = np.zeros((numclasses, numclasses), dtype=int)
    for i in range(len(ytrue)):
        cm[ytrue[i], ypred[i]] += 1
    return cm
def accuracy(ytrue, ypred):
    return float(np.mean(ytrue == ypred))


def prf(cm, positive=1):
    tp = cm[positive, positive]
    fp = cm[:, positive].sum() - tp
    fn = cm[positive, :].sum() - tp
    p = tp / (tp+fp) if (tp+fp) > 0 else 0.0
    r = tp / (tp+fn) if (tp+fn) > 0 else 0.0
    f1 = 2*p*r / (p+r) if (p+r) > 0 else 0.0
    return float(p), float(r), float(f1)
