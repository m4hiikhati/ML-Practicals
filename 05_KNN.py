import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
CSV = 'datasets/classification_multi.csv'  # change file here
TARGET = 'target'  # None uses all columns for unsupervised learning
DROP = []  # optional ID or unwanted columns
df = pd.read_csv(Path(__file__).resolve().parent / CSV).drop(columns=DROP)
df = df.dropna(subset=[TARGET])
y = df[TARGET].to_numpy()
X = pd.get_dummies(df.drop(columns=TARGET), dummy_na=True, dtype=float)
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median()).fillna(0).to_numpy(dtype=float)
print('Input shape:', X.shape)
rng = np.random.default_rng(42)
idx = rng.permutation(len(X)); cut = int(.75*len(X))
X_train, X_test = X[idx[:cut]], X[idx[cut:]]
y_train, y_test = y[idx[:cut]], y[idx[cut:]]
mu = X_train.mean(axis=0); sigma = X_train.std(axis=0); sigma[sigma==0]=1
X_train = (X_train-mu)/sigma; X_test = (X_test-mu)/sigma
K = min(5, len(y_train))
def predict(sample):
    distances = np.linalg.norm(X_train-sample, axis=1)
    nearest = y_train[np.argsort(distances)[:K]]
    labels, counts = np.unique(nearest, return_counts=True)
    return labels[np.argmax(counts)]
pred = np.array([predict(row) for row in X_test])
print('Predictions:', pred)
print('Accuracy:', np.mean(pred==y_test))
print(pd.crosstab(y_test, pred, rownames=['Actual'], colnames=['Predicted']))
