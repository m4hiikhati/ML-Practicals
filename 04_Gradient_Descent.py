import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
CSV = 'datasets/regression_multi.csv'  # change file here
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
mu = X_train.mean(axis=0); sigma = X_train.std(axis=0)
sigma[sigma == 0] = 1
X_train = (X_train-mu)/sigma; X_test = (X_test-mu)/sigma
w = np.zeros(X_train.shape[1]); b = 0.; lr = .01
loss = []
for _ in range(2000):
    error = X_train @ w + b - y_train
    loss.append(np.mean(error**2))
    w -= lr * 2 * (X_train.T @ error)/len(y_train)
    b -= lr * 2 * error.mean()
pred = X_test @ w + b
print('Weights:', w, 'Bias:', b, 'MSE:', np.mean((y_test-pred)**2))
plt.plot(loss); plt.xlabel('Iteration'); plt.ylabel('MSE'); plt.show()
