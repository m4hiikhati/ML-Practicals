import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
CSV = 'datasets/clustering_multi.csv'  # change file here
TARGET = None  # None uses all columns for unsupervised learning
DROP = []  # optional ID or unwanted columns
df = pd.read_csv(Path(__file__).resolve().parent / CSV).drop(columns=DROP)
X = pd.get_dummies(df.drop(columns=[TARGET]) if TARGET else df, dummy_na=True, dtype=float)
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median()).fillna(0).to_numpy(dtype=float)
print('Input shape:', X.shape)
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
X_scaled = StandardScaler().fit_transform(X)
N = min(2, X.shape[0], X.shape[1])
model = PCA(n_components=N)
Z = model.fit_transform(X_scaled)
print('Original:', X.shape, 'Transformed:', Z.shape)
print('Explained variance ratio:', model.explained_variance_ratio_)
print(Z[:5])
plt.scatter(Z[:,0], Z[:,1] if N>1 else np.zeros(len(Z))); plt.show()
