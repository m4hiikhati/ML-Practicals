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
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
X_scaled = StandardScaler().fit_transform(X)
K = 3
model = KMeans(n_clusters=K, n_init=10, random_state=42)
labels = model.fit_predict(X_scaled)
print('Clusters:', labels, 'Inertia:', model.inertia_)
if 1 < len(np.unique(labels)) < len(X): print('Silhouette:', silhouette_score(X_scaled, labels))
plt.scatter(X_scaled[:,0], X_scaled[:,1] if X.shape[1]>1 else np.zeros(len(X)), c=labels); plt.show()
