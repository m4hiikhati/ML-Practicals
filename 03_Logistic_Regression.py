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
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LogisticRegression
model = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), StandardScaler(), LogisticRegression(max_iter=2000))
model.fit(X_train, y_train)
pred = model.predict(X_test)
from sklearn.metrics import accuracy_score, confusion_matrix
print('Accuracy:', accuracy_score(y_test, pred))
print('Confusion matrix:\n', confusion_matrix(y_test, pred))
if X.shape[1] == 1 and len(model.classes_) == 2:
    grid = np.linspace(X.min(), X.max(), 300).reshape(-1,1)
    plt.scatter(X[:,0], (y == model.classes_[1]).astype(int))
    plt.plot(grid[:,0], model.predict_proba(grid)[:,1]); plt.show()
else:
    print('Sample class probabilities:', model.predict_proba(X_test[:5]))
