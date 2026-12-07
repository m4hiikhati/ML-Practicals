# ML Practicals

10 experiments in manual order. Run from repository root.

```bash
pip install -r requirements.txt
python 02_Linear_Regression.py
```

Open the folder in VS Code. Select your Python interpreter, then run any of the ten .py scripts using Run Python File or the terminal. Dataset paths are relative to the script folder (absolute paths also work). Close plot windows to finish execution. Change CSV, TARGET and DROP at the top. For single-feature examples replace `_multi.csv` with `_single.csv`. For unsupervised data set TARGET to the label column to exclude it, or None for feature-only data. Use numeric regression targets and discrete classification targets. For a new decision-tree sample use model.predict([[values in encoded feature order]]).

Examples use 60 synthetic data rows from the original package, rounded to six decimal places. Preprocessing is deliberately compact: median imputation and dummy encoding are performed before splitting, which can leak information; for rigorous evaluation fit preprocessing on training data only. Use sufficiently large datasets with multiple classes for classification. For PCA try N=1 on the multi-feature sample. KNN and gradient descent implement algorithms manually. Use repositories during assessments only when permitted.
