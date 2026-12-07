import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sklearn
import sys
for module in [np, pd, sklearn]:
    print(module.__name__, module.__version__)
print('Python:', sys.version)
