import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn.datasets
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics

df = pd.read_csv(r"C:\Users\ichan\OneDrive\Desktop\image_RGB_averages.csv")

correlation = df.corr()
plt.figure(figsize=(10,10))
sns.heatmap(correlation, cbar = True, square=True, fmt = '.4f', annot=True, annot_kws={'size':8}, cmap='Blues' )
plt.show()