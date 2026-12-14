import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import cross_validate

class KNN:
    def __init__(self, k):
        self.k = k

    def fit(self, features, classes):
        features = features.reset_index(drop=True)
        # self.feature_min = features.min().to_numpy()
        # self.feature_max = features.max().to_numpy()
        # self.feature_range = self.feature_max - self.feature_min
        self.X = features.to_numpy(dtype=float)
        self.Y = classes.reset_index(drop=True)
        self.classes = set(classes)
        return self

    def __predict_one__(self, x):
        x = np.asarray(x, dtype=float)
        # Normalize x
        # x = (x - self.feature_min) / self.feature_range

        distances = np.linalg.norm(self.X - x, axis=1)
        distances_df = pd.DataFrame({'Distance' : distances}).sort_values('Distance')
        counts = {x : 0 for x in self.classes}
        for i in distances_df.index[:self.k]:
            class_i = self.Y[i]
            counts[class_i] += 1
            if counts[class_i] > self.k/2:
                return class_i
        # tie or 'winning' class isn't majority (>2 classes)
        max_votes = 0
        for c, v in enumerate(counts):
            if v > max_votes:
                return_class = c

        return return_class

    def predict(self, X):
        return X.apply(self.__predict_one__, axis=1)

    def clone(self):
        return KNN(self.k)

def eval_knn(data, data_title, k_arr, cross_val_k):
    res = []
    for k in k_arr:
        res_k = cross_validate(data, KNN(k), k=cross_val_k, aggregate=False)
        res_k['K'] = k # type: ignore
        res.append(res_k)
    res = pd.DataFrame(res)

    plt.errorbar(x=res['K'], 
                y=res['accuracy_mean'], 
                yerr=res['accuracy_std'],
                fmt='-o',         # Line style '-' and marker 'o'
                color='black',     # Color of the line and markers
                ecolor='black',     # Color of the error bars
                elinewidth=1.5,   # Thickness of the error bars
                capsize=3,        # Length of the error bar caps
                
        )
    
    plt.title('KNN Accuracy over Testing Data')
    plt.xlabel('Value of k')
    plt.ylabel('Performance')
    plt.show()
    
    plt.errorbar(x=res['K'], 
                y=res['f1_mean'], 
                yerr=res['f1_std'],
                fmt='-o',         # Line style '-' and marker 'o'
                color='black',     # Color of the line and markers
                ecolor='black',     # Color of the error bars
                elinewidth=1.5,   # Thickness of the error bars
                capsize=3,        # Length of the error bar caps
                
        )
    plt.title('KNN F1 over Testing Data')
    plt.xlabel('Value of k')
    plt.ylabel('Performance')
    plt.show()