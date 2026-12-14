from models.decision_tree import Decision_Tree
from utils import bootstrap, cross_validate, plot
import numpy as np
import pandas as pd

class RandomForest:
    def __init__(self, ntree, selection_method='information gain', minimum_size_for_split=2, p=0.5):
        self.ntree = ntree
        self.selection_method = selection_method
        self.minimum_size_for_split = minimum_size_for_split
        self.p = p
        self.trees = [Decision_Tree(selection_method=selection_method, minimum_size_for_split=minimum_size_for_split, p=p) for i in range(ntree)] # type: ignore

        # self.selection_method = selection_method
        # self.majority_threshold = majority_threshold
        # self.p = p

    def clone(self): # Return new (unfit) forest with same parameters
        return RandomForest(self.ntree, self.selection_method, self.minimum_size_for_split, self.p)

    def fit(self, features, classes):
        for tree in self.trees:
            f, c = bootstrap(features, classes, len(features))
            tree.fit(f, c)
        return self

    def __predict_one__(self, x): # Similar to plurality class method of decision_tree
        # print('x:', x)
        classes, vote_counts = np.unique(np.array([t.__predict_one__(x) for t in self.trees]), return_counts=True)
        return np.float16(classes[np.argmax(vote_counts)])

    def predict(self, X):
        # print('X: ', X)
        return X.apply(self.__predict_one__, axis=1).to_numpy()


# # Evaluate values of ntree on forest
def eval_forest(data, data_title, ntree_arr=[1, 5, 10, 20, 30, 40, 50], min_split_size=14, p=0.5, k=10):
    res = []
    for n in ntree_arr:
        print(f'Running ntree={n}...')
        res.append(cross_validate(data, model=RandomForest(
            ntree=n, selection_method=selection_method,
            minimum_size_for_split=minimum_size_for_split,
            p=p,
        ), k=10, norm=False))
    res = pd.DataFrame(res, columns=['accuracy', 'precision', 'recall', 'f1'])

    plot(ntree_arr, res, f'Performance Metrics for Values of Ntree, {data_title}')

    return res