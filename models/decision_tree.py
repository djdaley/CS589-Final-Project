import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.utils import shuffle
from utils import plot, cross_validate

class Decision_Tree:
    class Decision_Node():
        def __init__(self, feature, threshold=None):
            self.feature = feature
            self.threshold = threshold
    # self.feature_set: list
    # self.data: df

    # self.feature: str
    # self.leaves = {}
    # or # 
    # self.decision: str

    def __init__(self, selection_method='information gain', majority_threshold=1.0, minimum_size_for_split=2, p=1.0):
        self.selection_method = selection_method
        if selection_method == 'information gain':
            self.selection_func = self.__entropy__
        elif selection_method == 'gini':
            self.selection_func = self.__gini__
        else:
            raise ValueError(f'Unrecognized selection method: {selection_method}')
        
        self.majority_threshold = majority_threshold
        self.min_size_for_split = minimum_size_for_split
        self.p = p
        self.node = None

    def __prob_arr__(self, classes): # Arr w/ prob of each class
        return classes.value_counts(normalize=True).to_numpy()

    def __entropy__(self, classes): # Returns entropy of a set
        prob_arr = self.__prob_arr__(classes)
        return ((-1) * prob_arr * np.log2(prob_arr)).sum()

    def __gini__(self, classes):
        return 1 - (self.__prob_arr__(classes) ** 2).sum()
    
    # def __feature_entropy__(self, feature): # Returns weighted avg of subsets for given feature
    #     subsets = [self.data[self.data[feature] == f] for f in set(self.data[feature])] # list of dfs, subset by each feature
    #     entropy_arr = np.array(self.__entropy__(s['class'] for s in subsets))
    #     weights = np.array(len(s) for s in subsets) / len(self.data)
    #     return (entropy_arr/weights).sum()

    # def __info_gain__(self): # Select feature by info gain
    #     # init_entropy = self.__set_entropy__(data['class']) # not necessary
    #     entropy_arr = np.array(self.__feature_entropy__(feat) for feat in self.feature_set)
    #     return self.feature_set[np.argmin(entropy_arr)]

    def __feature_criteria__(self, node): # Calculate weighted avg criteria metric (Entropy or Gini) for given feature
        if node.threshold is not None:
            subsets = [self.data[self.data[node.feature] <= node.threshold], self.data[self.data[node.feature] > node.threshold]]
        else:
            subsets = [self.data[self.data[node.feature] == f] for f in set(self.data[node.feature])] # list of dfs, subset by each feature
        criteria_arr = np.array([self.selection_func(s['class']) for s in subsets])
        weights = np.array([len(s) for s in subsets]) / len(self.data)
        return (criteria_arr * weights).sum()

    def __select_feature__(self): # Select feature on which to split, returns Decision_Node
        # Array of feature criteria metric
        # feature_criteria_arr = np.array(self.selection_func(feat) for feat in self.feature_set)
        feature_criteria_arr = []
        feature_options_arr = []
        for feat in self.feature_set:
            if is_numeric_dtype(self.data[feat]):
                sorted_col = self.data[feat].sort_values().drop_duplicates().reset_index(drop=True)
                for i in range(len(sorted_col)-1):
                    med = (sorted_col[i] + sorted_col[i+1])/2
                    node = self.Decision_Node(feat, med)
                    left = self.data[feat] <= med
                    right = self.data[feat] > med
                    if not left.any() or not right.any():
                        continue
                    feature_criteria_arr.append(self.__feature_criteria__((node)))
                    feature_options_arr.append(node)
            else:
                if self.data[feat].nunique() > 1:
                    node = self.Decision_Node(feat)
                    feature_criteria_arr.append(self.__feature_criteria__(node))
                    feature_options_arr.append(node)
        # Select feature with lowest criteria (gini or entropy)
        if not feature_options_arr:
            return None
        return feature_options_arr[np.argmin(feature_criteria_arr)]
        

    def __plurality_class__(self): # Returns plurality class & its proportion of the dataset
        class_set, counts = np.unique(np.array(self.data['class']), return_counts=True)
        # print('DATA: ', (self.data))
        # print('classes: ', class_set)
        # print('counts: ', counts)
        # print('Deciding based on plurality: ', self.data)
        i = np.argmax(counts)
        return str(class_set[i]), counts[i] / len(self.data)

    # Private (internal) fit method. True constructor
    def __fit__(self, data): # Returns node or leaf
        # print('DATA: ', data.head())
        self.data = data
        if self.data.empty:
            raise ValueError('Cannot fit a decision-tree node with no rows.')
        features = list(data.columns[:-1])

        self.feature_set = shuffle(features)[0:int(len(features)**self.p)] # type: ignore

        cl, prop = self.__plurality_class__()
        # print('cl: ', cl)
        # print('prop: ', prop)
        # # Stopping criteria
        if len(data.columns) == 1 or (prop >= self.majority_threshold) or (len(self.data) < self.min_size_for_split): # no more features to test OR maj threshold reached OR min split size reached
            self.decision = cl
            return self

        # # Select feature to split on
        self.node = self.__select_feature__()
        if self.node is None:
            self.decision = cl
            return self
        
        # # Grow tree, splitting on feature
        self.__grow__()
        return self

    # grow tree, given Decision_Node
    def __grow__(self):
        if self.node is None:
            raise RuntimeError('Cannot grow a decision tree before selecting a split.')

        self.decision = None
        self.leaves = {}
        # Create a leaf for each value
        if self.node.threshold is not None: # Numeric
            self.leaves['lt'] = self.clone().__fit__(self.data[self.data[self.node.feature] <= self.node.threshold])
            self.leaves['gt'] = self.clone().__fit__(self.data[self.data[self.node.feature] > self.node.threshold])
        else: # Categorical
            for val in set(self.data[self.node.feature]):
                # For each leaf, fit with the subset of data within that leaf, and remove that column
                self.leaves[val] = self.clone().__fit__(self.data[self.data[self.node.feature] == val].drop(columns=[self.node.feature]))
        return self

    def clone(self):
        return Decision_Tree(
            selection_method=self.selection_method,
            majority_threshold=self.majority_threshold,
            minimum_size_for_split=self.min_size_for_split,
            p=self.p,
        )
    
    def __decide__(self, decision): # may not need to be a func
        self.decision = decision

    # Public fit method (aligns with scikit-learn API)
    def fit(self, features, classes):
        data = pd.DataFrame(features)
        # print(classes)
        data['class'] = classes
        # print(data.head())
        return self.__fit__(data)

    def __predict_one__(self, x):
        leaf = None
        ret = None
        if self.decision is not None:
            ret = self.decision
        elif self.node is None: # No prediction
            ret = self.__plurality_class__()[0]
        elif self.node.threshold is not None: # numeric
            leaf = self.leaves['lt'] if x[self.node.feature] <= self.node.threshold else self.leaves['gt']
        elif x[self.node.feature] in self.leaves: # categorical
            leaf = self.leaves[x[self.node.feature]]
        if leaf is not None:
            return leaf.__predict_one__(x)
        return np.float16(self.__plurality_class__()[0] if ret is None else ret)

    def predict(self, X):
        try:
            self.feature_set # could try any attribute that should is instantiated within private fit method
        except:
            raise ValueError('Predict cannot be used because the tree has not been fit')

        return X.apply(self.__predict_one__, axis=1).to_numpy()

        # Verbose implementation
        predict_arr = []
        for i in range(len(X)):
            res = self.__predict_one__(X.iloc[i,:])
            # print('res: ', res)
            predict_arr.append(res)
        # print(predict_arr)

        return np.array(predict_arr)

# # # Evaluate values of minimum_size_for_split on tree
def eval_tree(data, data_title, min_split_size_arr, p=0.5, k=10):
    res = []
    for min_split_size in min_split_size_arr:
        print(data.iloc[:,-1].dtype)
        res.append(cross_validate(data, Decision_Tree(minimum_size_for_split=min_split_size, p=p), k=k, norm=False))
    res = pd.DataFrame(res, columns=['accuracy', 'precision', 'recall', 'f1'])
    plot(min_split_size_arr, res, f'Performance Metrics for Values of min_size_split, {data_title}')
    