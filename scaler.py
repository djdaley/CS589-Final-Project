class Scaler:
    def __init__(self, X):
        '''
        X must be numeric.
        Should only be used in numeric-only models (KNN, ANN).
        Unnecessary for DT/RF, Bayes.
        '''
        self.min = X.min().to_numpy()
        self.max = X.max().to_numpy()
        self.range = self.max - self.min

    def linear_scale(self, X):
        return (X.to_numpy() - self.min) / self.range