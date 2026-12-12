import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils import shuffle

from utils import normalize

def sigmoid(x):
    return 1 / (1+np.exp(-x))

class Neural_Network():
    def __init__(self, layers, alpha=1, lamb=0.0, eps=0.001, batch_size=64, weights=None): 
        # Layers: List/array of number of neurons in each layer
        assert len(layers) >= 2, 'Must have at least two layers (input & output)'
        # layers = [input_neurons] + (hidden_layers if hidden_layers else []) + [output_neurons]
        self.weights = [np.random.uniform(-1, 1, (layers[i+1], layers[i]+1)) for i in range(len(layers)-1)] if weights is None else weights
        self.layers=layers
        self.alpha = alpha
        self.lamb = lamb
        self.eps = eps
        self.batch_size = batch_size
        # self.input_neurons = input_neurons
        # self.output_neurons = output_neurons

    # Assumes weights were random
    def clone(self):
        return Neural_Network(self.layers, self.alpha, self.lamb, self.eps, self.batch_size)
        
    def forward_pass(self, x, debug=False):
        activations = [x]
        for i, W in enumerate(self.weights):
            if debug:
                a = np.insert(activations[i], 0, 1)
                # print('W: ', W)
                # print('a: ', a)
                z = W @ a
                print(f'a{i+1}: {np.round(a, 5)}')
                print()
                print(f'z{i+2}: {np.round(z, 5)}')
                activations.append(sigmoid(z))
            else:
                activations.append(sigmoid(W @ np.insert(activations[i], 0, 1)))
        if debug:
            print(f'a{len(activations)}: {np.round(activations[-1], 5)}\n')
            print(f'f(x): {np.round(activations[-1], 5)}')
        return activations # Returns activations of all neurons in each layer (not including bias neurons)

    def remove_bias(self, W):
        return W[:,1:] if len(W.shape) > 1 else W[1:]

    def zero_bias(self, W):
        W_no_bias = self.remove_bias(W)
        # print('W: ', W)
        # print('no bias: ', W_no_bias)
        r = np.insert(W_no_bias, 0, [0]*len(W), axis=1) if len(W.shape) > 1 else np.insert(W_no_bias, 0, 0)
        # print(r)
        return r
    
    def backprop(self, x, y, debug=False):
        activations = self.forward_pass(x)
        # output_blame = self.J(output, y)
        deltas = [np.zeros(len(act) if isinstance(act, np.ndarray) else 1) for act in activations] # Deltas[0] will remain 0, as input layer has no blame
        deltas[-1] = activations[-1] - y
        # Bias "neurons" don't have blame: remove from weights
        for i in range(1, len(self.weights)+1):
            W = self.weights[-i]
            W_no_bias = self.remove_bias(W)
        
            b = np.transpose(W_no_bias) @ deltas[-i] if isinstance(deltas[-i], np.ndarray) else W_no_bias * deltas[-i]
            # b = (W_no_bias @ np.array(deltas[-i]))
            # print('i: ', i)
            # print('b: ', b)
            # print(activations[-i])
            # print(b.shape, activations[-i-1].shape)
            assert b.shape == activations[-i-1].shape if isinstance(activations[-i-1], np.ndarray) else len(b) == 1
            deltas[-i-1] = b * activations[-i-1] * (1-activations[-i-1])
            if debug:
                print(f'delta{len(deltas)+1-i}: {np.round(deltas[-i], 5)}')
            # print(b.shape)
            # print(deltas[-i-1].shape)
            assert b.shape == deltas[-i-1].shape

        gradients = [np.transpose(np.outer(np.insert(activations[i], 0, 1), deltas[i+1])) for i in range(len(self.weights))] 
        # print('gradients: ', gradients)     
        # print('weights: ', self.weights)  
        for i in range(len(gradients)):
            assert gradients[i].shape == self.weights[i].shape

        return gradients

    def batch(self, X_in: np.ndarray, Y_in: np.ndarray, n=5): # Return a list of [X, Y] tuples
        X, Y = shuffle(X_in, Y_in) # type: ignore
        X, Y = np.array(X), np.array(Y)
        assert len(X) == len(Y)
  
        batch_size = int(len(X) / n) if self.batch_size is None else self.batch_size

        n = int(len(X) / batch_size) # Round size down. Leftover is added to the last batch
        batches = []
        for i in range(n):
            min_index = i*batch_size
            max_index = len(X) if i==n-1 else (i+1)*batch_size
            batches.append((X[min_index:max_index,:], Y[min_index:max_index]))
        return batches
        
    
    def fit(self, X, Y, X_test=None, Y_test=None):
        iter_X = X.to_numpy() if isinstance(X, pd.DataFrame) else X
        cost_arr = [] if X_test is not None and Y_test is not None else None
        improvement = np.inf
        prev_cost = np.inf
        patience = 0
        while patience <= 0:
            batches = self.batch(iter_X, Y)
            for X_batch, Y_batch in batches:
                # Begin with regularization term
                gradients = [self.lamb*self.zero_bias(self.weights[i]) for i in range(len(self.weights))]
                for x, y in zip(X_batch, Y_batch):
                    gradients = [gradients[i] + g for i, g in enumerate(self.backprop(x, y))]
                gradients = [g / len(X_batch) for g in gradients]
                self.weights = [self.weights[i] - self.alpha * gradients[i] for i in range(len(self.weights))]
                if cost_arr is not None:
                    cost_arr.append(self.cost(self.predict(X_test), Y_test))
            cost = self.cost(self.predict(X), Y)
            improvement = prev_cost - cost
            prev_cost = cost
            patience = 0 if improvement >= self.eps else patience+1
            if improvement > 0: best = self.weights # Not exactly right if patience > 0, "improvement" should be against best, not last
        self.weights = best
        return self if X_test is None else np.array(cost_arr)
                    
    def fit_many(self, X, Y, m=100):
        for i in range(m):
            self.fit(X, Y)
        return self

    def predict_one(self, x):
        return self.forward_pass(x)[-1][0]

    def predict(self, X):
        return np.array([self.predict_one(x) for x in (X.to_numpy() if isinstance(X, pd.DataFrame) else X)])

    def J(self, pred, y):
        return np.sum(-y * np.log(pred) - (1-y)*np.log(1-pred))

    def cost(self, Pred, Y):
        # return np.mean([self.J(pred, y) for pred, y in zip(Pred, Y)]), [(self.remove_bias(W)**2).sum() for W in self.weights], 'weights', np.sum([(self.remove_bias(W)**2).sum() for W in self.weights])
        return np.mean([self.J(pred, y) for pred, y in zip(Pred, Y)]) + self.lamb/(2*len(Y)) * np.sum([(self.remove_bias(W)**2).sum().sum() for W in self.weights])

    # UNFINISHED
    # def estimate_grad(self, x, y, eps=.01):
    #     grad = [W.copy() for W in self.weights]
    #     for l, W in enumerate(self.weights):
    #         for i in range(len(W)):
    #             for j in range(len(W[0])):
    #                 W[i, j] = W[i, j] + eps
    #                 low = self.J(self.predict_one(x), y)
    #                 W[i, j] = W[i, j] - 2*eps
    #                 high = self.J(self.predict_one(x), y)
    #                 W[i, j] = W[i, j] + eps # return to prev
    #                 grad[l][i, j] = (high-low)/(2*eps)
    #     return grad

'''
Used in HW4.ipynb.
Only works for ANN.
'''
def cost_graph(df, model, test_size=0.2, norm=True):
    df = pd.DataFrame(shuffle(df))
    test_size_n = int(len(df)*test_size)
    train = df.iloc[:-test_size_n,:]
    test = df.iloc[-test_size_n:,:]
    if norm:
        train, test = normalize(train, test)
    # train_batches = model.batch(np.array(train.iloc[:,:-1]), np.array(train.iloc[:,-1]))
    # for batch in train_batches:

    # Only
    cost_arr = model.fit(train.iloc[:,:-1], train.iloc[:,-1], test.iloc[:,:-1], test.iloc[:,-1])
    x = 5 + np.arange(len(cost_arr)) * model.batch_size

    plt.plot(x, cost_arr)
    plt.xlabel('Training Examples Seen')
    plt.ylabel('Cost')


def backprop_example(net, X, Y):
    # y_pred = []
    Y_pred = []
    for i in range(len(X)):
        print(f'\nProcessing training instance {i+1}\nForward propogating the input {X[i]}')
        y_pred = net.forward_pass(X[i], debug=True)[-1]
        print(f'Predicted output for instance {i+1}: {np.round(y_pred, 5)}')
        print(f'Expected output for instance {i+1}: {Y[i]}')
        Y_pred.append(y_pred)
        print(f'Cost, J, associated with instance {i+1}: {round(net.J(Y_pred[i], Y[i]), 3)}')
    print('Regularization cost should be 0.53901')
    print(f'Final, (regularized) cost, J, based on the complete training set: {np.round(net.cost(Y_pred, Y), 5)}')

    print()

    print('Running backpropogation')
    # Gradients = [W.copy() for W in net.weights]
    Gradients = []
    for i in range(len(X)):
        print(f'Computing gradients based on training instance {i+1}')
        g = net.backprop(X[i], Y[i], debug=True)
        if i == 0:
            Gradients = g
        else:
            Gradients = [Gradients[j] + g[j] for j in range(len(Gradients))]
        for j in range(len(g)):
            print(f'\nGradients of Theta{len(g)-j} on training instance {i+1}:\n{np.round(g[-1-j], 5)}')
    Gradients = [Gradients[i] / len(X) for i in range(len(X))]
    print('The entire training set has been processed. Computing the average (regularized) gradients:')
    for i, grad in enumerate(Gradients):
        print(f'\nFinal regularized gradients of Theta{i+1}:\n{np.round(grad, 5)}')


def backprop_example1():
    W = [
        np.array([[0.4, 0.1], [0.3, 0.2]]),
        np.array([[0.7, 0.5, 0.6]])
    ]
    net = Neural_Network([1, 2, 1], alpha=1, lamb=0, weights=W)
    X = np.array([0.13, 0.42])
    Y = np.array([0.9, 0.23])
    backprop_example(net, X, Y)

def backprop_example2():
    W = [
        np.array([[0.42, 0.15, 0.4],
                [0.72, 0.1, 0.54],
                [0.01, 0.19, 0.42],
                [0.3, 0.35, 0.68]]),
        np.array([[0.21, 0.67, 0.14, 0.96, 0.87],
                  [0.87, 0.42, 0.2, 0.32, 0.89],
                  [0.03, 0.56, 0.8, 0.69, 0.09]]),
        np.array([[0.04, 0.87, 0.42, 0.53],
                  [0.17, 0.1, 0.95, 0.69]])
    ]
    net = Neural_Network([2, 4, 3, 2], lamb=0.25, weights=W)
    X = np.array([[0.32, 0.68],
                  [0.83, 0.02]
    ])
    Y = np.array([[0.75, 0.98],
                  [0.75, 0.28]
    ])
    backprop_example(net, X, Y)