import random
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from scaler import Scaler
import matplotlib.pyplot as plt

def bootstrap(features, classes, n):
    if len(features) != len(classes):
        raise ValueError('features and classes must be same length.')
    indexes = [random.randint(0, len(features)-1) for i in range(n)]
    return features.iloc[indexes, :], np.array(classes)[indexes]

def stratified_folds(df, k):
    df = pd.DataFrame(shuffle(df))
    dfs_by_class = [df[df.iloc[:,-1] == c] for c in set(df.iloc[:,-1])]
    dfs_output = []
    for i in range(k):
        min = i/k
        max = (i+1)/k
        dfs_output.append(pd.concat([df.iloc[int(len(df)*min):int(len(df)*max),:] for df in dfs_by_class]))

    return dfs_output

def normalize(train, test):
    scaler = Scaler(train)
    return pd.DataFrame(scaler.linear_scale(train)), pd.DataFrame(scaler.linear_scale(test))


# model must have a clone method (create new model with same hyperparameters)
# Parameters changed from HW3 implementation to take X, Y arrays rather than a df
def cross_validate(df, model, k=5, norm=True, aggregate=True):
    folds = stratified_folds(df, k)
    actual = []
    pred = []
    results = []
    for i in range(k):
        train = pd.concat(folds[j] for j in range(k) if j!=i).reset_index(drop=True)
        test = folds[i].reset_index(drop=True)

        if norm:
            train, test = normalize(train, test)

        model_i = model.clone().fit(train.iloc[:,:-1], train.iloc[:,-1])

        pred_i = model_i.predict(test.iloc[:,:-1])
        actual_i = test.iloc[:,-1]

        if aggregate:
            pred.append(pred_i)
            actual.append(actual_i)
            
        else:
            # Label is 0, 1
            TP = ((actual_i == 1) & (pred_i >= 0.5)).sum()
            FN = ((actual_i == 1) & (pred_i < 0.5)).sum()
            FP = ((actual_i == 0) & (pred_i >= 0.5)).sum()
            TN = ((actual_i == 0) & (pred_i < 0.5)).sum()

            AP = (actual_i == 1).sum()
            AN = (actual_i == 0).sum()

            # TPR = TP/AP
            # FNR = FN/AP
            # TNR = TN/AN
            # FPR = FP/AN

            # Return accuracy, precision, recall, and F1
            accuracy = (TP + TN) / (AP + AN)
            precision = TP/(TP + FP)
            recall = TP/AP
            f1 = 2*precision*recall/(precision + recall)
            results.append({
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            })

    if not aggregate:
        results = pd.DataFrame(results)
        # return results
        return {
            'accuracy_mean': results['accuracy'].mean(),
            'accuracy_std': results['accuracy'].std(),
            # 'accuracy_mean': results['accuracy'].mean(),
            # 'accuracy_std': results['accuracy'].std(),
            # 'accuracy_mean': results['accuracy'].mean(),
            # 'accuracy_std': results['accuracy'].std(),
            'f1_mean': results['f1'].mean(),
            'f1_std': results['f1'].std()
        }

    actual = np.concatenate(actual)
    pred = np.concatenate(pred)

    # Label is 0, 1
    TP = ((actual == 1) & (pred >= 0.5)).sum()
    FN = ((actual == 1) & (pred < 0.5)).sum()
    FP = ((actual == 0) & (pred >= 0.5)).sum()
    TN = ((actual == 0) & (pred < 0.5)).sum()

    AP = (actual == 1).sum()
    AN = (actual == 0).sum()

    # TPR = TP/AP
    # FNR = FN/AP
    # TNR = TN/AN
    # FPR = FP/AN

    # Return accuracy, precision, recall, and F1
    accuracy = (TP + TN) / (AP + AN)
    precision = TP/(TP + FP)
    recall = TP/AP
    f1 = 2*precision*recall/(precision + recall)

    return accuracy, precision, recall, f1

# LaTeX tables
def latex_tables(results_df, caption):
    tables = []
    for lamb in sorted(results_df['Lambda'].unique()):
        subset = results_df[results_df['Lambda'] == lamb]

        table = subset.pivot(
            index='Neurons per Layer',
            columns='Hidden Layers',
            values=['Accuracy', 'F1']
        ).swaplevel(axis=1).sort_index(axis=1)

        table = table.sort_index()

        table.index.name = 'Neurons per Layer'
        table.columns.names = ['Hidden Layers', 'Metric']

        latex = table.to_latex(
            float_format='%.4f',
            caption=f'{caption} Results ($\\lambda = {lamb}$)',
            label=f'tab:results_lambda_{str(lamb).replace(".", "")}',
            multicolumn=True,
            multicolumn_format='|c|',
            column_format='|c||cc|cc|',
            bold_rows=False
        )

        # Add horizontal borders
        latex = latex.replace(
            r'\toprule',
            r'\hline'
        ).replace(
            r'\midrule',
            r'\hline'
        ).replace(
            r'\bottomrule',
            r'\hline'
        )

        tables.append(latex)
    return tables



'''
Used in HW3.ipynb.
Plots 4 performance metrics as a function of some hyperparameter.
'''
def plot(x, perf, title):
    # # Graphs
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))

    axs[0, 0].plot(x, perf['accuracy'])
    axs[0, 0].set_title('Accuracy')

    axs[0, 1].plot(x, perf['precision'])
    axs[0, 1].set_title('Precision')

    axs[1, 0].plot(x, perf['recall'])
    axs[1, 0].set_title('Recall')

    axs[1, 1].plot(x, perf['f1'])
    axs[1, 1].set_title('F1')

    fig.suptitle(title, fontsize=16)
    plt.tight_layout() # Adjusts spacing automatically so labels don't overlap

    plt.show()