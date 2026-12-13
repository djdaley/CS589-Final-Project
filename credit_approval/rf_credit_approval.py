import pandas as pd
from random_forest import RandomForest, eval_forest
import matplotlib.pyplot as plt

dataset = pd.read_csv('datasets/credit_approval.csv')
ntree_arr = [1, 5, 10, 20, 30, 40, 50]
res = eval_forest(dataset, 'Credit Approval', ntree_arr=ntree_arr)

metrics = [
    ('accuracy', 'Accuracy'),
    ('precision', 'Precision'),
    ('recall', 'Recall'),
    ('f1', 'F1-Score'),
]

for col, label in metrics:
    plt.figure(figsize=(6, 4.5))
    plt.plot(ntree_arr, res[col], marker='o')
    plt.title(f'Credit Approval Dataset: {label} vs ntree')
    plt.xlabel('Number of trees (ntree)')
    plt.ylabel(label)
    plt.xticks(ntree_arr)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()
    plt.savefig(f'credit_{col}_vs_ntree.png', dpi=300)
    plt.close()