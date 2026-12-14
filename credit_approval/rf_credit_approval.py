import pandas as pd
from random_forest import RandomForest, eval_forest
from utils import cross_validate
import matplotlib.pyplot as plt

def test_configs(dataset):
    configs = [
        {'ntree': 5, 'minimum_size_for_split': 2, 'p': 0.5, 'selection_method': 'information gain'},
        {'ntree': 10, 'minimum_size_for_split': 2, 'p': 0.5, 'selection_method': 'information gain'},
        {'ntree': 20, 'minimum_size_for_split': 2, 'p': 0.5, 'selection_method': 'information gain'},
        {'ntree': 20, 'minimum_size_for_split': 10, 'p': 0.5, 'selection_method': 'information gain'},
        {'ntree': 30, 'minimum_size_for_split': 10, 'p': 0.5, 'selection_method': 'information gain'},
        {'ntree': 30, 'minimum_size_for_split': 10, 'p': 0.5, 'selection_method': 'gini'},
    ]

    results = []
    for index, config in configs:
        print(f"[{index}/{len(configs)}] Running {config}...", flush=True)
        accuracy, precision, recall, f1 = cross_validate(dataset, model=RandomForest(**config), k=10, norm=False)
        results.append({**config, 'accuracy': round(accuracy, 4), 'f1': round(f1, 4)})

    rf_table = pd.DataFrame(results)
    print(rf_table.to_string(index=False))
    return rf_table

def generate_graphs(dataset, dataset_name):
    ntree_arr = [1, 5, 10, 20, 30, 40, 50]
    res = eval_forest(dataset, dataset_name, ntree_arr=ntree_arr)
    prefix = dataset_name.lower().replace(' ', '_')

    metrics = [
        ('accuracy', 'Accuracy'),
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('f1', 'F1-Score'),
    ]

    for col, label in metrics:
        plt.figure(figsize=(6, 4.5))
        plt.plot(ntree_arr, res[col], marker='o')
        plt.title(f'{dataset_name} Dataset: {label} vs ntree')
        plt.xlabel('Number of trees (ntree)')
        plt.ylabel(label)
        plt.xticks(ntree_arr)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(f'{prefix}_{col}_vs_ntree.png', dpi=300)
        plt.close()