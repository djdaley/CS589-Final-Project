import pandas as pd
from neural_network import Neural_Network, cost_graph
from utils import cross_validate
import matplotlib.pyplot as plt

def preprocess(dataset):
    cat_cols = dataset.iloc[:, :-1].select_dtypes(exclude='number').columns.tolist()
    X_num = pd.get_dummies(dataset.iloc[:, :-1], columns=cat_cols, dtype=float)
    return pd.concat([X_num, dataset[['label']]], axis=1)

def test_configs(dataset):
    dataset = preprocess(dataset)

    n_inputs = dataset.shape[1] - 1
    print(f'Encoded features: {n_inputs}')

    nn_configs = [
        {'hidden': [8], 'lamb': 0.0, 'alpha': 0.5, 'eps': 1e-4},
        {'hidden': [8], 'lamb': 0.01, 'alpha': 0.5, 'eps': 1e-4},
        {'hidden': [16], 'lamb': 0.0, 'alpha': 0.5, 'eps': 1e-4},
        {'hidden': [16], 'lamb': 0.01, 'alpha': 0.5, 'eps': 1e-4},
        {'hidden': [16], 'lamb': 0.1, 'alpha': 0.5, 'eps': 1e-4},
        {'hidden': [16, 8], 'lamb': 0.1, 'alpha': 0.5, 'eps': 1e-4},
    ]

    results = []
    for index, config in enumerate(nn_configs, 1):
        layers = [n_inputs] + config['hidden'] + [1]
        print(f"[{index}/{len(nn_configs)}] Running layers={layers}, lamb={config['lamb']}...", flush=True)

        accuracy, precision, recall, f1 = cross_validate(dataset, model=Neural_Network(
            layers=layers,
            alpha=config['alpha'],
            lamb=config['lamb'],
            eps=config['eps'],
            batch_size=64,
        ), k=10, norm=True)

        results.append({
            'hidden_layers': str(config['hidden']),
            'lamb': config['lamb'],
            'alpha': config['alpha'],
            'accuracy': round(accuracy, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1': round(f1, 4),
        })

    nn_table = pd.DataFrame(results)
    print(nn_table.to_string(index=False))
    return nn_table

def generate_graphs(
    dataset,
    dataset_name,
    hidden=(16,),
    lamb=0.10,
    alpha=0.5,
    eps=1e-4,
    batch_size=64,
):
    dataset = preprocess(dataset)
    n_inputs = dataset.shape[1] - 1
    print(f'Encoded features: {n_inputs}')
    prefix = dataset_name.lower().replace(' ', '_')

    plt.figure(figsize=(6, 4.5))
    cost_graph(dataset, model=Neural_Network(
        layers=[n_inputs, *hidden, 1],
        alpha=alpha,
        lamb=lamb,
        eps=eps,
        batch_size=batch_size,
    ), test_size=0.2, norm=True)
    plt.title(f'{dataset_name} Dataset: Cost vs. Training Examples Shown')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'{prefix}_nn_cost_curve.png', dpi=300)
    plt.close()