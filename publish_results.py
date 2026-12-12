"""Update the concise README results section from measured CSV files."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
readme = root / 'README.md'
start, end = '<!-- RESULTS_START -->', '<!-- RESULTS_END -->'
labels = {'kth': 'KTH-TIPS', 'dtd': 'DTD'}
display_names = {
    'Scattering XGB': 'Scattering + XGBoost',
    'Fusion RF': 'Feature fusion + random forest',
    'Scattering': 'Scattering + SVM',
    'LBP': 'LBP + SVM',
    'LBP + scattering SVM': 'LBP + scattering + SVM',
    'LBP + scattering + PCA': 'LBP + scattering + PCA',
}
def pretty(name):
    return display_names.get(name, name)

parts = [start, '', 'The best configuration is selected on the validation set and evaluated on the held-out test set.', '', '| Dataset | Best model | Test accuracy | Macro F1 |', '|---|---|---:|---:|']
metrics = {}
for name, label in labels.items():
    folder = root / 'results' / name
    val = pd.read_csv(folder/'validation.csv').set_index('model').macro_f1
    test = pd.read_csv(folder/'test.csv').iloc[0]
    robust = pd.read_csv(folder/'robustness.csv')
    learn = pd.read_csv(folder/'learning.csv')
    parts.append(f'| {label} | {pretty(test.model)} | {test.accuracy:.2%} | {test.macro_f1:.3f} |')
    score = robust.groupby(['model','severity']).accuracy.mean().unstack()
    loss = 100*(score[0]-score[3])
    low = learn.groupby(['model','n']).accuracy.mean().unstack()
    best5 = low[5].idxmax()
    metrics[name] = {
        'fusion': 100*(val['LBP + scattering SVM']-max(val['LBP'],val['Scattering'])),
        'pca': 100*(val['LBP + scattering + PCA']-val['LBP + scattering']),
        'few': f'{low.loc[best5,5]:.1%} ({pretty(best5)})',
        'robust': f'{loss.min():.1f} points for {loss.idxmin()}',
    }
k, d = metrics['kth'], metrics['dtd']
parts += [
    '', '### Robustness and limited data', '',
    '![KTH-TIPS robustness to image degradation](results/kth/robustness.png)', '',
    '![DTD accuracy versus training examples per class](results/dtd/learning.png)', '',
    '| Experiment | KTH-TIPS | DTD |', '|---|---:|---:|',
    f"| LBP + scattering vs. best individual descriptor (SVM, validation macro F1) | {k['fusion']:+.1f} pp | {d['fusion']:+.1f} pp |",
    f"| Adding PCA to LBP + scattering (XGBoost, validation macro F1) | {k['pca']:+.1f} pp | {d['pca']:+.1f} pp |",
    f"| Best mean test accuracy with 5 images per class | {k['few']} | {d['few']} |",
    '',
]
fusion = 'helps' if k['fusion'] > 0 else 'does not help'
fusion_d = 'helps' if d['fusion'] > 0 else 'does not help'
pca = 'helps' if k['pca'] > 0 else 'does not help'
pca_d = 'helps' if d['pca'] > 0 else 'does not help'
parts += [
    f"Fusion {fusion} on KTH-TIPS and {fusion_d} on DTD in the matched SVM comparison. PCA {pca} on KTH-TIPS and {pca_d} on DTD in the matched XGBoost comparison. The smallest average accuracy drop under the strongest corruptions is {k['robust']} on KTH-TIPS, and {d['robust']} on DTD.",
    '', 'The paper reports approximately 98% average accuracy under a different protocol. Our results are not directly comparable.', '',
    '| Dataset | Validation | Confusion matrix | Robustness | Learning curve | Raw results |',
    '|---|---|---|---|---|---|'
]
for name,label in labels.items():
    parts.append(f'| {label} | [Plot](results/{name}/validation.png) | [Plot](results/{name}/confusion.png) | [Plot](results/{name}/robustness.png) | [Plot](results/{name}/learning.png) | [CSV](results/{name}/) |')
parts += ['', end]
original = readme.read_text(encoding='utf-8')
readme.write_text(original.split(start)[0] + '\n'.join(parts) + original.split(end,1)[1], encoding='utf-8')
