"""Generate the README results section from measured notebook outputs."""
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
readme = root / 'README.md'
start, end = '<!-- RESULTS_START -->', '<!-- RESULTS_END -->'
parts = [start, '', 'The following scores were measured by the notebook pipeline on CPU. The paper reports 98% average accuracy on its own three datasets and protocol; these scores are not directly comparable.', '', '| Dataset | Selected model | Test accuracy | Macro F1 |', '|---|---|---:|---:|']
details = []
for name, label in [('kth','KTH-TIPS'),('dtd','DTD')]:
    folder = root / 'results' / name
    val = pd.read_csv(folder/'validation.csv')
    test = pd.read_csv(folder/'test.csv').iloc[0]
    robust = pd.read_csv(folder/'robustness.csv')
    learn = pd.read_csv(folder/'learning.csv')
    parts.append(f"| {label} | {test.model} | {test.accuracy:.2%} | {test.macro_f1:.3f} |")
    pca = val.set_index('model').macro_f1
    delta = 100*(pca['LBP + scattering + PCA']-pca['LBP + scattering'])
    fusion = 100*(pca['LBP + scattering SVM']-max(pca['LBP'],pca['Scattering']))
    score = robust.groupby(['model','severity']).accuracy.mean().unstack()
    loss = 100*(score[0]-score[3])
    stable = loss.idxmin()
    low = learn.groupby(['model','n']).accuracy.mean().unstack()
    best5 = low[5].idxmax()
    details.extend(['',f'### {label}', '',
                    f'With the same SVM classifier, fusion changes validation macro F1 by {fusion:+.1f} percentage points relative to the better individual descriptor. Adding PCA to the fused XGBoost pipeline changes it by {delta:+.1f} points.',
                    f'{stable} has the smallest average accuracy drop at maximum corruption severity ({loss[stable]:.1f} points). With five examples per class, {best5} achieves the highest mean test accuracy ({low.loc[best5,5]:.1%}) among the prespecified configurations.',
                    '', f'![Validation benchmark](results/{name}/validation.png)', '',
                    f'![Robustness](results/{name}/robustness.png)', '',
                    f'![Learning curve](results/{name}/learning.png)', '',
                    f'[Confusion matrix](results/{name}/confusion.png) | [Raw metrics](results/{name}/) | [Executed notebooks](results/{name}/notebooks/)', ''])
parts += details + [end]
original = readme.read_text()
before = original.split(start)[0]
after = original.split(end,1)[1]
readme.write_text(before + '\n'.join(parts) + after)
