# TextureLab

Can texture classification work without training a neural network?

I developed this project to study how mathematical image descriptors can be combined with classical machine learning. All experiments run on CPU.

## Scientific reference

[Aydam et al., Hybrid PCA-LBP and Wavelet Scattering Framework for Texture Classification in Color Images, Journal of Imaging, 2026](https://doi.org/10.3390/jimaging12080372).

The paper combines local binary patterns (LBP), wavelet scattering, PCA and XGBoost. This project adapts the method by extracting scattering coefficients directly from RGB images rather than from LBP-transformed channels. It then studies generalization to unseen scales, image degradation and limited training data.

## Data

| Dataset | Images | Classes | Evaluation |
|---|---:|---:|---|
| [KTH-TIPS](https://www.csc.kth.se/cvap/databases/kth-tips/) | 810 | 10 | Two unseen scales |
| [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) | 5,640 | 47 | Official split 1 |

KTH-TIPS contains materials photographed at different scales and lighting conditions. DTD contains more diverse textures from natural images. The KTH-TIPS split tests new scales of the same materials, not new physical specimens.

## Method

Each image is resized to 64 × 64 pixels and converted into a vector of features.

- **Pixels:** downsampled grayscale intensities (baseline).
- **LBP:** compares a pixel with its neighbors to describe local patterns. Uniform codes are summarized by normalized histograms.
- **Gabor:** measures the response of oriented filters at different spatial frequencies.
- **Wavelet scattering:** extracts multiscale features using fixed wavelets, without learning convolutional filters.

The first two orders of the scattering transform are

$$
S_1I=|I*\psi_{\lambda_1}|*\phi_J
$$

$$
S_2I=\big||I*\psi_{\lambda_1}|*\psi_{\lambda_2}\big|*\phi_J
$$

Here $\psi_{\lambda}$ is a wavelet, $\phi_J$ is a low-pass filter and $*$ denotes convolution. The modulus and averaging provide tolerance to small translations.

Features are concatenated, standardized and optionally reduced by PCA (95% of variance retained). Logistic regression, SVM, random forest and XGBoost are compared. Preprocessing is fitted on training data only.

## Results

<!-- RESULTS_START -->

The best configuration is selected on the validation set and evaluated on the held-out test set.

| Dataset | Best model | Test accuracy | Macro F1 |
|---|---|---:|---:|
| KTH-TIPS | Scattering + XGBoost | 83.89% | 0.843 |
| DTD | Feature fusion + random forest | 32.39% | 0.308 |

### Robustness and limited data

![KTH-TIPS robustness to image degradation](results/kth/robustness.png)

![DTD accuracy versus training examples per class](results/dtd/learning.png)

| Experiment | KTH-TIPS | DTD |
|---|---:|---:|
| LBP + scattering vs. best individual descriptor (SVM, validation macro F1) | -1.2 pp | +2.8 pp |
| Adding PCA to LBP + scattering (XGBoost, validation macro F1) | -3.4 pp | +1.1 pp |
| Best mean test accuracy with 5 images per class | 61.1% (Scattering + SVM) | 17.1% (LBP + scattering + SVM) |

Scattering is effective on controlled textures, while feature fusion is more useful on DTD. Adding PCA does not consistently improve performance. Robustness also depends on the dataset: the smallest average accuracy drop under the strongest corruptions is 30.8 points for LBP + scattering + PCA on KTH-TIPS, and 15.1 points for LBP on DTD.

The paper reports approximately 98% average accuracy under a different protocol. Our results are not directly comparable.

| Dataset | Validation | Confusion matrix | Robustness | Learning curve | Raw results |
|---|---|---|---|---|---|
| KTH-TIPS | [Plot](results/kth/validation.png) | [Plot](results/kth/confusion.png) | [Plot](results/kth/robustness.png) | [Plot](results/kth/learning.png) | [CSV](results/kth/) |
| DTD | [Plot](results/dtd/validation.png) | [Plot](results/dtd/confusion.png) | [Plot](results/dtd/robustness.png) | [Plot](results/dtd/learning.png) | [CSV](results/dtd/) |

<!-- RESULTS_END -->

## Notebooks

| Notebook | Source | KTH-TIPS (executed) | DTD (executed) |
|---|---|---|---|
| Exploratory data analysis | [EDA](01_EDA.ipynb) | [View](results/kth/notebooks/01_EDA.ipynb) | [View](results/dtd/notebooks/01_EDA.ipynb) |
| Training and evaluation | [Experiments](02_Experiments.ipynb) | [View](results/kth/notebooks/02_Experiments.ipynb) | [View](results/dtd/notebooks/02_Experiments.ipynb) |

## Reproduce

Python 3.11, CPU only.

```bash
pip install -r requirements.txt
python download_data.py kth
python download_data.py dtd
jupyter notebook
```

Open the EDA and experiment notebooks in order. Set `NAME` to `kth` or `dtd`, or use the `TEXTURELAB_DATASET` environment variable. The [GitHub Actions benchmark](../../actions) runs the full pipeline and publishes the measured outputs.
