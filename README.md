# TextureLab

Can fixed mathematical image descriptors classify textures with limited training data? I built this project to connect multiscale signal processing with statistical learning and investigate CPU-only alternatives to deep neural networks.

## Reference

Aydam et al., *Hybrid PCA–LBP and Wavelet Scattering Framework for Texture Classification in Color Images*, Journal of Imaging, 2026. [Paper](https://doi.org/10.3390/jimaging12080372).

This is an independent adaptation of the paper's LBP, scattering, PCA and XGBoost approach, not an exact reproduction. Unlike the paper's scattering of LBP-transformed channels, we apply scattering directly to RGB channels and fuse the descriptors. The extensions are held-out scale evaluation, robustness to image degradation and learning with limited labels.

## Data

| Dataset | Images | Classes | Protocol |
|---|---:|---:|---|
| [KTH-TIPS](https://www.csc.kth.se/cvap/databases/kth-tips/) | 810 | 10 | Hold out two scales for testing and one for validation |
| [DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/) | 5,640 | 47 | Official train, validation and test split 1 |

KTH-TIPS contains repeated views of the same materials. Its split measures generalization to unseen scales, not unseen specimens. DTD contains more diverse natural textures.

## Method

Images are resized to 64 x 64. Four representations are compared: downsampled pixels, local binary patterns, Gabor filter statistics and wavelet scattering.

LBP encodes local intensity comparisons:

$$
\mathrm{LBP}(x_c)=\sum_{p=0}^{P-1}2^p\mathbf{1}_{x_p\ge x_c}.
$$

Scattering uses fixed wavelets and modulus operators:

$$
S_1I=|I*\psi_{\lambda_1}|*\phi_J,\qquad
S_2I=\big||I*\psi_{\lambda_1}|*\psi_{\lambda_2}\big|*\phi_J.
$$

RGB scattering coefficients are spatially averaged and concatenated with normalized LBP histograms. PCA optionally retains 95% of training variance. SVM, logistic regression, random forest and XGBoost are compared. Scaling and PCA are fitted inside each training pipeline.

## Experiments and results

- Validation benchmark and descriptor ablation.
- Held-out test accuracy, macro F1 and confusion matrix.
- Robustness to noise, blur, rotation, brightness and JPEG compression.
- Learning curves with 5, 10, 20 and 40 labels per class over three random seeds.

<!-- RESULTS_START -->

The following scores were measured by the notebook pipeline on CPU. The paper reports 98% average accuracy on its own three datasets and protocol; these scores are not directly comparable.

| Dataset | Selected model | Test accuracy | Macro F1 |
|---|---|---:|---:|
| KTH-TIPS | Scattering XGB | 83.89% | 0.843 |
| DTD | Fusion RF | 32.39% | 0.308 |

### KTH-TIPS

With the same SVM classifier, fusion changes validation macro F1 by -1.2 percentage points relative to the better individual descriptor. Adding PCA to the fused XGBoost pipeline changes it by -3.4 points.
LBP + scattering + PCA has the smallest average accuracy drop at maximum corruption severity (30.8 points). With five examples per class, Scattering achieves the highest mean test accuracy (61.1%) among the prespecified configurations.

![Validation benchmark](results/kth/validation.png)

![Robustness](results/kth/robustness.png)

![Learning curve](results/kth/learning.png)

[Confusion matrix](results/kth/confusion.png) | [Raw metrics](results/kth/) | [Executed notebooks](results/kth/notebooks/)


### DTD

With the same SVM classifier, fusion changes validation macro F1 by +2.8 percentage points relative to the better individual descriptor. Adding PCA to the fused XGBoost pipeline changes it by +1.1 points.
LBP has the smallest average accuracy drop at maximum corruption severity (15.1 points). With five examples per class, LBP + scattering SVM achieves the highest mean test accuracy (17.1%) among the prespecified configurations.

![Validation benchmark](results/dtd/validation.png)

![Robustness](results/dtd/robustness.png)

![Learning curve](results/dtd/learning.png)

[Confusion matrix](results/dtd/confusion.png) | [Raw metrics](results/dtd/) | [Executed notebooks](results/dtd/notebooks/)

<!-- RESULTS_END -->

## Run

Python 3.11 recommended. All computations use CPU.

1. Install dependencies with pip install -r requirements.txt.
2. Run python download_data.py kth and python download_data.py dtd, or manually extract the official archives under data/KTH-TIPS and data/dtd.
3. Run [01_EDA.ipynb](01_EDA.ipynb), then [02_Experiments.ipynb](02_Experiments.ipynb). Set NAME to kth or dtd and repeat for both datasets.
4. Run python -m pytest for unit checks.

Image descriptors are cached locally. Raw datasets and feature caches are excluded from version control. The CPU benchmark workflow publishes verified experiment outputs.
