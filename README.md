# Fashion-MNIST: PCA, LDA and t-SNE

A Machine Learning coursework collection examining how dimensionality reduction changes image representations, reconstruction and simple linear classification. The notebooks implement PCA and Fisher-style LDA with NumPy, compare their projections with scikit-learn, and use scikit-learn's t-SNE to explore the difference between visualization and prediction on new inputs.

## Notebook guide

| Notebook | Focus |
|---|---|
| [01 — Exploration and baseline](01-Exploratory-Data-Analysis-Baseline.ipynb) | Dataset exploration, training-derived feature cleaning and one-vs-rest Pocket classifiers |
| [02 — Principal component analysis](02-PCA-Principal-Component-Analysis.ipynb) | Covariance eigendecomposition, explained variance, reconstruction and projected-feature classification |
| [03 — Linear discriminant analysis](03-LDA-Linear-Discriminant-Analysis.ipynb) | Class scatter matrices, regularization, supervised projections and classification |
| [04 — t-SNE exploration](04-tSNE-Manifold-Learning-Bonus.ipynb) | A joint train/test embedding and its out-of-sample limitation |

The `docs/` directory contains the existing comparison chart and t-SNE visualization. Saved figures and notebook outputs are historical coursework artifacts; they have not been regenerated or independently reproduced for this documentation.

## Data and evaluation boundaries

Each notebook loads Fashion-MNIST from OpenML, scales pixel values by 255, and creates a stratified 60,000/10,000 split with `random_state=42`. This is a new split of the combined dataset, not the canonical train/test membership used by torchvision's predefined split.

PCA is fitted on training inputs, and LDA is fitted on training inputs and labels. The feature-removal masks in the baseline/LDA notebooks use training statistics. Their learned projections or masks are then applied to the test inputs.

The active t-SNE experiment **fits one embedding on all 70,000 train and test inputs together** and splits the resulting coordinates afterwards. The classifier is trained on the training coordinates, but test inputs have already influenced the representation. This is a transductive visualization experiment; its classification result is not an estimate of how a frozen transform would handle unseen inputs.

Historical comparisons also use different classifier iteration budgets and preprocessing choices. Several dimensions are evaluated against the test set, and the final comparison chart incorporates hard-coded earlier scores. Treat these as classroom exploration, rather than a controlled benchmark or evidence that one method is generally superior. Clear-looking clusters alone do not establish predictive performance.

## Local setup

The repository includes `requirements.txt` with lower dependency bounds, rather than a locked environment. Select a compatible Python environment before installing; the commands below are source-derived instructions and have not been executed as a clean-environment reproduction:

```sh
git clone https://github.com/AmirBasuti/fashion-mnist-dimensionality-reduction.git
cd fashion-mnist-dimensionality-reduction
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux, then run:

```sh
python -m pip install -r requirements.txt
jupyter notebook
```

Read the notebooks in numeric order. Each includes its own data-loading code; running it may download data through OpenML and populate a local cache. The active t-SNE cell uses the full combined dataset and can require substantial computation. This repository does not provide an automated test suite, CI result, runtime guarantee or reproduced score for the current environment.

## Context and terms

The notebooks retain the University of Tehran Machine Learning Programming Assignment 02 scaffolding. This repository presents educational implementations and analysis, without claiming a novel research method or production system.

Fashion-MNIST is provided by its [original project](https://github.com/zalandoresearch/fashion-mnist); dataset and library terms apply separately. No standalone software license is currently tracked here, and this README does not add one.
