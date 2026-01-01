# Fashion-MNIST Dimensionality Reduction: PCA, LDA & t-SNE

## 📋 Project Overview

This project implements and compares three dimensionality reduction techniques on the Fashion-MNIST dataset:
- **PCA (Principal Component Analysis)** - Unsupervised linear method
- **LDA (Linear Discriminant Analysis)** - Supervised linear method  
- **t-SNE (t-Distributed Stochastic Neighbor Embedding)** - Non-linear manifold learning

Each method is implemented from scratch and validated against scikit-learn implementations, demonstrating their effectiveness for visualization and classification tasks.

---

## 📊 Dataset

**Fashion-MNIST**: A dataset of Zalando's article images
- **Training samples**: 60,000
- **Test samples**: 10,000
- **Image dimensions**: 28×28 pixels (784 features)
- **Classes**: 10 clothing categories
  - T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

---

## 🎯 Results Summary

### Classification Performance Comparison

| Method | Dimensions | Accuracy | Dim. Reduction |
|--------|-----------|----------|----------------|
| **Baseline** (Raw Pixels) | 784 | **81.07%** | 0% |
| **LDA** (Best) | 9 | **77.09%** | 98.85% |
| **PCA** (Best) | 50 | 62.86% | 93.62% |
| **t-SNE** (Manifold) | 2 | 27.82% | 99.74% |

### 📈 Visual Comparison

![Comparison Bar Chart](docs/comparison_chart.png)

**Key Findings:**
- ✅ **LDA achieves 77.09% accuracy with only 9 dimensions** (98.9% dimensionality reduction!)
- ✅ LDA outperforms PCA by 13.4% while using 11× fewer dimensions
- ✅ t-SNE provides the best visualization but poor classification with linear classifiers
- ✅ Successfully defeated the curse of dimensionality with supervised methods

---

## 🔬 Implementation Details

### Part A: Exploratory Data Analysis
- Data loading and preprocessing
- Statistical analysis and visualization
- Baseline classification with Pocket Algorithm
- **Result**: 81.07% accuracy on raw 784-pixel features

### Part B: Principal Component Analysis (PCA)
- Implemented PCA from scratch using eigendecomposition
- Covariance matrix computation and eigenvector extraction
- Scree plot analysis (95% variance at d'=188)
- Classification comparison: k ∈ {2, 10, 50, 100}
- **Key Insight**: PCA struggles with classification (65% with 100 components)

### Part C: Linear Discriminant Analysis (LDA)
- Implemented Fisher's LDA from scratch
- Within-class (S_W) and between-class (S_B) scatter matrices
- Regularization to handle near-singular matrices
- Maximum 9 discriminants for 10 classes (C-1 constraint)
- **Key Insight**: LDA achieves near-baseline accuracy with 98.9% fewer dimensions

### Part D (Bonus): t-SNE Visualization
- Non-parametric manifold learning on full 70,000 samples
- Beautiful cluster separation in 2D space
- Out-of-sample problem demonstration
- **Key Insight**: Excellent for visualization, impractical for production pipelines

---

## 🎨 Visualizations

### t-SNE Cluster Visualization
The non-linear t-SNE algorithm reveals natural clustering in Fashion-MNIST that linear methods cannot capture:

![t-SNE Visualization](docs/tsne_visualization.png)

**Observations:**
- Distinct islands for Trousers, Bags, Ankle boots, and Sneakers
- Clothing items (T-shirt, Shirt, Pullover) show expected similarity overlap
- Dramatic improvement over PCA/LDA for visualization purposes

### LDA vs PCA Comparison
LDA (supervised) shows much tighter, better-separated clusters compared to PCA (unsupervised):

![LDA vs PCA](docs/lda_comparison.png)

---

## 🚀 How to Run

### Prerequisites
```bash
Python 3.8+
numpy >= 1.19.0
matplotlib >= 3.3.0
scikit-learn >= 0.24.0
scipy >= 1.5.0
```

### Installation
```bash
# Clone the repository
git clone https://github.com/yourusername/fashion-mnist-dimensionality-reduction.git
cd fashion-mnist-dimensionality-reduction

# Install dependencies
pip install -r requirements.txt
```

### Running the Notebooks
```bash
# Launch Jupyter
jupyter notebook

# Run notebooks in order:
# 1. 01-Exploratory-Data-Analysis-Baseline.ipynb
# 2. 02-PCA-Principal-Component-Analysis.ipynb
# 3. 03-LDA-Linear-Discriminant-Analysis.ipynb
# 4. 04-tSNE-Manifold-Learning-Bonus.ipynb
```

---

## 📁 Project Structure

```
.
├── 01-Exploratory-Data-Analysis-Baseline.ipynb   # Part A: EDA & Baseline
├── 02-PCA-Principal-Component-Analysis.ipynb     # Part B: PCA Implementation
├── 03-LDA-Linear-Discriminant-Analysis.ipynb     # Part C: LDA Implementation
├── 04-tSNE-Manifold-Learning-Bonus.ipynb         # Part D: t-SNE Visualization
├── README.md                                      # This file
├── requirements.txt                               # Python dependencies
├── SETUP_GUIDE.md                                 # GitHub upload instructions
└── docs/                                          # Visualization images
    ├── comparison_chart.png
    ├── tsne_visualization.png
    └── lda_comparison.png
```

---

## 🔍 Technical Highlights

### PCA Implementation
```python
# Eigendecomposition of covariance matrix
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
# Sort descending and select top k
W_k = eigenvectors[:, -k:][:, ::-1]
```

### LDA Implementation
```python
# Solve generalized eigenvalue problem: S_W^-1 @ S_B
S_W_reg = S_W + alpha * np.eye(d)  # Regularization
matrix = np.linalg.inv(S_W_reg) @ S_B
eigenvalues, eigenvectors = np.linalg.eig(matrix)
```

### Classification Strategy
- **One-vs-Rest (OvR)** approach with Pocket Algorithm
- Binary classifier for each class
- Prediction based on highest decision function score

---

## 📊 Detailed Results

### PCA Performance (Part B)
| Components (k) | Accuracy | Variance Explained |
|---------------|----------|-------------------|
| 2 | 24.56% | ~30% |
| 10 | 57.41% | ~60% |
| 50 | **62.86%** | ~85% |
| 100 | 64.91% | ~90% |

**Conclusion**: PCA poor for classification; accuracy saturates despite more components.

### LDA Performance (Part C)
| Components (k) | Accuracy | Notes |
|---------------|----------|-------|
| 1 | 13.80% | Single discriminant insufficient |
| 2 | 26.73% | Two dimensions show structure |
| 5 | 37.78% | Moderate performance |
| 9 | **77.09%** | Maximum discriminants (C-1) |

**Conclusion**: LDA dramatically outperforms PCA by leveraging class labels.

### t-SNE Performance (Part D)
- **Visualization Quality**: ⭐⭐⭐⭐⭐ (Excellent cluster separation)
- **Classification Accuracy**: 27.82% (Poor with linear classifiers)
- **Computation Time**: ~5 minutes for 70,000 samples
- **Out-of-Sample**: ❌ Cannot transform new data points

**Conclusion**: Best for visualization, impractical for production classification.

---

## 🎓 Key Learnings

### 1. The Curse of Dimensionality Can Be Defeated
LDA reduces 784 dimensions to 9 while maintaining 95% of baseline accuracy. This proves that with proper supervision, we can extract highly discriminative low-dimensional representations.

### 2. Supervision Matters
Comparing PCA (unsupervised) vs LDA (supervised):
- PCA finds directions of maximum variance (may not align with class boundaries)
- LDA finds directions of maximum class separation (optimal for discrimination)
- **Result**: LDA with 9 dims beats PCA with 100 dims by 13.4%

### 3. Visualization ≠ Classification
t-SNE creates beautiful, separated clusters but:
- Non-parametric (cannot transform new samples)
- Complex non-linear boundaries defeat linear classifiers
- Computationally expensive (O(N²) or O(N log N))
- Perfect for EDA, not for production ML pipelines

### 4. Regularization is Critical
Even after removing zero-variance features, S_W can be near-singular due to multicollinearity. Adding α·I (α=10⁻⁴) prevents numerical instability.

---

## 🛠️ Implementation Notes

### Numerical Stability
- Removed zero-variance pixels before LDA
- Regularized scatter matrices: S_W + α·I
- Used `np.linalg.eigh` for symmetric matrices (PCA)
- Cast complex eigenvalues to real (numerical noise removal)

### Performance Optimizations
- Vectorized operations (avoided Python loops)
- Efficient matrix operations with NumPy
- Reduced training iterations for speed-accuracy balance

### Validation
- Compared all implementations against scikit-learn
- Verified eigenvector directions (up to sign flips)
- Cross-checked accuracy metrics

---

## 📚 References

- Fashion-MNIST Dataset: [Zalando Research](https://github.com/zalandoresearch/fashion-mnist)
- Fisher, R. A. (1936). "The Use of Multiple Measurements in Taxonomic Problems"
- van der Maaten & Hinton (2008). "Visualizing Data using t-SNE"
- Scikit-learn: Machine Learning in Python, Pedregosa et al., JMLR 12, pp. 2825-2830, 2011

---

## 📝 License

This project is part of the Machine Learning course at University of Tehran. Code is provided for educational purposes.

---

## 👤 Author

**University of Tehran - Machine Learning Course**  
Programming Assignment 02

---

## 🙏 Acknowledgments

- Course instructors for excellent assignment design
- Scikit-learn team for reference implementations
- Fashion-MNIST creators for the dataset

---

**⭐ If you find this project helpful, please consider giving it a star!**
