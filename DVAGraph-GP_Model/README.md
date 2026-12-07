
# DVAGraph-GP
### Improving Phenotypic Prediction by Multi-Scale Genomic Compression and Dynamic Graph Learning

## Overview

DVAGraph-GP is a deep learning framework for genomic prediction that integrates multi-scale genomic representation learning with adaptive graph-based latent-feature aggregation.

The framework consists of two main components:

1. **DCF-VAE:** Dilated Convolutional Fusion Variational Autoencoder.
2. **DAGSC:** Dynamic Adaptive Graph Spectral Convolution.

DCF-VAE extracts multi-scale features and learns compact probabilistic genomic representations. DAGSC constructs an adaptive similarity graph among latent dimensions and applies Chebyshev spectral convolution for feature aggregation.

## Model Architecture

### DCF-VAE
- Parallel 1D dilated convolutional branches.
- Dilation rates: 2, 4, and 6.
- Kernel size: 3.
- Feature fusion.
- 64-dimensional probabilistic latent representation.
- Genotype reconstruction objective.

### DAGSC
- Adaptive cosine-similarity graph.
- Graph nodes represent latent dimensions.
- Top-K graph construction.
- Second-order Chebyshev spectral convolution.

## Datasets

The framework was evaluated using four datasets:

| Dataset | Individuals | Features | Traits |
|---|---:|---:|---|
| Wheat | 2,000 | 17,694 | 6 |
| Groundnut | 318 | 8,264 | 3 |
| Rice | 327 | 73,147 | 3 |
| White spruce | 1,722 | 6,932 | 3 |

Total: Four datasets, 15 phenotypic traits.

## Experimental Evaluation

- Three repetitions of 10-fold cross-validation.
- Random seeds: 42, 2024, and 2025.
- Leakage-controlled preprocessing.
- Benchmark comparison with nine methods.
- Evaluation metrics:
  - Pearson correlation coefficient (PCC)
  - Coefficient of determination (R²)
  - Mean squared error (MSE)
  - Mean absolute error (MAE)



