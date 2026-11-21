| Model | Test AP | Test ROC-AUC | Test P@50 |
|---|---|---|---|
| Mahalanobis (shrinkage) | 0.856 ± 0.044 | 0.947 ± 0.013 | 0.793 ± 0.064 |
| PCA reconstruction | 0.839 ± 0.073 | 0.946 ± 0.010 | 0.787 ± 0.095 |
| Autoencoder | 0.834 ± 0.024 | 0.945 ± 0.005 | 0.807 ± 0.058 |
| RBF OC-SVM (quantile, no Time, shared) | 0.822 ± 0.039 | 0.943 ± 0.009 | 0.787 ± 0.042 |
| Local Outlier Factor | 0.819 ± 0.033 | 0.935 ± 0.027 | 0.780 ± 0.053 |
| Quantum Q0 (RY, no entanglement) | 0.799 ± 0.029 | 0.923 ± 0.015 | 0.753 ± 0.064 |
| RBF OC-SVM (standard, shared) | 0.787 ± 0.019 | 0.942 ± 0.009 | 0.760 ± 0.053 |
| RBF OC-SVM (standard, per-split) | 0.775 ± 0.023 | 0.933 ± 0.011 | 0.773 ± 0.064 |
| kNN distance | 0.775 ± 0.031 | 0.936 ± 0.011 | 0.767 ± 0.076 |
| Quantum RY-RZZ (linear) | 0.768 ± 0.046 | 0.939 ± 0.005 | 0.713 ± 0.050 |
| Isolation Forest | 0.752 ± 0.012 | 0.934 ± 0.012 | 0.728 ± 0.042 |
| Quantum IQP-inspired | 0.719 ± 0.029 | 0.933 ± 0.006 | 0.700 ± 0.035 |
| Quantum Pauli [Z, XX], noisy simulation | 0.676 ± 0.045 | 0.928 ± 0.011 | 0.647 ± 0.046 |
| Quantum Pauli [Z, XX] | 0.673 ± 0.041 | 0.927 ± 0.011 | 0.647 ± 0.046 |
| Random scorer | 0.100 ± 0.006 | 0.496 ± 0.011 | 0.089 ± 0.002 |
