# Project Walkthrough: AI and Ethics Assignment 2
**Student ID**: 25CS60R38

This document provides a comprehensive overview of the implementation, results, and outputs for Assignment 2: *Interpreting Fairness-Accuracy Trade-offs using LIME*.

## 1. Project Overview
The objective is to analyze the fairness and transparency of machine learning models (Logistic Regression) on the Bank Marketing dataset. We implement LIME from scratch to explain local predictions and use Submodular Optimization to identify global feature importance.

## 2. Model Performance Results

### Task X: Model Training & Instance Selection
Two models were trained:
1. **Model-Accurate**: Unconstrained Logistic Regression.
2. **Model-Fair**: Logistic Regression with a covariance-based fairness penalty ($\gamma = 5.0$).

| Model | Train Accuracy | Test Accuracy | p%-rule (Fairness) |
| :--- | :---: | :---: | :---: |
| **Accurate** | 89.94% | 90.20% | 98.70% |
| **Fair** | 89.97% | 90.29% | 85.26% |

**Note**: The "Accurate" model already demonstrates high statistical parity on this dataset. The "Fair" model's slightly different behavior (lower p%-rule) indicates that the fairness constraint interacted with the naturally fair state of the unconstrained model.

### Selected Test Instances (Task X.2)
We selected 5 specific individuals from the test set for local analysis:
- **Indices**: `[68, 297, 0, 464, 616]` (including 44 instances where the models disagreed).

---

## 3. Local Explanations (Task Y & Z)

### Task Y: Neighborhood Generation
For each selected instance, we generated **100 perturbed samples** by randomly flipping the binary interpretable features:
- `age`, `balance`, `housing`, `education`, `marital`, `loan`.

### Task Z: LIME Explanations
A local linear model was fitted for each instance, weighted by Hamming distance to the original instance.

#### Example: Local Coefficients for Instance 68
| Interpretable Feature | Acc-Model Weight | Fair-Model Weight |
| :--- | :---: | :---: |
| **age** | -0.0076 | -0.0152 |
| **balance** | -0.0026 | -0.0026 |
| **housing** | -0.1265 | -0.1287 |
| **education** | -0.0194 | -0.0194 |
| **marital** | -0.0384 | -0.0416 |
| **loan** | -0.0811 | -0.0827 |

---

## 4. Global Feature Importance (Task Z.2)
Using a representative subset of the dataset, we calculated global importance scores ($I_j$).

### Top 3 Most Important Features:
1. **housing**: The strongest predictor across the dataset.
2. **loan**: Significant impact on the predicted probability.
3. **marital**: Higher importance than the sensitive attribute `age`.

---


## 6. How to Run
1. Ensure the dataset folder `bank+marketing` is in the project root.
2. Run Task XY: `python3 Assignment2_25CS60R38_taskXY.py`
3. Run LIME: `python3 Assignment2_25CS60R38_taskZ_lime.py`
4. Run Submodular: `python3 Assignment2_25CS60R38_taskZ_submodular.py`
