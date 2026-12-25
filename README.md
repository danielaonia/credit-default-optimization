# Credit Default Optimization: Gradient Descent vs. L-BFGS

A comparative numerical optimization study implementing **Gradient Descent (GD)** and **Limited-Memory BFGS (L-BFGS)** from scratch in Python/NumPy for L2-regularized logistic regression on the UCI Default of Credit Card Clients dataset ($n = 30,000$).

**Authors:** Takayuki Dionisio & Daniela Onia  
**Origin:** AMAT 191 X Final Project (*Variation of Discussed ML Algorithm/Model*)

---

## Overview

Fitting L2-regularized logistic regression requires an iterative optimizer, and the choice of solver strongly affects computational efficiency, memory usage, and numerical stability. This repository compares first-order gradient descent against limited-memory quasi-Newton optimization on the exact same $\mu$-strongly convex objective, testing:

1. **Primary Convergence & Predictive Benchmark** (Fixed-step $1/L$ GD, Armijo GD, and L-BFGS $m = 10$)
2. **Feature Conditioning** (Standardized vs. unstandardized features; effect on Hessian condition number $\kappa$)
3. **L-BFGS History Size** ($m \in \{3, 5, 10, 20, 50\}$)
4. **Feature Scalability** (Expanding dimensions from $d = 27$ to $d = 1,027$ with synthetic standard normal features)
5. **Regularization Sensitivity** ($\lambda \in \{10^{-2}, 10^{-4}, 10^{-6}, 0\}$ on the full-rank design matrix)

---

## Dataset & Methodology

- **Dataset:** [UCI Default of Credit Card Clients](https://doi.org/10.24432/C55S3H) ($n = 30,000$, $22.12\%$ default rate).
- **Preprocessing:** Dropped `ID`; merged undocumented categorical codes in `EDUCATION` ($\{0, 5, 6\} \to 4$) and `MARRIAGE` ($\{0\} \to 3$); one-hot encoded `SEX`, `EDUCATION`, and `MARRIAGE` (`drop_first=True`); added a penalized intercept column ($d = 27$).
- **Data Split:** Stratified 60% train ($18,000$) / 20% validation ($6,000$) / 20% test ($6,000$), `random_state = 42`. Features standardized using training-set statistics only.
- **Optimization Setup:** $w_0 = 0$, stopping tolerance $\|\nabla J(w_k)\|_2 \le 10^{-6}$, `max_iter = 20,000`. Regularization $\lambda^* = 0.01$ selected via validation ROC-AUC over $\{0.1, 0.01, 0.001, 0.0001\}$.

---

## Key Results

### Primary Benchmark (Standardized, $\lambda = 0.01$, $\kappa = 70.92$)

| Method | Converged | Iterations | Func/Grad Evals | Runtime (s) | Algo Storage (KB) | Gap $J - J^*$ | Test ROC-AUC | Test F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| GD (Fixed $1/L$) | Yes | 778 | 779 | 1.9238 | 0.63 | `3.55e-11` | 0.7091 | 0.3623 |
| GD (Armijo) | Yes | 207 | 414 | 0.9697 | 0.63 | `1.60e-11` | 0.7091 | 0.3623 |
| **L-BFGS ($m = 10$)** | **Yes** | **32** | **34** | **0.1050** | **4.85** | **`5.37e-12`** | **0.7091** | **0.3623** |

*(All methods achieved identical held-out test metrics at threshold $0.5$: ROC-AUC = `0.7091`, Accuracy = `0.8093`, Precision = `0.6959`, Recall = `0.2449`, F1-Score = `0.3623`.)*

### Highlights from Diagnostic Experiments

- **Feature Conditioning ($\kappa$):** Without standardization, $\kappa$ jumped from $70.92$ to $6.29 \times 10^{11}$. Neither solver converged within $20,000$ iterations; Armijo GD stalled completely (`F1 = 0.0000`, `AUC = 0.6378`), while L-BFGS preserved near-optimal accuracy (`F1 = 0.3505`, `AUC = 0.7085`).
- **History Size ($m$):** Iterations fell from $43$ ($m=3$) to $25$ ($m=20$), saturating past $m=20$ ($24$ iterations at $m=50$ while more than doubling storage from `9.07 KB` to `21.73 KB`).
- **Scalability ($d = 27 \to 1,027$):** Iteration counts remained flat ($202$–$209$ for GD, $30$–$34$ for L-BFGS). At $d = 1,027$, L-BFGS used only `184.54 KB` of auxiliary storage (avoiding the $\sim 8.4\text{ MB}$ dense BFGS inverse Hessian) and maintained an $8.6\times$ runtime advantage (`1.3382 s` vs. `11.4985 s`).
- **Regularization Sensitivity ($\lambda$):** Because the design matrix has full column rank ($27/27$) and classes are not linearly separable, the objective remained strictly convex even at $\lambda = 0$. However, dropping $\lambda$ from $10^{-2}$ to $0$ raised $\kappa$ from $70.92$ to $457$ (driven by `BILL_AMT1–6` multicollinearity), surging GD iterations $5.5\times$ ($207 \to 1,134$) vs. $2.1\times$ for L-BFGS ($32 \to 68$), with negligible change in test ROC-AUC (`0.7091` vs. `0.7111`).

---

## How to Run

### Google Colab
1. Open `credit_default_gd_vs_lbfgs.ipynb` in Google Colab.
2. Run the setup cell and upload the UCI Credit Card Clients dataset (`.xls`, `.xlsx`, or `.csv`) when prompted.
3. Run the remaining experiment cells sequentially.

### Locally (VS Code / Jupyter)
1. Place `credit_default_gd_vs_lbfgs.ipynb` and the dataset file in the same folder.
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn scipy lightgbm xlrd openpyxl ipykernel
