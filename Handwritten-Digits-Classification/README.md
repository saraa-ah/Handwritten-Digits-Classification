# Handwritten Digits Classification

## Project Objective

Classify 8 × 8 grayscale handwritten digit images (classes `0`–`9`) across two complementary machine learning studies:
1. **Classification & Ensemble Learning:** Compare three distinct supervised classifiers and combine them using equal-weight **Soft Voting**.
2. **Optimization Algorithms from Scratch:** Implement and compare five first-order gradient optimization algorithms with momentum mechanisms in pure **NumPy** on a shared **Softmax Regression** architecture.

---

## Dataset Description and Citation

- **Source:** E. Alpaydin and C. Kaynak (1998), *Optical Recognition of Handwritten Digits*, UCI Machine Learning Repository. DOI: [10.24432/C50P49](https://doi.org/10.24432/C50P49) (License: CC BY 4.0).
- **File:** `Dataset/UCI_Handwritten_Digits.csv`
- **Samples:** `5,620` total (`3,823` official training pool + `1,797` official holdout test set)
- **Features:** `64` pixel intensities (`pixel_0`–`pixel_63`, integer range `0`–`16`), normalized by dividing by `16.0` into `[0.0, 1.0]`. The `split` column is never used as an input feature.
- **Classes:** `10` balanced digit classes (`0` through `9`).
- **Validation Protocol:** The official training pool (`3,823`) is stratified with `random_state=42` (`80% / 20%`) into `3,058` fitting samples and `765` validation samples. All hyperparameter and learning-rate selection uses the validation set only; the `1,797` official test samples remain untouched until final evaluation.

---

## Classification Models & Ensemble Learning

All three base models are trained in `Ensemble_Learning/Ensemble_Learning.ipynb` and selected by maximizing validation Macro F1-Score (tie-breaking by lower validation Log Loss):
- **SVM with RBF Kernel:** `C=1`, `gamma=0.05`, `probability=True`, `random_state=42`
- **Multinomial Logistic Regression:** `C=1`, `solver='lbfgs'`, `max_iter=2000`
- **Decision Tree Classifier:** `max_depth=12`, `min_samples_leaf=4`, `random_state=42`
- **Soft Voting Ensemble:** Equal-weight probability averaging across all three fitted classifiers:
  $$P_{\text{vote}}(y=c \mid x) = \frac{1}{3}\left(P_{\text{SVM}} + P_{\text{LR}} + P_{\text{DT}}\right)$$

---

## Five Optimization Algorithms

Implemented from scratch in NumPy in `Optimization/` on an identical unregularized Softmax Regression model (seeded Gaussian weights $\mathcal{N}(0, 0.01^2)$, zero biases, `40` epochs, validation-selected learning rate):
1. **GD with Momentum** (`01_GD_Momentum.ipynb`) — Full batch (`3,058`), momentum $\beta = 0.9$, `40` updates.
2. **SGD with Momentum** (`02_SGD_Momentum.ipynb`) — Stochastic (`1` sample/update), momentum $\beta = 0.9$, `122,320` updates.
3. **Mini-Batch GD with Momentum** (`03_MiniBatch_GD_Momentum.ipynb`) — Mini-batch (`64`), momentum $\beta = 0.9$, `1,920` updates.
4. **RMSProp with Momentum** (`04_RMSProp_Momentum.ipynb`) — Mini-batch (`64`), squared-gradient decay $\rho = 0.9$, explicit momentum $\beta = 0.9$, `1,920` updates.
5. **Adam** (`05_Adam.ipynb`) — Mini-batch (`64`), internal momentum via bias-corrected first moment ($\beta_1 = 0.9$) and second moment ($\beta_2 = 0.999$), `1,920` updates.

---

## Evaluation Metrics

All models are evaluated on the official holdout test set (`1,797` digits) using:
- **Accuracy**
- **Precision (Macro)**
- **Recall (Macro)**
- **F1-Score (Macro)**
- **Multi-Class Log Loss**

---

## Final Project Structure

```text
Handwritten-Digits-Classification/
├── Dataset/
│   └── UCI_Handwritten_Digits.csv
├── Ensemble_Learning/
│   └── Ensemble_Learning.ipynb
├── Optimization/
│   ├── 01_GD_Momentum.ipynb
│   ├── 02_SGD_Momentum.ipynb
│   ├── 03_MiniBatch_GD_Momentum.ipynb
│   ├── 04_RMSProp_Momentum.ipynb
│   └── 05_Adam.ipynb
├── Results/
│   ├── Ensemble_Results.csv
│   ├── Optimization_Results.csv
│   ├── Ensemble_Comparison.png
│   ├── Optimization_Comparison.png
│   ├── Loss_Comparison.png
│   └── Confusion_Matrices.png
├── README.md
└── requirements.txt
```

---

## Installation Instructions

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Notebook Execution Order

Every notebook is self-contained and runs independently from top to bottom with relative paths:
1. `Ensemble_Learning/Ensemble_Learning.ipynb` — runs EDA, classification, soft voting, and exports `Ensemble_Results.csv`, `Ensemble_Comparison.png`, and `Confusion_Matrices.png`.
2. `Optimization/01_GD_Momentum.ipynb` — standalone GD with Momentum experiment.
3. `Optimization/02_SGD_Momentum.ipynb` — standalone SGD with Momentum experiment.
4. `Optimization/03_MiniBatch_GD_Momentum.ipynb` — standalone Mini-Batch GD with Momentum experiment.
5. `Optimization/04_RMSProp_Momentum.ipynb` — standalone RMSProp with Momentum experiment.
6. `Optimization/05_Adam.ipynb` — standalone Adam experiment, followed by a clearly separated **Combined Optimization Comparison** section that reuses the optimizer implementations directly from all five notebooks to regenerate `Optimization_Results.csv`, `Optimization_Comparison.png`, and `Loss_Comparison.png`.

---

## Actual Classification Results (Official Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | Log Loss | Training Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| SVM with RBF Kernel | 96.77% (0.9677) | 0.9688 | 0.9676 | 0.9678 | 0.1121 | 0.9365 |
| Logistic Regression | 94.66% (0.9466) | 0.9482 | 0.9465 | 0.9467 | 0.1730 | 0.1245 |
| Decision Tree | 82.86% (0.8286) | 0.8321 | 0.8287 | 0.8286 | 4.3738 | 0.0290 |
| Soft Voting | 95.49% (0.9549) | 0.9566 | 0.9549 | 0.9551 | 0.1842 | 1.0900 |

---

## Actual Optimization Results (Official Test Set)

| Optimizer | Accuracy | Precision | Recall | F1-Score | Log Loss | Final Val Loss | Best LR | Batch | Updates | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GD with Momentum | 92.77% (0.9277) | 0.9295 | 0.9275 | 0.9279 | 0.2242 | 0.1869 | 0.6 | 3058 | 40 | 0.2296 |
| SGD with Momentum | 94.88% (0.9488) | 0.9500 | 0.9487 | 0.9489 | 0.1617 | 0.1302 | 0.002 | 1 | 122320 | 4.3802 |
| Mini-Batch GD with Momentum | 94.60% (0.9460) | 0.9475 | 0.9459 | 0.9461 | 0.1708 | 0.1355 | 0.08 | 64 | 1920 | 0.2629 |
| RMSProp with Momentum | 95.10% (0.9510) | 0.9531 | 0.9509 | 0.9512 | 0.1530 | 0.1145 | 0.001 | 64 | 1920 | 0.1323 |
| Adam | 94.82% (0.9482) | 0.9507 | 0.9481 | 0.9483 | 0.1546 | 0.1204 | 0.02 | 64 | 1920 | 0.3263 |

*(Wall-clock training times vary slightly across machines and CPU load; all accuracy, macro metric, and loss figures are deterministic.)*

---

## Conclusion

- **Classification & Ensemble:** **SVM with RBF Kernel** achieved the strongest test performance (**96.77% accuracy**, **0.1121 log loss**). Equal-weight **Soft Voting** (**95.49% accuracy**) outperformed both Logistic Regression (**94.66%**) and Decision Tree (**82.86%**), while slightly trailing standalone SVM because equal weighting assigns the weaker, higher-variance Decision Tree the same influence as SVM.
- **Custom Optimizers:** **RMSProp with Momentum** achieved the lowest validation loss (**0.1145**) and highest test accuracy (**95.10%**) among the five custom Softmax Regression optimizers, closely followed by **SGD with Momentum** (**94.88%**) and **Adam** (**94.82%**, lowest training loss **0.0459**). Mini-batch adaptive methods (**RMSProp with Momentum**, **Adam**) and **Mini-Batch GD with Momentum** achieved strong accuracy at a fraction of SGD's wall-clock runtime.
