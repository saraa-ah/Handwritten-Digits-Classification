Dataset & Data Exploration
 used the UCI Optical Recognition of Handwritten Digits Dataset, which contains 5,620 samples across 10 classes, from 0 to 9.

Each image is an 8 × 8 grayscale image, represented by 64 features, with pixel values ranging from 0 to 16.
Each sample has a label representing the correct digit and a split column identifying the original training and testing data.
[04_]
We reshaped the 64 features into 8 × 8 images to visualize sample digits.
[ 01 02 03]
To understand our data, we used:
- A Histogram to visualize pixel intensity distribution.
- A Correlation Matrix to understand relationships between features.
- A Class Distribution Chart to check whether the dataset is balanced.
The dataset is approximately balanced, so we did not need oversampling or undersampling.

Finally, we checked for missing values, duplicates, and 
overlapping images between training and testing data.
therefore, no data cleaning was required for these issues."

## Classification Models & Ensemble Learning
1. Base Models
We used three supervised machine learning models:

1-SVM with RBF Kernel: Finds the best decision boundary between different classes and handles nonlinear relationships.

2-Multinomial Logistic Regression: it calculate the score from pixel features, using softmax to turn score to probability 

3-Decision Tree : it starts from a root node, selects the most useful feature to split the data, and continues creating branches until reaching a leaf node that provides the final prediction.

Results-Confusion_Matrices.png


##Ensemple learning 
Reaults-soft_voting_workflow
After training the three models, we applied **Equal-Weight Soft Voting**. We collected the predicted probabilities from each model, calculated the average probability for each class, and finally selected the class with the highest average probability using **Argmax**.


--
## Five Optimization Algorithms
After completing the classification models and combining them using Soft Voting, we moved to the second part of our project: Optimization Algorithms.
In this part, we aimed to study how different optimization methods affect the training process and the performance of a classification model.
We selected Softmax Regression as our fixed classification model for three main reasons.
First, it is suitable for multi-class classification because our dataset contains ten classes, representing digits from 0 to 9.
Second, it converts the model's scores into probabilities using the Softmax function.
Finally, it supports gradient-based optimization, which allows us to train the model using different optimization algorithms.
**To ensure a fair comparison, we kept the dataset, features, and Softmax Regression model fixed across all experiments.
The only component we changed was the optimization algorithm, allowing us to study its effect on the training process and model performance.
We used Gradient Descent to minimize the loss function by calculating gradients and updating the model's weights in the direction that reduces the error.
We also selected a suitable learning rate to control the size of each update and ensure stable training.
After preparing the model and the optimization process, we implemented five different optimization algorithms:
1. GD with Momentum.
2. SGD with Momentum.
3. Mini-Batch GD with Momentum.
4. RMSProp with Momentum.
5. Adam.
Our goal was to compare their effects on the training process and the final model performance.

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
