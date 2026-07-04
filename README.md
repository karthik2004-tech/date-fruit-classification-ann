# 🌴 Date Fruit Variety Classification | Deep Learning Multi-Class Classifier (PyTorch)

A multi-class Artificial Neural Network that classifies date fruits into 7 distinct varieties from image-derived morphological features, achieving **94.4% test accuracy**.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-ee4c2c)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-f7931e)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-94.4%25-brightgreen)

---

## 📌 Overview

Date fruit varieties look visually similar but differ subtly in shape, size, and texture once measured precisely. This project trains a fully-connected neural network in PyTorch to automatically classify a date fruit into one of **7 varieties** using 34 morphological, shape, and color features extracted via image processing — a task with direct applications in agricultural quality control and automated sorting systems.

**Why it matters:** Manual sorting of agricultural produce is slow and error-prone. A model like this demonstrates how deep learning can automate classification tasks in food quality and supply chain pipelines.

## 🎯 Key Results

| Metric | Score |
|---|---|
| **Test Accuracy** | **94.44%** |
| Number of classes | 7 |
| Dataset size | 898 samples |
| Final training loss (epoch 100) | ~0.11 |

Training loss dropped steadily from **1.67 → ~0.11** over 100 epochs, converging smoothly with no signs of instability.

## 🧠 Problem Type
Supervised Multi-Class Classification (7 classes)

## 📊 Dataset
[`DateFruit_Dataset.csv`](./DateFruit_Dataset.csv) — 898 labeled samples across 7 date fruit varieties (`BERHI`, `DEGLET`, `DOKOL`, `IRAQI`, `ROTANA`, `SAFAVI`, `SOGAY`), each described by 34 numerical features (area, perimeter, axis lengths, eccentricity, solidity, aspect ratio, and more).

| Class | Sample Count |
|---|---|
| DOKOL | 204 |
| SAFAVI | 199 |
| ROTANA | 166 |
| DEGLET | 98 |
| SOGAY | 94 |
| IRAQI | 72 |
| BERHI | 65 |

## 🏗️ Model Architecture

```
Input (34 features)
   → Linear(34 → 64) → ReLU
   → Linear(64 → 64) → ReLU
   → Linear(64 → 7)
```

- **Loss function:** CrossEntropyLoss
- **Optimizer:** Adam (lr = 0.001)
- **Epochs:** 100
- **Feature scaling:** StandardScaler
- **Label encoding:** LabelEncoder

## 🔬 Approach
1. Exploratory data analysis and class-balance inspection with pandas
2. Label encoding of the 7 target classes
3. Train/test split (80/20) with fixed random seed for reproducibility
4. Feature standardization using `StandardScaler`
5. Custom `Dataset`/`DataLoader` pipeline in PyTorch
6. ANN training with per-epoch loss tracking (CrossEntropyLoss + Adam)
7. Final evaluation on held-out test set using classification accuracy

## 🛠️ Tech Stack
`Python` · `PyTorch` · `pandas` · `NumPy` · `scikit-learn`

## 🚀 How to Run
```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/date-fruit-classification-ann.git
cd date-fruit-classification-ann

# 2. Install dependencies
pip install torch pandas numpy scikit-learn

# 3. Launch the notebook
jupyter notebook ANN_classification.ipynb
```

## 📁 Project Structure
```
.
├── ANN_classification.ipynb   # Main notebook: EDA, training, evaluation
├── DateFruit_Dataset.csv      # Dataset
└── README.md
```

## 📈 Future Improvements
- Add a validation split and track val loss/accuracy per epoch
- Confusion matrix + per-class precision/recall/F1 (especially for minority classes like BERHI, IRAQI)
- Address class imbalance via weighted loss or oversampling
- Hyperparameter tuning (hidden layer sizes, dropout, batch normalization)
- Benchmark against classical ML baselines (Random Forest, SVM, XGBoost)

## 👤 Author
**Karthik Telukutla**
B.Tech, Artificial Intelligence & Data Science
 · [LinkedIn](#) · [GitHub](#)
