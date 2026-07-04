# Date Fruit Variety Classification using an Artificial Neural Network (PyTorch)

A multi-class classification model built with PyTorch that identifies the variety of a date fruit from a set of physical and morphological features extracted through image processing.

## Overview

Different date fruit varieties can look visually similar but have distinct physical characteristics once measured (shape, size, color, texture). This project trains a fully-connected artificial neural network (ANN) to classify a date fruit into one of 7 varieties based on these extracted numerical features.

## Problem Type
Multi-class Classification (7 classes)

## Dataset
`DateFruit_Dataset.csv` — a dataset of extracted morphological, shape, and color features for images of date fruits, labeled with their variety (`Class`).

## Approach
1. Load and explore the dataset with pandas.
2. Encode class labels using `LabelEncoder`.
3. Split into train/test sets (80/20).
4. Scale features using `StandardScaler`.
5. Convert data to PyTorch tensors and wrap in `DataLoader`s.
6. Define a feed-forward ANN:
   - Input layer → Hidden layer (64 neurons, ReLU) → Hidden layer (64 neurons, ReLU) → Output layer (7 neurons)
7. Train using CrossEntropyLoss and the Adam optimizer.
8. Evaluate classification accuracy on the held-out test set.

## Model Architecture
```
Input (n features)
   → Linear(n, 64) → ReLU
   → Linear(64, 64) → ReLU
   → Linear(64, 7)
```

## Tech Stack
- Python
- PyTorch
- pandas / NumPy
- scikit-learn (train/test split, StandardScaler, LabelEncoder)

## Results
Model performance is measured using classification accuracy on the test set, computed as the percentage of correctly predicted date fruit varieties.

## How to Run
1. Clone the repository and install dependencies:
   ```bash
   pip install torch pandas numpy scikit-learn
   ```
2. Place `DateFruit_Dataset.csv` in the project directory.
3. Open and run `ANN_classification.ipynb` in Jupyter Notebook / JupyterLab.

## Project Structure
```
.
├── ANN_classification.ipynb
├── DateFruit_Dataset.csv
└── README.md
```

## Future Improvements
- Add validation loop and track accuracy/loss curves per epoch
- Confusion matrix and per-class precision/recall
- Hyperparameter tuning (hidden layer sizes, learning rate, dropout/batch norm)
- Compare against classical ML baselines (Random Forest, SVM, XGBoost)