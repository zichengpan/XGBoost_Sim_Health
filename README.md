# XGBoost Binary Classification

This repository contains implementation of XGBoost for binary classification on a simulated health dataset.

## Files

- `main.py` - Standard implementation using the XGBoost library
- `sim_interview_dataset.csv` - Training data (20,000 samples)

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

## Approach

### Standard Implementation (main.py)

Uses the XGBoost library with the following settings:

- Train/test split: 80/20 with stratification
- Handles class imbalance using `scale_pos_weight`
- Missing values: median for numeric, label encoding for categorical
- Hyperparameters: 200 estimators, max depth 5, learning rate 0.05

## Results

- Accuracy: ~96%
- ROC-AUC: ~0.98
