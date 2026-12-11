# Regression on tabular data

EDA is in `eda.ipynb`. The main result: the target depends only on two features,
`target = (feature 6) ^ 2 + (feature 7)`, all other features are noise.
So the model is a linear regression on feature `6` squared and feature `7`, RMSE on validation is ~0.

## Setup

Python 3.11

```
pip install -r requirements.txt
```

## Usage

Run from this folder:

```
python train.py
python predict.py
```

`train.py` trains the model on `data/train.csv` and saves it to `model.joblib`.
`predict.py` makes predictions for `data/hidden_test.csv` and saves them to `predictions.csv`
(one column `target`, rows are in the same order as in the test file).

Paths can be changed with arguments: `--train-path`, `--model-path`, `--test-path`, `--output-path`.
