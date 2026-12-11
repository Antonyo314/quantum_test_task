import argparse

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """target = 6^2 + 7 (see eda.ipynb), other features are not used."""
    return pd.DataFrame({"6_squared": df["6"] ** 2, "7": df["7"]})


def train(train_path: str, model_path: str) -> None:
    """Fit linear regression on train data and save it to model_path."""
    df = pd.read_csv(train_path)
    X = prepare_features(df)
    y = df["target"]

    model = LinearRegression()
    scores = cross_val_score(model, X, y, cv=5, scoring="neg_root_mean_squared_error")
    print("CV RMSE:", -scores.mean())

    model.fit(X, y)
    print("Coefficients:", model.coef_)

    joblib.dump(model, model_path)
    print("Model saved to", model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-path", default="data/train.csv")
    parser.add_argument("--model-path", default="model.joblib")
    args = parser.parse_args()

    train(args.train_path, args.model_path)
