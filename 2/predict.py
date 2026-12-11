import argparse

import joblib
import pandas as pd

from train import prepare_features


def predict(test_path: str, model_path: str, output_path: str) -> None:
    """Predict target for test data with the trained model and save it to csv."""
    df = pd.read_csv(test_path)
    model = joblib.load(model_path)

    predictions = model.predict(prepare_features(df))
    pd.DataFrame({"target": predictions}).to_csv(output_path, index=False)
    print("Predictions saved to", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-path", default="data/hidden_test.csv")
    parser.add_argument("--model-path", default="model.joblib")
    parser.add_argument("--output-path", default="predictions.csv")
    args = parser.parse_args()

    predict(args.test_path, args.model_path, args.output_path)
