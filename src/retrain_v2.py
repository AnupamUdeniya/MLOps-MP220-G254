
import json
import joblib
import pandas as pd
import mlflow

from sklearn.metrics import mean_absolute_error

from src.data_cleaning import clean_data
from src.model_training import build_pipeline, load_config


def retrain_v2():
    config = load_config()

    # Load and clean datasets
    train = clean_data(pd.read_csv(config["data"]["train_path"]))
    later = clean_data(pd.read_csv(config["data"]["later_path"]))

    # Chronological split of later data
    later["date"] = pd.to_datetime(later["date"])
    later = later.sort_values("date").reset_index(drop=True)

    split_index = int(len(later) * 0.70)
    later_train = later.iloc[:split_index].copy()
    check_data = later.iloc[split_index:].copy()

    # Combine original training data with first 70% of later data
    combined_train = pd.concat(
        [train, later_train],
        ignore_index=True
    )

    numeric = config["features"]["numeric"]
    categorical = config["features"]["categorical"]
    features = numeric + categorical
    target = config["data"]["target"]

    X_train = combined_train[features]
    y_train = combined_train[target]

    X_check = check_data[features]
    y_check = check_data[target]

    # Use the same Ridge configuration as v1
    ridge_config = next(
        item for item in config["models"]
        if item["name"] == "ridge_alpha_1"
    )

    pipeline = build_pipeline(config, ridge_config)
    pipeline.fit(X_train, y_train)

    # Evaluate v2 on the final 30%
    predictions = pipeline.predict(X_check)
    v2_mae = mean_absolute_error(y_check, predictions)

    # Load original v1 model
    v1_path = (
        "mlruns/1/models/"
        "m-5cc73322ec5f426db74ba00c058f1d6a/"
        "artifacts"
    )
    v1_model = mlflow.pyfunc.load_model(v1_path)

    v1_predictions = v1_model.predict(X_check)
    v1_mae = mean_absolute_error(y_check, v1_predictions)

    # Promotion requires at least 5% improvement
    promote = v2_mae <= v1_mae * 0.95

    print("Training rows:", len(combined_train))
    print("Check rows:", len(check_data))
    print("V1 MAE on check:", round(v1_mae, 6))
    print("V2 MAE on check:", round(v2_mae, 6))
    print("Promotion decision:", "PROMOTE V2" if promote else "KEEP V1")

    # Save v2 separately; do not overwrite v1
    joblib.dump(pipeline, "models/model_v2.joblib")

    with open("reports/v2_results.json", "w") as file:
        json.dump({
            "v1_mae_on_check": float(v1_mae),
            "v2_mae_on_check": float(v2_mae),
            "decision": "promote_v2" if promote else "keep_v1",
            "training_rows": len(combined_train),
            "check_rows": len(check_data)
        }, file, indent=4)


if __name__ == "__main__":
    retrain_v2()
