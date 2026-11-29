
import json
import mlflow
import mlflow.sklearn
import yaml
import joblib

from pathlib import Path
from mlflow import MlflowClient


def promote_v2():
    root = Path(__file__).resolve().parents[1]

    with open(root / "params.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    with open(root / "reports/v2_results.json", encoding="utf-8") as f:
        results = json.load(f)

    if results["decision"] != "promote_v2":
        print("V2 does not qualify. Keeping V1.")
        return

    tracking_uri = config["mlflow"]["tracking_uri"]
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    registered_name = config["mlflow"]["registered_model_name"]

    # Save the model artifact locally inside the repository.
    model = joblib.load(root / "models/model_v2.joblib")
    artifact_path = root / "mlruns_v2_artifacts"

    if artifact_path.exists():
        raise FileExistsError(
            f"{artifact_path} already exists. "
            "Inspect it before proceeding; do not overwrite it."
        )

    mlflow.sklearn.save_model(
        sk_model=model,
        path=str(artifact_path),
        serialization_format="cloudpickle"
    )

    # Log metrics in the existing experiment without writing artifacts there.
    experiment = client.get_experiment_by_name(
        config["mlflow"]["experiment_name"]
    )

    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        run_name="v2_retraining"
    ) as run:
        mlflow.log_params({
            "model_name": "ridge_alpha_1",
            "model_stage": "v2",
            "training_samples": results["training_rows"],
            "check_samples": results["check_rows"]
        })

        mlflow.log_metrics({
            "v1_mae_on_check": results["v1_mae_on_check"],
            "v2_mae_on_check": results["v2_mae_on_check"]
        })

        mlflow.set_tag("promotion_decision", "promote_v2")
        run_id = run.info.run_id

    # Register the locally saved model as a new version.
    new_version = client.create_model_version(
        name=registered_name,
        source=artifact_path.as_uri(),
        run_id=run_id
    )

    if new_version.status != "READY":
        raise RuntimeError(
            f"V2 registration status: {new_version.status}. "
            "Champion alias was not changed."
        )

    # Change champion only after successful registration.
    client.set_registered_model_alias(
        registered_name,
        "champion",
        str(new_version.version)
    )

    print("V2 registered successfully.")
    print("New version:", new_version.version)
    print("Champion alias:", new_version.version)


if __name__ == "__main__":
    promote_v2()
