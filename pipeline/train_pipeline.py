# pipeline/train_pipeline.py

import mlflow
import mlflow.sklearn

from src.data import load_data
from src.train import train_lr, train_rf
from src.evaluate import evaluate
from src.config import LR_CONFIGS, RF_CONFIGS


def run_pipeline():

    # 🔥 Use SQLite instead of file backend
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("breast_cancer_c2")

    X_train, X_test, y_train, y_test = load_data()

    lr_run_ids = []
    rf_run_ids = []

    # =========================
    # Logistic Regression
    # =========================
    for i, config in enumerate(LR_CONFIGS):

        with mlflow.start_run(run_name=f"LR_v{i+1}") as run:

            model = train_lr(config, X_train, y_train)
            metrics = evaluate(model, X_test, y_test)

            mlflow.log_param("model", "LogisticRegression")
            mlflow.log_params(config)
            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(model, "model")

            lr_run_ids.append(run.info.run_id)

    # =========================
    # Random Forest
    # =========================
    for i, config in enumerate(RF_CONFIGS):

        with mlflow.start_run(run_name=f"RF_tuning_{i+1}") as run:

            model = train_rf(config, X_train, y_train)
            metrics = evaluate(model, X_test, y_test)

            mlflow.log_param("model", "RandomForest")
            mlflow.log_params(config)
            mlflow.log_metrics(metrics)

            mlflow.sklearn.log_model(model, "model")

            rf_run_ids.append(run.info.run_id)

    return lr_run_ids, rf_run_ids


if __name__ == "__main__":
    run_pipeline()