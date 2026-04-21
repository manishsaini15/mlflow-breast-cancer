import pandas as pd
import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(test_size=0.2, random_state=42):
    """
    Load, preprocess, and split the breast cancer dataset.
    Returns scaled train-test splits.
    """

    # Load dataset
    data = load_breast_cancer()

    # Create DataFrame
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target

    # -----------------------------
    # Feature Engineering
    # -----------------------------
    df["mean_area_log"] = np.log1p(df["mean area"])
    df["radius_area_ratio"] = df["mean radius"] / (df["mean area"] + 1)

    # -----------------------------
    # Split features & target
    # -----------------------------
    X = df.drop(columns=["target"])
    y = df["target"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # -----------------------------
    # Scaling
    # -----------------------------
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test