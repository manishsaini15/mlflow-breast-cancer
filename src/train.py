# src/train.py

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def train_lr(params, X_train, y_train):
    model = LogisticRegression(C=params["C"], max_iter=1000)
    model.fit(X_train, y_train)
    return model


def train_rf(params, X_train, y_train):
    model = RandomForestClassifier(**params, random_state=42)
    model.fit(X_train, y_train)
    return model