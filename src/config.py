# src/config.py

LR_CONFIGS = [
    {"C": 1.0},
    {"C": 0.1},
    {"C": 0.25},
    {"C": 0.5},
    {"C": 0.75},
]

RF_CONFIGS = [
    {"n_estimators": 50, "max_depth": None},
    {"n_estimators": 100, "max_depth": None},

    {"n_estimators": 100, "max_depth": 5},
    {"n_estimators": 200, "max_depth": 5},

    {"n_estimators": 100, "max_depth": None, "min_samples_split": 5, "min_samples_leaf": 2},
    {"n_estimators": 200, "max_depth": None, "min_samples_split": 10, "min_samples_leaf": 4},

    {"n_estimators": 150, "max_depth": 10, "min_samples_split": 5, "min_samples_leaf": 2},
    {"n_estimators": 300, "max_depth": 10, "min_samples_split": 10, "min_samples_leaf": 4},

    {"n_estimators": 100, "max_depth": None, "max_features": "sqrt"},
    {"n_estimators": 200, "max_depth": None, "max_features": "log2"},

    {"n_estimators": 200, "max_depth": 3, "min_samples_split": 10, "min_samples_leaf": 5},
]