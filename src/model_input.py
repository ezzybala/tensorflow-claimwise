
import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "Density"
]

CATEGORICAL_FEATURES = [
    "VehBrand",
    "VehGas",
    "Area",
    "Region"
]

TARGET = "ClaimAmount"


def prepare_features(df, numeric_medians):

    features = {}

    # Numerical inputs
    numeric = df[NUMERIC_FEATURES].copy()

    numeric = numeric.fillna(numeric_medians)

    features["numeric_features"] = (
        numeric.to_numpy(dtype="float32")
    )

    # Categorical inputs
    for column in CATEGORICAL_FEATURES:

        values = (
            df[column]
            .fillna("[MISSING]")
            .astype(str)
            .to_numpy()
        )

        features[column] = values

    return features


def get_targets(df):

    return df[TARGET].to_numpy(
        dtype="float32"
    ).reshape(-1, 1)
