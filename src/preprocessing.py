
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.feature_schema import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)


def build_preprocessor():
    """
    Build the preprocessing pipeline for ClaimWise.

    Numerical features:
        - Replace missing values with the median.
        - Standardise the values.

    Categorical features:
        - Replace missing values with a missing category.
        - Apply one-hot encoding.
    """

    # Numerical transformations
    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Categorical transformations
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    # Combine both pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES
            )
        ],
        remainder="drop"
    )

    return preprocessor


def fit_preprocessor(preprocessor, X_train):
    """
    Learn preprocessing parameters from training data only.
    """
    return preprocessor.fit_transform(X_train)


def transform_data(preprocessor, data):
    """
    Apply the already-fitted preprocessing pipeline.
    """
    return preprocessor.transform(data).astype(np.float32)
