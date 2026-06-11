"""Module for data preparation and handling."""

import logging

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

RANDOM_SEED = 42


def prepare_data(
    n_samples: int = 600,
    n_features: int = 6,
    n_informative: int = 4,
    n_redundant: int = 1,
    test_size: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Prepare synthetic dataset for classification task.

    Args:
        n_samples: Number of samples to generate
        n_features: Number of features
        n_informative: Number of informative features
        n_redundant: Number of redundant features
        test_size: Proportion of data to use for testing

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, y_train, y_test, data_frame)
    """
    logger.info("Generating synthetic dataset")
    x, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_classes=2,
        random_state=RANDOM_SEED,
    )

    columns = [f"feature_{i}" for i in range(x.shape[1])]
    data = pd.DataFrame(x, columns=columns)
    data["target"] = y
    logger.info("Created DataFrame: %s rows, %s columns", data.shape[0], data.shape[1])

    logger.info("Splitting data into train and test sets")
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=RANDOM_SEED,
        stratify=y,
    )

    logger.info("Scaling features with StandardScaler")
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    logger.info(
        "Data ready: train=%s samples, test=%s samples",
        x_train_scaled.shape[0],
        x_test_scaled.shape[0],
    )

    return x_train_scaled, x_test_scaled, y_train, y_test, data
