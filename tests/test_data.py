"""Tests for the data module."""

import numpy as np
import pandas as pd

from data import prepare_data


class TestPrepareData:
    """Test cases for prepare_data function."""

    def test_prepare_data_returns_correct_types(self):
        """Test that prepare_data returns correct data types."""
        x_train, x_test, y_train, y_test, data = prepare_data()

        assert isinstance(x_train, np.ndarray)
        assert isinstance(x_test, np.ndarray)
        assert isinstance(y_train, np.ndarray)
        assert isinstance(y_test, np.ndarray)
        assert isinstance(data, pd.DataFrame)

    def test_prepare_data_dimensions(self):
        """Test that data has expected dimensions."""
        n_samples = 600
        n_features = 6
        test_size = 0.25

        x_train, x_test, y_train, y_test, data = prepare_data(
            n_samples=n_samples,
            n_features=n_features,
            test_size=test_size,
        )

        assert x_train.shape[1] == n_features
        assert x_test.shape[1] == n_features

        assert y_train.shape[0] == x_train.shape[0]
        assert y_test.shape[0] == x_test.shape[0]

        total_samples = x_train.shape[0] + x_test.shape[0]
        assert total_samples == n_samples
        assert abs(x_test.shape[0] / total_samples - test_size) < 0.01

    def test_prepare_data_dataframe_structure(self):
        """Test that returned DataFrame has correct structure."""
        n_features = 6
        x_train, x_test, y_train, y_test, data = prepare_data(n_features=n_features)

        expected_columns = [f"feature_{i}" for i in range(n_features)] + ["target"]
        assert list(data.columns) == expected_columns

        assert data.shape[1] == n_features + 1

    def test_prepare_data_target_values(self):
        """Test that target column contains only 0 and 1."""
        x_train, x_test, y_train, y_test, data = prepare_data()

        assert set(data["target"].unique()) <= {0, 1}
        assert set(y_train) <= {0, 1}
        assert set(y_test) <= {0, 1}

    def test_prepare_data_reproducibility(self):
        """Test that data is reproducible with same random seed."""
        x_train_1, x_test_1, y_train_1, y_test_1, _ = prepare_data()
        x_train_2, x_test_2, y_train_2, y_test_2, _ = prepare_data()

        np.testing.assert_array_equal(x_train_1, x_train_2)
        np.testing.assert_array_equal(x_test_1, x_test_2)
        np.testing.assert_array_equal(y_train_1, y_train_2)
        np.testing.assert_array_equal(y_test_1, y_test_2)

    def test_prepare_data_no_nans(self):
        """Test that prepared data contains no NaN values."""
        x_train, x_test, y_train, y_test, data = prepare_data()

        assert not np.isnan(x_train).any()
        assert not np.isnan(x_test).any()
        assert not np.isnan(y_train).any()
        assert not np.isnan(y_test).any()
        assert not data.isna().any().any()

    def test_prepare_data_scaling(self):
        """Test that features are scaled (approximately normalized)."""
        x_train, x_test, y_train, y_test, data = prepare_data()

        train_mean = np.mean(x_train, axis=0)
        train_std = np.std(x_train, axis=0)

        np.testing.assert_array_almost_equal(train_mean, np.zeros(x_train.shape[1]), decimal=10)
        np.testing.assert_array_almost_equal(train_std, np.ones(x_train.shape[1]), decimal=1)

    def test_prepare_data_custom_parameters(self):
        """Test prepare_data with custom parameters."""
        n_samples = 200
        n_features = 8
        n_informative = 4
        n_redundant = 2
        test_size = 0.3

        x_train, x_test, y_train, y_test, data = prepare_data(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_redundant,
            test_size=test_size,
        )

        assert x_train.shape[0] + x_test.shape[0] == n_samples
        assert x_train.shape[1] == n_features
        assert x_test.shape[1] == n_features

    def test_prepare_data_stratification(self):
        """Test that train/test split maintains class balance (stratification)."""
        x_train, x_test, y_train, y_test, data = prepare_data()

        train_class_ratio = np.sum(y_train) / len(y_train)
        test_class_ratio = np.sum(y_test) / len(y_test)
        total_class_ratio = np.sum(np.concatenate([y_train, y_test])) / len(np.concatenate([y_train, y_test]))

        assert abs(train_class_ratio - test_class_ratio) < 0.1
        assert abs(train_class_ratio - total_class_ratio) < 0.1
