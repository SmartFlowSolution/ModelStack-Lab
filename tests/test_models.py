"""Tests for the models module."""

import pytest
import numpy as np
import torch

from models import train_scikit_learn, train_keras, train_pytorch, TorchClassifier


@pytest.fixture
def sample_data():
    """Create sample training and testing data."""
    np.random.seed(42)
    torch.manual_seed(42)

    n_train = 100
    n_test = 30
    n_features = 6

    x_train = np.random.randn(n_train, n_features).astype(np.float32)
    x_test = np.random.randn(n_test, n_features).astype(np.float32)
    y_train = np.random.randint(0, 2, n_train)
    y_test = np.random.randint(0, 2, n_test)

    return x_train, x_test, y_train, y_test


class TestTrainScikitLearn:
    """Test cases for train_scikit_learn function."""

    def test_train_scikit_learn_returns_dict(self, sample_data):
        """Test that function returns a dictionary."""
        x_train, x_test, y_train, y_test = sample_data
        result = train_scikit_learn(x_train, x_test, y_train, y_test)

        assert isinstance(result, dict)

    def test_train_scikit_learn_returns_accuracy(self, sample_data):
        """Test that result contains accuracy."""
        x_train, x_test, y_train, y_test = sample_data
        result = train_scikit_learn(x_train, x_test, y_train, y_test)

        assert "accuracy" in result
        assert isinstance(result["accuracy"], (float, np.floating))
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_train_scikit_learn_returns_report(self, sample_data):
        """Test that result contains classification report."""
        x_train, x_test, y_train, y_test = sample_data
        result = train_scikit_learn(x_train, x_test, y_train, y_test)

        assert "report" in result
        assert isinstance(result["report"], str)
        assert len(result["report"]) > 0

    def test_train_scikit_learn_with_different_sizes(self):
        """Test train_scikit_learn with different data sizes."""
        np.random.seed(42)

        x_train = np.random.randn(50, 4).astype(np.float32)
        x_test = np.random.randn(20, 4).astype(np.float32)
        y_train = np.random.randint(0, 2, 50)
        y_test = np.random.randint(0, 2, 20)

        result = train_scikit_learn(x_train, x_test, y_train, y_test)
        assert "accuracy" in result
        assert 0.0 <= result["accuracy"] <= 1.0


class TestTrainKeras:
    """Test cases for train_keras function."""

    def test_train_keras_returns_dict(self, sample_data):
        """Test that function returns a dictionary."""
        x_train, x_test, y_train, y_test = sample_data
        result = train_keras(x_train, x_test, y_train, y_test, epochs=2)

        assert isinstance(result, dict)

    def test_train_keras_returns_loss_and_accuracy(self, sample_data):
        """Test that result contains loss and accuracy."""
        x_train, x_test, y_train, y_test = sample_data
        result = train_keras(x_train, x_test, y_train, y_test, epochs=2)

        assert "loss" in result
        assert "accuracy" in result
        assert isinstance(result["loss"], (float, np.floating))
        assert isinstance(result["accuracy"], (float, np.floating))
        assert 0.0 <= result["accuracy"] <= 1.0
        assert result["loss"] >= 0.0

    def test_train_keras_with_different_epochs(self, sample_data):
        """Test train_keras with different epoch counts."""
        x_train, x_test, y_train, y_test = sample_data

        result_1_epoch = train_keras(x_train, x_test, y_train, y_test, epochs=1)
        result_5_epochs = train_keras(x_train, x_test, y_train, y_test, epochs=5)

        assert "accuracy" in result_1_epoch
        assert "accuracy" in result_5_epochs

    def test_train_keras_with_small_data(self):
        """Test train_keras with small dataset."""
        np.random.seed(42)

        x_train = np.random.randn(20, 4).astype(np.float32)
        x_test = np.random.randn(10, 4).astype(np.float32)
        y_train = np.random.randint(0, 2, 20)
        y_test = np.random.randint(0, 2, 10)

        result = train_keras(x_train, x_test, y_train, y_test, epochs=1)
        assert "accuracy" in result


class TestTorchClassifier:
    """Test cases for TorchClassifier class."""

    def test_torch_classifier_initialization(self):
        """Test TorchClassifier initialization."""
        input_size = 6
        model = TorchClassifier(input_size=input_size)

        assert isinstance(model, torch.nn.Module)

    def test_torch_classifier_forward_pass(self):
        """Test forward pass through TorchClassifier."""
        input_size = 6
        batch_size = 10
        model = TorchClassifier(input_size=input_size)

        x = torch.randn(batch_size, input_size)
        output = model(x)

        assert output.shape == (batch_size, 1)
        assert torch.all((output >= 0) & (output <= 1))

    def test_torch_classifier_output_range(self):
        """Test that TorchClassifier output is in valid range [0, 1]."""
        input_size = 6
        model = TorchClassifier(input_size=input_size)

        for _ in range(5):
            x = torch.randn(20, input_size)
            output = model(x)
            assert torch.all(output >= 0.0)
            assert torch.all(output <= 1.0)

    def test_torch_classifier_batch_independence(self):
        """Test that batch size doesn't affect single sample output shape."""
        input_size = 6
        model = TorchClassifier(input_size=input_size)

        x_single = torch.randn(1, input_size)
        x_batch = torch.randn(10, input_size)

        output_single = model(x_single)
        output_batch = model(x_batch)

        assert output_single.shape == (1, 1)
        assert output_batch.shape == (10, 1)


class TestTrainPyTorch:
    """Test cases for train_pytorch function."""

    def test_train_pytorch_returns_dict(self, sample_data):
        """Test that function returns a dictionary."""
        x_train, x_test, y_train, y_test = sample_data
        result = train_pytorch(x_train, x_test, y_train, y_test, epochs=5)

        assert isinstance(result, dict)

    def test_train_pytorch_returns_accuracy(self, sample_data):
        """Test that result contains accuracy."""
        x_train, x_test, y_train, y_test = sample_data
        result = train_pytorch(x_train, x_test, y_train, y_test, epochs=5)

        assert "accuracy" in result
        assert isinstance(result["accuracy"], (float, np.floating))
        assert 0.0 <= result["accuracy"] <= 1.0

    def test_train_pytorch_with_different_epochs(self, sample_data):
        """Test train_pytorch with different epoch counts."""
        x_train, x_test, y_train, y_test = sample_data

        result_5_epochs = train_pytorch(x_train, x_test, y_train, y_test, epochs=5)
        result_10_epochs = train_pytorch(x_train, x_test, y_train, y_test, epochs=10)

        assert "accuracy" in result_5_epochs
        assert "accuracy" in result_10_epochs

    def test_train_pytorch_with_small_data(self):
        """Test train_pytorch with small dataset."""
        np.random.seed(42)
        torch.manual_seed(42)

        x_train = np.random.randn(20, 4).astype(np.float32)
        x_test = np.random.randn(10, 4).astype(np.float32)
        y_train = np.random.randint(0, 2, 20)
        y_test = np.random.randint(0, 2, 10)

        result = train_pytorch(x_train, x_test, y_train, y_test, epochs=5)
        assert "accuracy" in result
        assert 0.0 <= result["accuracy"] <= 1.0
