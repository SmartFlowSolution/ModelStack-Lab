"""Module for training and evaluating different ML models."""

import logging

import numpy as np
import torch
from keras import Sequential
from keras.layers import Dense, Input
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from torch import nn

logger = logging.getLogger(__name__)

RANDOM_SEED = 42


def train_scikit_learn(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Train and evaluate scikit-learn RandomForest model.

    Args:
        x_train: Training features
        x_test: Testing features
        y_train: Training labels
        y_test: Testing labels

    Returns:
        Dictionary with accuracy and classification report
    """
    logger.info("Training scikit-learn RandomForestClassifier")
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED)
    model.fit(x_train, y_train)

    logger.info("Computing predictions")
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions)

    print("\n=== scikit-learn ===")
    print(f"Accuracy: {accuracy:.3f}")
    print(report)

    return {"accuracy": accuracy, "report": report}


def train_keras(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 8,
) -> dict:
    """
    Train and evaluate Keras neural network model.

    Args:
        x_train: Training features
        x_test: Testing features
        y_train: Training labels
        y_test: Testing labels
        epochs: Number of training epochs

    Returns:
        Dictionary with loss and accuracy
    """
    logger.info("Building Keras model")
    model = Sequential(
        [
            Input(shape=(x_train.shape[1],)),
            Dense(16, activation="relu"),
            Dense(8, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    logger.info("Training for %s epochs", epochs)
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, verbose=0)

    logger.info("Running evaluation")
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

    print("\n=== Keras ===")
    print(f"Loss: {loss:.3f}")
    print(f"Accuracy: {accuracy:.3f}")

    return {"loss": loss, "accuracy": accuracy}


class TorchClassifier(nn.Module):
    """Simple PyTorch neural network for binary classification."""

    def __init__(self, input_size: int) -> None:
        """
        Initialize the model.

        Args:
            input_size: Number of input features
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        return self.layers(x)


def train_pytorch(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 60,
) -> dict:
    """
    Train and evaluate PyTorch neural network model.

    Args:
        x_train: Training features
        x_test: Testing features
        y_train: Training labels
        y_test: Testing labels
        epochs: Number of training epochs

    Returns:
        Dictionary with accuracy
    """
    logger.info("Preparing tensors for PyTorch")
    torch.manual_seed(RANDOM_SEED)

    x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32)
    x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32)

    model = TorchClassifier(input_size=x_train.shape[1])
    criterion = nn.BCELoss()
    learning_rate = 0.05

    logger.info("Training PyTorch model for %s epochs", epochs)
    for epoch in range(epochs):
        model.zero_grad()
        predictions = model(x_train_tensor)
        loss = criterion(predictions, y_train_tensor)
        loss.backward()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter -= learning_rate * parameter.grad

        if (epoch + 1) % 20 == 0:
            logger.info("Epoch %s/%s, loss=%.4f", epoch + 1, epochs, loss.item())

    logger.info("Computing accuracy")
    with torch.no_grad():
        predictions = model(x_test_tensor)
        predicted_classes = (predictions >= 0.5).float()
        accuracy = (predicted_classes == y_test_tensor).float().mean().item()

    print("\n=== PyTorch ===")
    print(f"Accuracy: {accuracy:.3f}")

    return {"accuracy": accuracy}
