"""Main module for running the ML pipeline."""

import logging
from pathlib import Path

from data import prepare_data
from models import train_keras, train_pytorch, train_scikit_learn
from plots import save_plots

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def main() -> None:
    """Run the complete ML pipeline."""
    logger.info("Starting program")

    x_train, x_test, y_train, y_test, data = prepare_data()

    print("First rows of data:")
    print(data.head())

    save_plots(data, OUTPUT_DIR)

    train_scikit_learn(x_train, x_test, y_train, y_test)
    train_keras(x_train, x_test, y_train, y_test)
    train_pytorch(x_train, x_test, y_train, y_test)

    print(f"\nPlots saved in: {OUTPUT_DIR}")
    logger.info("End of program")


if __name__ == "__main__":
    main()
