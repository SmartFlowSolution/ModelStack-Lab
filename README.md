# ModelStack Lab

ModelStack Lab is a compact machine learning demo that runs the same synthetic
classification dataset through several popular Python tools. It creates basic
exploratory plots, trains a scikit-learn random forest, and compares it with
small neural networks built in Keras and PyTorch.

## Features

- Generates a reproducible binary classification dataset.
- Scales features with `StandardScaler`.
- Saves a scatter plot and correlation heatmap to `outputs/`.
- Trains and evaluates models with scikit-learn, Keras, and PyTorch.
- Includes pytest coverage for data preparation, plotting, and model helpers.
- Stores example output images in `docs/images/` for GitHub preview.

## Tech Stack

- NumPy
- pandas
- matplotlib
- seaborn
- scikit-learn
- Keras / TensorFlow
- PyTorch
- pytest

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The project was verified with Python 3.12.

## Run

```bash
python3 src/main.py
```

Generated plots are written to:

```text
outputs/
```

## Example Output

### Scatter Plot

![Scatter plot showing feature 0 versus feature 1 by target class](docs/images/scatterplot.png)

### Correlation Heatmap

![Correlation heatmap for generated dataset features](docs/images/correlation_heatmap.png)

## Project Structure

```text
nowyprojekt/
  LICENSE
  README.md
  docs/
    images/
      correlation_heatmap.png
      scatterplot.png
  requirements.txt
  src/
    main.py
    data.py
    plots.py
    models.py
  tests/
    test_data.py
    test_plots.py
    test_models.py
```

## Tests

```bash
pytest tests/ -v
```

## License

This project is licensed under the MIT License. See `LICENSE` for details.
