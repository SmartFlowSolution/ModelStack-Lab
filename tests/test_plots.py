"""Tests for the plots module."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from plots import save_plots


class TestSavePlots:
    """Test cases for save_plots function."""

    @pytest.fixture
    def sample_data(self):
        """Create sample DataFrame for testing."""
        np.random.seed(42)
        data = pd.DataFrame({
            "feature_0": np.random.randn(100),
            "feature_1": np.random.randn(100),
            "feature_2": np.random.randn(100),
            "feature_3": np.random.randn(100),
            "feature_4": np.random.randn(100),
            "feature_5": np.random.randn(100),
            "target": np.random.randint(0, 2, 100),
        })
        return data

    def test_save_plots_creates_output_directory(self, sample_data):
        """Test that save_plots creates output directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir) / "outputs"
            assert not output_dir.exists()

            save_plots(sample_data, output_dir)

            assert output_dir.exists()
            assert output_dir.is_dir()

    def test_save_plots_creates_scatterplot(self, sample_data):
        """Test that scatterplot file is created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            save_plots(sample_data, output_dir)

            scatterplot_path = output_dir / "scatterplot.png"
            assert scatterplot_path.exists()
            assert scatterplot_path.is_file()
            assert scatterplot_path.stat().st_size > 0

    def test_save_plots_creates_heatmap(self, sample_data):
        """Test that correlation heatmap file is created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            save_plots(sample_data, output_dir)

            heatmap_path = output_dir / "correlation_heatmap.png"
            assert heatmap_path.exists()
            assert heatmap_path.is_file()
            assert heatmap_path.stat().st_size > 0

    def test_save_plots_creates_all_files(self, sample_data):
        """Test that all expected plot files are created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            save_plots(sample_data, output_dir)

            files = list(output_dir.glob("*.png"))
            assert len(files) == 2
            assert any(f.name == "scatterplot.png" for f in files)
            assert any(f.name == "correlation_heatmap.png" for f in files)

    def test_save_plots_with_existing_directory(self, sample_data):
        """Test that save_plots works with existing directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            output_dir.mkdir(exist_ok=True)

            save_plots(sample_data, output_dir)

            assert (output_dir / "scatterplot.png").exists()
            assert (output_dir / "correlation_heatmap.png").exists()

    def test_save_plots_overwrites_existing_files(self, sample_data):
        """Test that save_plots overwrites existing plot files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            save_plots(sample_data, output_dir)

            sample_data.iloc[0, 0] = 999
            save_plots(sample_data, output_dir)

            assert (output_dir / "scatterplot.png").exists()

    def test_save_plots_handles_different_data_sizes(self):
        """Test that save_plots works with different dataset sizes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            small_data = pd.DataFrame({
                "feature_0": np.random.randn(10),
                "feature_1": np.random.randn(10),
                "target": np.random.randint(0, 2, 10),
            })
            save_plots(small_data, output_dir)
            assert (output_dir / "scatterplot.png").exists()

            large_data = pd.DataFrame({
                "feature_0": np.random.randn(1000),
                "feature_1": np.random.randn(1000),
                "target": np.random.randint(0, 2, 1000),
            })
            save_plots(large_data, output_dir)
            assert (output_dir / "scatterplot.png").exists()

    def test_save_plots_creates_valid_png_files(self, sample_data):
        """Test that created files are valid PNG files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            save_plots(sample_data, output_dir)

            png_magic = b'\x89PNG\r\n\x1a\n'

            for png_file in [output_dir / "scatterplot.png", output_dir / "correlation_heatmap.png"]:
                with open(png_file, "rb") as f:
                    header = f.read(8)
                    assert header == png_magic, f"{png_file.name} is not a valid PNG file"
