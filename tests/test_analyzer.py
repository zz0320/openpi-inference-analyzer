"""
Tests for OpenPI Inference Analyzer.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest


class TestStatistics:
    """Test statistical functions."""

    def test_compute_mse(self):
        from openpi_analyzer.utils.statistics import compute_mse

        pred = np.array([1.0, 2.0, 3.0])
        target = np.array([1.0, 2.0, 3.0])

        mse = compute_mse(pred, target)
        assert mse == 0.0

        pred = np.array([1.0, 2.0, 3.0])
        target = np.array([2.0, 3.0, 4.0])

        mse = compute_mse(pred, target)
        assert mse == 1.0

    def test_compute_rmse(self):
        from openpi_analyzer.utils.statistics import compute_rmse

        pred = np.array([1.0, 2.0, 3.0])
        target = np.array([2.0, 3.0, 4.0])

        rmse = compute_rmse(pred, target)
        assert rmse == 1.0

    def test_compute_jitter(self):
        from openpi_analyzer.utils.statistics import compute_jitter

        # Constant velocity should have zero jitter
        data = np.array([[1.0], [2.0], [3.0], [4.0]])
        jitter = compute_jitter(data)
        assert np.allclose(jitter, 0.0)

        # Varying velocity should have non-zero jitter
        data = np.array([[1.0], [2.0], [4.0], [5.0]])
        jitter = compute_jitter(data)
        assert jitter[0] > 0

    def test_compute_tracking_error(self):
        from openpi_analyzer.utils.statistics import compute_tracking_error

        # Perfect tracking
        states = np.array([[1.0], [2.0], [3.0]])
        actions = np.array([[2.0], [3.0], [4.0]])

        result = compute_tracking_error(states, actions)
        assert result['total_rmse'] == 0.0


class TestConstants:
    """Test constants module."""

    def test_state_names_length(self):
        from openpi_analyzer.constants import STATE_NAMES
        assert len(STATE_NAMES) == 25

    def test_action_names_22_length(self):
        from openpi_analyzer.constants import ACTION_NAMES_22
        assert len(ACTION_NAMES_22) == 22

    def test_dim_groups(self):
        from openpi_analyzer.constants import DIM_GROUPS

        assert 'arm_left' in DIM_GROUPS
        assert 'arm_right' in DIM_GROUPS
        assert 'gripper' in DIM_GROUPS
        assert 'head' in DIM_GROUPS
        assert 'torso' in DIM_GROUPS
        assert 'chassis' in DIM_GROUPS

        # Check arm dimensions
        assert len(DIM_GROUPS['arm_left']) == 7
        assert len(DIM_GROUPS['arm_right']) == 7

    def test_camera_names(self):
        from openpi_analyzer.constants import CAMERA_NAMES
        assert 'head' in CAMERA_NAMES
        assert 'torso' in CAMERA_NAMES
        assert 'wrist_left' in CAMERA_NAMES
        assert 'wrist_right' in CAMERA_NAMES


class TestInferenceLogAnalyzer:
    """Test InferenceLogAnalyzer class."""

    @pytest.fixture
    def mock_session_dir(self, tmp_path):
        """Create a mock session directory with test data."""
        session_dir = tmp_path / "test_session"
        session_dir.mkdir()

        # Create metadata
        metadata = {
            "session_name": "test_session",
            "checkpoint_dir": "/path/to/checkpoint",
            "config_name": "pi05_astribot_lora",
            "total_frames": 10
        }
        with open(session_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f)

        # Create inference log
        frames = []
        for i in range(10):
            frame = {
                "timestamp": 1000.0 + i * 0.033,
                "frame_index": i,
                "state": [0.1 * j for j in range(25)],
                "action": [0.1 * j + 0.01 for j in range(22)],
                "raw_action": [0.1 * j + 0.01 for j in range(25)],
                "latency_ms": 50.0 + np.random.randn() * 5,
                "extra_info": {"is_inference_frame": i % 5 == 0}
            }
            frames.append(frame)

        with open(session_dir / "inference_log.jsonl", 'w') as f:
            for frame in frames:
                f.write(json.dumps(frame) + "\n")

        return session_dir

    def test_load_data(self, mock_session_dir, tmp_path):
        """Test data loading."""
        from openpi_analyzer import InferenceLogAnalyzer

        output_dir = tmp_path / "output"
        analyzer = InferenceLogAnalyzer(
            log_path=str(mock_session_dir),
            output_dir=str(output_dir)
        )

        assert len(analyzer.frames) == 10
        assert analyzer.state_dim == 25
        assert analyzer.action_dim == 22

    def test_analyze_all(self, mock_session_dir, tmp_path):
        """Test full analysis."""
        from openpi_analyzer import InferenceLogAnalyzer

        output_dir = tmp_path / "output"
        analyzer = InferenceLogAnalyzer(
            log_path=str(mock_session_dir),
            output_dir=str(output_dir)
        )

        results = analyzer.analyze_all()

        assert 'basic_stats' in results
        assert 'latency' in results
        assert 'smoothness' in results
        assert 'tracking' in results
        assert 'dimension_stats' in results


class TestVisualization:
    """Test visualization functions."""

    def test_plot_trajectory(self, tmp_path):
        from openpi_analyzer.utils.visualization import plot_trajectory

        time = np.linspace(0, 1, 100)
        data = {
            'signal1': np.sin(2 * np.pi * time),
            'signal2': np.cos(2 * np.pi * time),
        }

        save_path = str(tmp_path / "test_trajectory.png")
        plot_trajectory(time, data, title="Test", save_path=save_path)

        assert Path(save_path).exists()

    def test_plot_comparison(self, tmp_path):
        from openpi_analyzer.utils.visualization import plot_comparison

        pred = np.random.randn(100)
        target = pred + np.random.randn(100) * 0.1

        save_path = str(tmp_path / "test_comparison.png")
        plot_comparison(pred, target, title="Test", save_path=save_path)

        assert Path(save_path).exists()

    def test_plot_bar_comparison(self, tmp_path):
        from openpi_analyzer.utils.visualization import plot_bar_comparison

        labels = ['A', 'B', 'C']
        values_dict = {
            'Group1': [1.0, 2.0, 3.0],
            'Group2': [1.5, 2.5, 3.5],
        }

        save_path = str(tmp_path / "test_bar.png")
        plot_bar_comparison(labels, values_dict, title="Test", save_path=save_path)

        assert Path(save_path).exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
