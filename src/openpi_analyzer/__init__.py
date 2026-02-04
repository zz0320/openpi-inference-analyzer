"""
OpenPI Inference Analyzer

A toolkit for analyzing and validating OpenPI model inference results.
Adapted from LeRobot Inference Analyzer.

Main components:
- InferenceLogAnalyzer: Analyze inference session logs
- SessionDatasetComparator: Compare session with dataset using four experiments
"""

from .inference_validation import InferenceLogAnalyzer
from .compare_session_dataset import SessionDatasetComparator
from .constants import (
    STATE_NAMES,
    ACTION_NAMES_22,
    ACTION_NAMES_25,
    DIM_GROUPS,
    CAMERA_NAMES,
    PLOT_COLORS,
    CHASSIS_MEAN,
    OPENPI_CONFIG
)

__version__ = "0.1.0"
__author__ = "OpenPI Inference Analyzer Team"

__all__ = [
    'InferenceLogAnalyzer',
    'SessionDatasetComparator',
    'STATE_NAMES',
    'ACTION_NAMES_22',
    'ACTION_NAMES_25',
    'DIM_GROUPS',
    'CAMERA_NAMES',
    'PLOT_COLORS',
    'CHASSIS_MEAN',
    'OPENPI_CONFIG',
]
