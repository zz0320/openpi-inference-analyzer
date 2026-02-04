"""
Statistical utilities for OpenPI Inference Analyzer.
"""

import numpy as np
from typing import Dict, List, Optional, Union


def compute_mse(
    predictions: np.ndarray,
    targets: np.ndarray,
    axis: Optional[Union[int, tuple]] = None
) -> Union[float, np.ndarray]:
    """
    Compute Mean Squared Error.
    
    Args:
        predictions: Predicted values
        targets: Target/ground truth values
        axis: Axis along which to compute MSE
        
    Returns:
        MSE value(s)
    """
    return np.mean((predictions - targets) ** 2, axis=axis)


def compute_rmse(
    predictions: np.ndarray,
    targets: np.ndarray,
    axis: Optional[Union[int, tuple]] = None
) -> Union[float, np.ndarray]:
    """
    Compute Root Mean Squared Error.
    
    Args:
        predictions: Predicted values
        targets: Target/ground truth values
        axis: Axis along which to compute RMSE
        
    Returns:
        RMSE value(s)
    """
    return np.sqrt(compute_mse(predictions, targets, axis))


def compute_mae(
    predictions: np.ndarray,
    targets: np.ndarray,
    axis: Optional[Union[int, tuple]] = None
) -> Union[float, np.ndarray]:
    """
    Compute Mean Absolute Error.
    
    Args:
        predictions: Predicted values
        targets: Target/ground truth values
        axis: Axis along which to compute MAE
        
    Returns:
        MAE value(s)
    """
    return np.mean(np.abs(predictions - targets), axis=axis)


def compute_statistics(data: np.ndarray) -> Dict[str, float]:
    """
    Compute comprehensive statistics for data.
    
    Args:
        data: Input data array
        
    Returns:
        Dictionary with statistics
    """
    return {
        'mean': float(np.mean(data)),
        'std': float(np.std(data)),
        'min': float(np.min(data)),
        'max': float(np.max(data)),
        'median': float(np.median(data)),
        'p25': float(np.percentile(data, 25)),
        'p75': float(np.percentile(data, 75)),
        'p95': float(np.percentile(data, 95)),
        'p99': float(np.percentile(data, 99)),
    }


def compute_correlation(data1: np.ndarray, data2: np.ndarray) -> float:
    """
    Compute Pearson correlation coefficient.
    
    Args:
        data1: First data array
        data2: Second data array
        
    Returns:
        Correlation coefficient
    """
    if data1.size == 0 or data2.size == 0:
        return 0.0
    return float(np.corrcoef(data1.flatten(), data2.flatten())[0, 1])


def compute_jitter(data: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Compute jitter (acceleration magnitude) from time series data.
    
    Args:
        data: Time series data (time x dimensions)
        axis: Time axis
        
    Returns:
        Jitter values per dimension
    """
    velocity = np.diff(data, axis=axis)
    acceleration = np.diff(velocity, axis=axis)
    return np.mean(np.abs(acceleration), axis=axis)


def compute_tracking_error(
    states: np.ndarray,
    actions: np.ndarray
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Compute tracking error between states and actions.
    
    Assumes state[t+1] should follow action[t] for position control.
    
    Args:
        states: State trajectory (time x dimensions)
        actions: Action trajectory (time x dimensions)
        
    Returns:
        Dictionary with tracking error metrics
    """
    # Ensure compatible dimensions
    common_dim = min(states.shape[1], actions.shape[1])
    state_next = states[1:, :common_dim]
    action_prev = actions[:-1, :common_dim]
    
    error = state_next - action_prev
    
    return {
        'total_mse': float(np.mean(error ** 2)),
        'total_rmse': float(np.sqrt(np.mean(error ** 2))),
        'mse_per_dim': np.mean(error ** 2, axis=0),
        'rmse_per_dim': np.sqrt(np.mean(error ** 2, axis=0)),
        'mean_error_per_dim': np.mean(error, axis=0),
        'std_error_per_dim': np.std(error, axis=0),
    }


def compute_action_chunk_stats(
    action_chunks: np.ndarray
) -> Dict[str, Union[float, np.ndarray]]:
    """
    Compute statistics for action chunks.
    
    Args:
        action_chunks: Action chunk array (n_chunks, chunk_size, action_dim)
        
    Returns:
        Dictionary with action chunk statistics
    """
    if len(action_chunks.shape) != 3:
        raise ValueError(f"Expected 3D array, got shape {action_chunks.shape}")
    
    n_chunks, chunk_size, action_dim = action_chunks.shape
    
    # Compute inter-chunk consistency (how similar are consecutive chunks at the same step)
    chunk_diffs = []
    for i in range(n_chunks - 1):
        # Compare overlapping regions
        overlap_start = 1  # Skip first step of next chunk
        diff = action_chunks[i+1, :chunk_size-overlap_start, :] - action_chunks[i, overlap_start:, :]
        chunk_diffs.append(diff)
    
    if chunk_diffs:
        all_diffs = np.concatenate(chunk_diffs, axis=0)
        inter_chunk_mse = float(np.mean(all_diffs ** 2))
    else:
        inter_chunk_mse = 0.0
    
    return {
        'n_chunks': n_chunks,
        'chunk_size': chunk_size,
        'action_dim': action_dim,
        'mean_per_dim': np.mean(action_chunks, axis=(0, 1)),
        'std_per_dim': np.std(action_chunks, axis=(0, 1)),
        'inter_chunk_mse': inter_chunk_mse,
    }
