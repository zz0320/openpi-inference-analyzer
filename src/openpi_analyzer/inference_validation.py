#!/usr/bin/env python
"""
OpenPI Inference Log Analyzer

Analyzes inference session logs including:
- Action and state time series
- Inference latency statistics
- Action smoothness/jitter analysis
- State-action tracking error analysis
- Per-dimension visualizations

Adapted from LeRobot Inference Analyzer for OpenPI environment.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from PIL import Image

from .constants import (
    STATE_NAMES, ACTION_NAMES_22, ACTION_NAMES_25, DIM_GROUPS, 
    CAMERA_NAMES, PLOT_COLORS
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set font for plots
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


class InferenceLogAnalyzer:
    """Inference log analyzer for OpenPI sessions."""
    
    def __init__(
        self,
        log_path: str,
        output_dir: str = "./validation_results"
    ):
        """
        Initialize the analyzer.
        
        Args:
            log_path: Path to the inference session directory
            output_dir: Output directory for results
        """
        self.log_path = Path(log_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load data
        self._load_data()
        
        # Analysis results storage
        self.analysis_results = {}
    
    def _load_data(self):
        """Load inference log data."""
        logger.info(f"Loading inference log: {self.log_path}")
        
        # Load metadata
        metadata_path = self.log_path / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            logger.info(f"Session: {self.metadata.get('session_name', 'Unknown')}")
            logger.info(f"Checkpoint: {self.metadata.get('checkpoint_dir', 'Unknown')}")
            logger.info(f"Config: {self.metadata.get('config_name', 'Unknown')}")
            logger.info(f"Total frames: {self.metadata.get('total_frames', 'Unknown')}")
        else:
            self.metadata = {}
            logger.warning("metadata.json not found")
        
        # Load inference log
        log_file = self.log_path / "inference_log.jsonl"
        if not log_file.exists():
            raise FileNotFoundError(f"Inference log not found: {log_file}")
        
        self.frames = []
        with open(log_file, 'r') as f:
            for line in f:
                if line.strip():
                    self.frames.append(json.loads(line))
        
        logger.info(f"Loaded {len(self.frames)} frames")
        
        # Extract data as numpy arrays
        self._extract_arrays()
    
    def _extract_arrays(self):
        """Extract data as numpy arrays for analysis."""
        n_frames = len(self.frames)
        
        # Determine dimensions
        sample_frame = self.frames[0]
        self.state_dim = len(sample_frame['state'])
        self.action_dim = len(sample_frame['action'])
        self.raw_action_dim = len(sample_frame.get('raw_action', sample_frame['action']))
        
        logger.info(f"State dim: {self.state_dim}")
        logger.info(f"Action dim: {self.action_dim}")
        logger.info(f"Raw action dim: {self.raw_action_dim}")
        
        # Initialize arrays
        self.timestamps = np.zeros(n_frames)
        self.frame_indices = np.zeros(n_frames, dtype=int)
        self.states = np.zeros((n_frames, self.state_dim))
        self.actions = np.zeros((n_frames, self.action_dim))
        self.raw_actions = np.zeros((n_frames, self.raw_action_dim))
        self.latencies = np.zeros(n_frames)
        self.is_inference_frame = np.zeros(n_frames, dtype=bool)
        
        # Optional arrays
        has_filtered = sample_frame.get('filtered_action') is not None
        has_smoothed = sample_frame.get('smoothed_action') is not None
        
        if has_filtered:
            filtered_dim = len(sample_frame['filtered_action'])
            self.filtered_actions = np.zeros((n_frames, filtered_dim))
        else:
            self.filtered_actions = None
        
        if has_smoothed:
            smoothed_dim = len(sample_frame['smoothed_action'])
            self.smoothed_actions = np.zeros((n_frames, smoothed_dim))
        else:
            self.smoothed_actions = None
        
        # Fill arrays
        for i, frame in enumerate(self.frames):
            self.timestamps[i] = frame['timestamp']
            self.frame_indices[i] = frame['frame_index']
            self.states[i] = frame['state']
            self.actions[i] = frame['action']
            self.raw_actions[i] = frame.get('raw_action', frame['action'])
            self.latencies[i] = frame.get('latency_ms', 0)
            self.is_inference_frame[i] = frame.get('extra_info', {}).get('is_inference_frame', True)
            
            if has_filtered and frame.get('filtered_action') is not None:
                self.filtered_actions[i] = frame['filtered_action']
            
            if has_smoothed and frame.get('smoothed_action') is not None:
                self.smoothed_actions[i] = frame['smoothed_action']
        
        # Compute time differences
        self.time_diffs = np.diff(self.timestamps)
        self.fps_actual = 1.0 / self.time_diffs if len(self.time_diffs) > 0 else np.array([])
        
        # Set dimension names
        self.state_names = STATE_NAMES[:self.state_dim]
        self.action_names = ACTION_NAMES_22 if self.action_dim == 22 else ACTION_NAMES_25[:self.action_dim]
        self.raw_action_names = ACTION_NAMES_25[:self.raw_action_dim]
        
        logger.info(f"Inference frames: {np.sum(self.is_inference_frame)}")
        logger.info(f"Chunk replay frames: {np.sum(~self.is_inference_frame)}")
    
    def analyze_all(self) -> dict:
        """Run all analyses."""
        logger.info("Starting comprehensive analysis...")
        
        self._analyze_basic_stats()
        self._analyze_latency()
        self._analyze_smoothness()
        self._analyze_tracking()
        self._analyze_dimensions()
        
        logger.info("Analysis complete")
        return self.analysis_results
    
    def _analyze_basic_stats(self):
        """Basic statistics analysis."""
        logger.info("Computing basic statistics...")
        
        duration = self.timestamps[-1] - self.timestamps[0] if len(self.timestamps) > 1 else 0
        
        stats_result = {
            'total_frames': len(self.frames),
            'inference_frames': int(np.sum(self.is_inference_frame)),
            'chunk_replay_frames': int(np.sum(~self.is_inference_frame)),
            'duration_seconds': float(duration),
            'avg_fps': float(len(self.frames) / duration) if duration > 0 else 0,
            'fps_stats': {
                'mean': float(np.mean(self.fps_actual)) if len(self.fps_actual) > 0 else 0,
                'std': float(np.std(self.fps_actual)) if len(self.fps_actual) > 0 else 0,
                'min': float(np.min(self.fps_actual)) if len(self.fps_actual) > 0 else 0,
                'max': float(np.max(self.fps_actual)) if len(self.fps_actual) > 0 else 0
            },
            'config': self.metadata.get('config', {}),
            'prompt': self.metadata.get('default_prompt', 'Unknown'),
        }
        
        self.analysis_results['basic_stats'] = stats_result
        
        logger.info(f"  Total frames: {stats_result['total_frames']}")
        logger.info(f"  Duration: {stats_result['duration_seconds']:.2f}s")
        logger.info(f"  Avg FPS: {stats_result['avg_fps']:.2f}")
    
    def _analyze_latency(self):
        """Latency analysis."""
        logger.info("Analyzing inference latency...")
        
        inference_latencies = self.latencies[self.is_inference_frame]
        valid_latencies = inference_latencies[inference_latencies > 0.1]
        
        if len(valid_latencies) == 0:
            logger.warning("No valid latency data")
            self.analysis_results['latency'] = {'error': 'no valid latency data'}
            return
        
        latency_result = {
            'count': int(len(valid_latencies)),
            'mean_ms': float(np.mean(valid_latencies)),
            'std_ms': float(np.std(valid_latencies)),
            'min_ms': float(np.min(valid_latencies)),
            'max_ms': float(np.max(valid_latencies)),
            'median_ms': float(np.median(valid_latencies)),
            'p95_ms': float(np.percentile(valid_latencies, 95)),
            'p99_ms': float(np.percentile(valid_latencies, 99))
        }
        
        self.analysis_results['latency'] = latency_result
        
        logger.info(f"  Mean latency: {latency_result['mean_ms']:.2f}ms")
        logger.info(f"  Std latency: {latency_result['std_ms']:.2f}ms")
        logger.info(f"  P95 latency: {latency_result['p95_ms']:.2f}ms")
    
    def _analyze_smoothness(self):
        """Action smoothness analysis."""
        logger.info("Analyzing action smoothness...")
        
        action_velocity = np.diff(self.actions, axis=0)
        action_acceleration = np.diff(action_velocity, axis=0)
        
        jitter_per_dim = np.mean(np.abs(action_acceleration), axis=0)
        total_jitter = float(np.mean(jitter_per_dim))
        velocity_per_dim = np.mean(np.abs(action_velocity), axis=0)
        
        smoothness_result = {
            'total_jitter': total_jitter,
            'jitter_per_dim': {name: float(jitter_per_dim[i]) for i, name in enumerate(self.action_names)},
            'velocity_per_dim': {name: float(velocity_per_dim[i]) for i, name in enumerate(self.action_names)},
            'jitter_by_group': {}
        }
        
        for group_name, indices in DIM_GROUPS.items():
            valid_indices = [i for i in indices if i < self.action_dim]
            if valid_indices:
                group_jitter = float(np.mean(jitter_per_dim[valid_indices]))
                smoothness_result['jitter_by_group'][group_name] = group_jitter
        
        self.analysis_results['smoothness'] = smoothness_result
        
        logger.info(f"  Total jitter: {total_jitter:.6f}")
        for group, jitter in smoothness_result['jitter_by_group'].items():
            logger.info(f"  {group} jitter: {jitter:.6f}")
    
    def _analyze_tracking(self):
        """State-action tracking analysis."""
        logger.info("Analyzing state-action tracking...")
        
        common_dim = min(self.state_dim, self.action_dim, 22)
        
        state_next = self.states[1:, :common_dim]
        action_prev = self.actions[:-1, :common_dim]
        tracking_error = state_next - action_prev
        
        tracking_result = {
            'mean_error_per_dim': {},
            'rmse_per_dim': {},
            'error_by_group': {},
            'total_rmse': float(np.sqrt(np.mean(tracking_error ** 2)))
        }
        
        for i in range(common_dim):
            name = self.action_names[i] if i < len(self.action_names) else f"dim_{i}"
            tracking_result['mean_error_per_dim'][name] = float(np.mean(tracking_error[:, i]))
            tracking_result['rmse_per_dim'][name] = float(np.sqrt(np.mean(tracking_error[:, i] ** 2)))
        
        for group_name, indices in DIM_GROUPS.items():
            valid_indices = [i for i in indices if i < common_dim]
            if valid_indices:
                group_rmse = float(np.sqrt(np.mean(tracking_error[:, valid_indices] ** 2)))
                tracking_result['error_by_group'][group_name] = group_rmse
        
        self.analysis_results['tracking'] = tracking_result
        
        logger.info(f"  Total tracking RMSE: {tracking_result['total_rmse']:.6f}")
        for group, rmse in tracking_result['error_by_group'].items():
            logger.info(f"  {group} tracking RMSE: {rmse:.6f}")
    
    def _analyze_dimensions(self):
        """Per-dimension statistics."""
        logger.info("Analyzing per-dimension statistics...")
        
        dim_stats = {'state': {}, 'action': {}}
        
        for i, name in enumerate(self.state_names):
            dim_stats['state'][name] = {
                'mean': float(np.mean(self.states[:, i])),
                'std': float(np.std(self.states[:, i])),
                'min': float(np.min(self.states[:, i])),
                'max': float(np.max(self.states[:, i])),
                'range': float(np.max(self.states[:, i]) - np.min(self.states[:, i]))
            }
        
        for i, name in enumerate(self.action_names):
            dim_stats['action'][name] = {
                'mean': float(np.mean(self.actions[:, i])),
                'std': float(np.std(self.actions[:, i])),
                'min': float(np.min(self.actions[:, i])),
                'max': float(np.max(self.actions[:, i])),
                'range': float(np.max(self.actions[:, i]) - np.min(self.actions[:, i]))
            }
        
        self.analysis_results['dimension_stats'] = dim_stats
        logger.info(f"  Completed {len(dim_stats['state'])} state dimensions")
        logger.info(f"  Completed {len(dim_stats['action'])} action dimensions")
    
    def plot_all(self):
        """Generate all visualization plots."""
        logger.info("Generating visualizations...")
        
        self._plot_overview()
        self._plot_latency()
        self._plot_dimensions_comparison()
        self._plot_groups()
        self._plot_smoothness()
        self._plot_tracking()
        self._plot_individual_dimensions()
        self._plot_summary()
        
        logger.info(f"Plots saved to: {self.output_dir}")
    
    def _plot_overview(self):
        """Plot time series overview."""
        fig, axes = plt.subplots(4, 1, figsize=(16, 14))
        time_axis = self.timestamps - self.timestamps[0]
        
        # Left arm
        ax1 = axes[0]
        for i in range(min(7, self.state_dim)):
            ax1.plot(time_axis, self.states[:, i], label=f'state_{i}', alpha=0.7)
            if i < self.action_dim:
                ax1.plot(time_axis, self.actions[:, i], '--', label=f'action_{i}', alpha=0.5)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Value (rad)')
        ax1.set_title('Left Arm Joints: State vs Action')
        ax1.legend(loc='upper right', fontsize=7, ncol=2)
        ax1.grid(True, alpha=0.3)
        
        # Right arm
        ax2 = axes[1]
        for i in range(7, min(14, self.state_dim)):
            ax2.plot(time_axis, self.states[:, i], label=f'state_{i}', alpha=0.7)
            if i < self.action_dim:
                ax2.plot(time_axis, self.actions[:, i], '--', label=f'action_{i}', alpha=0.5)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Value (rad)')
        ax2.set_title('Right Arm Joints: State vs Action')
        ax2.legend(loc='upper right', fontsize=7, ncol=2)
        ax2.grid(True, alpha=0.3)
        
        # Gripper and Head
        ax3 = axes[2]
        if self.state_dim > 14:
            ax3.plot(time_axis, self.states[:, 14], 'b-', label='gripper_left_state', alpha=0.7)
        if self.action_dim > 14:
            ax3.plot(time_axis, self.actions[:, 14], 'b--', label='gripper_left_action', alpha=0.5)
        if self.state_dim > 15:
            ax3.plot(time_axis, self.states[:, 15], 'r-', label='gripper_right_state', alpha=0.7)
        if self.action_dim > 15:
            ax3.plot(time_axis, self.actions[:, 15], 'r--', label='gripper_right_action', alpha=0.5)
        if self.state_dim > 17:
            ax3.plot(time_axis, self.states[:, 16], 'g-', label='head_0_state', alpha=0.7)
            ax3.plot(time_axis, self.states[:, 17], 'm-', label='head_1_state', alpha=0.7)
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Value')
        ax3.set_title('Gripper and Head')
        ax3.legend(loc='upper right', fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        # FPS and Latency
        ax4 = axes[3]
        ax4_twin = ax4.twinx()
        
        if len(self.fps_actual) > 0:
            ax4.plot(time_axis[1:], self.fps_actual, 'b-', alpha=0.7, label='FPS')
            ax4.axhline(y=30, color='b', linestyle='--', alpha=0.5, label='Target 30 FPS')
        ax4.set_xlabel('Time (s)')
        ax4.set_ylabel('FPS', color='b')
        ax4.tick_params(axis='y', labelcolor='b')
        
        inference_times = time_axis[self.is_inference_frame]
        inference_latencies = self.latencies[self.is_inference_frame]
        ax4_twin.scatter(inference_times, inference_latencies, c='r', s=10, alpha=0.7, label='Latency (ms)')
        ax4_twin.set_ylabel('Latency (ms)', color='r')
        ax4_twin.tick_params(axis='y', labelcolor='r')
        
        ax4.set_title('FPS and Inference Latency')
        ax4.legend(loc='upper left', fontsize=8)
        ax4_twin.legend(loc='upper right', fontsize=8)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'overview.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_latency(self):
        """Plot latency analysis."""
        inference_latencies = self.latencies[self.is_inference_frame]
        valid_latencies = inference_latencies[inference_latencies > 0.1]
        
        if len(valid_latencies) == 0:
            logger.warning("No valid latency data, skipping latency plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Distribution
        ax1 = axes[0, 0]
        ax1.hist(valid_latencies, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
        ax1.axvline(np.mean(valid_latencies), color='red', linestyle='--',
                   label=f'Mean: {np.mean(valid_latencies):.2f}ms')
        ax1.axvline(np.percentile(valid_latencies, 95), color='orange', linestyle='--',
                   label=f'P95: {np.percentile(valid_latencies, 95):.2f}ms')
        ax1.set_xlabel('Latency (ms)')
        ax1.set_ylabel('Count')
        ax1.set_title('Inference Latency Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Time series
        ax2 = axes[0, 1]
        inference_indices = np.where(self.is_inference_frame)[0]
        ax2.plot(inference_indices, valid_latencies, 'b-', alpha=0.7)
        ax2.fill_between(inference_indices, 0, valid_latencies, alpha=0.3)
        ax2.axhline(np.mean(valid_latencies), color='red', linestyle='--', alpha=0.7)
        ax2.set_xlabel('Frame Index')
        ax2.set_ylabel('Latency (ms)')
        ax2.set_title('Latency Over Time')
        ax2.grid(True, alpha=0.3)
        
        # CDF
        ax3 = axes[1, 0]
        sorted_latencies = np.sort(valid_latencies)
        cdf = np.arange(1, len(sorted_latencies) + 1) / len(sorted_latencies)
        ax3.plot(sorted_latencies, cdf, 'b-', linewidth=2)
        ax3.axhline(0.95, color='orange', linestyle='--', alpha=0.7, label='95%')
        ax3.axhline(0.99, color='red', linestyle='--', alpha=0.7, label='99%')
        ax3.set_xlabel('Latency (ms)')
        ax3.set_ylabel('CDF')
        ax3.set_title('Latency Cumulative Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Box plot with stats
        ax4 = axes[1, 1]
        bp = ax4.boxplot(valid_latencies, patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        
        stats_text = f"""
Latency Statistics:
- Count: {len(valid_latencies)}
- Mean: {np.mean(valid_latencies):.2f} ms
- Std: {np.std(valid_latencies):.2f} ms
- Min: {np.min(valid_latencies):.2f} ms
- Max: {np.max(valid_latencies):.2f} ms
- Median: {np.median(valid_latencies):.2f} ms
- P95: {np.percentile(valid_latencies, 95):.2f} ms
- P99: {np.percentile(valid_latencies, 99):.2f} ms
"""
        ax4.text(1.5, np.mean(valid_latencies), stats_text, fontsize=10,
                verticalalignment='center', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        ax4.set_ylabel('Latency (ms)')
        ax4.set_title('Latency Box Plot')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'latency_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_dimensions_comparison(self):
        """Plot state vs action comparison per dimension."""
        common_dim = min(self.state_dim, self.action_dim, 22)
        
        state_means = np.mean(self.states[:, :common_dim], axis=0)
        state_stds = np.std(self.states[:, :common_dim], axis=0)
        action_means = np.mean(self.actions[:, :common_dim], axis=0)
        action_stds = np.std(self.actions[:, :common_dim], axis=0)
        
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        
        x = np.arange(common_dim)
        width = 0.35
        
        ax1 = axes[0]
        ax1.bar(x - width/2, state_means, width, label='State Mean', color='steelblue', alpha=0.8)
        ax1.bar(x + width/2, action_means, width, label='Action Mean', color='coral', alpha=0.8)
        ax1.set_xlabel('Dimension')
        ax1.set_ylabel('Mean Value')
        ax1.set_title('State vs Action Mean per Dimension')
        ax1.set_xticks(x)
        ax1.set_xticklabels([self.action_names[i][:12] for i in range(common_dim)],
                          rotation=45, ha='right', fontsize=8)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        ax2 = axes[1]
        ax2.bar(x - width/2, state_stds, width, label='State Std', color='steelblue', alpha=0.8)
        ax2.bar(x + width/2, action_stds, width, label='Action Std', color='coral', alpha=0.8)
        ax2.set_xlabel('Dimension')
        ax2.set_ylabel('Standard Deviation')
        ax2.set_title('State vs Action Std per Dimension')
        ax2.set_xticks(x)
        ax2.set_xticklabels([self.action_names[i][:12] for i in range(common_dim)],
                          rotation=45, ha='right', fontsize=8)
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'dimensions_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_groups(self):
        """Plot group analysis."""
        time_axis = self.timestamps - self.timestamps[0]
        groups_to_plot = ['arm_left', 'arm_right', 'gripper', 'head', 'torso']
        
        for group_name in groups_to_plot:
            indices = DIM_GROUPS.get(group_name, [])
            valid_state_indices = [i for i in indices if i < self.state_dim]
            valid_action_indices = [i for i in indices if i < self.action_dim]
            
            if not valid_state_indices:
                continue
            
            n_dims = len(valid_state_indices)
            fig, axes = plt.subplots(n_dims, 1, figsize=(14, 3*n_dims))
            if n_dims == 1:
                axes = [axes]
            
            for i, (state_idx, action_idx) in enumerate(zip(valid_state_indices, valid_action_indices)):
                ax = axes[i]
                state_name = self.state_names[state_idx] if state_idx < len(self.state_names) else f"state_{state_idx}"
                
                ax.plot(time_axis, self.states[:, state_idx], 'b-', linewidth=1.5, alpha=0.8, label='State')
                ax.plot(time_axis, self.actions[:, action_idx], 'r--', linewidth=1.5, alpha=0.8, label='Action')
                
                error = self.states[:, state_idx] - self.actions[:, action_idx]
                ax.fill_between(time_axis, self.states[:, state_idx], self.actions[:, action_idx],
                               alpha=0.2, color='gray', label='Error')
                
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Value')
                ax.set_title(f'{state_name} (RMSE: {np.sqrt(np.mean(error**2)):.4f})')
                ax.legend(loc='upper right', fontsize=8)
                ax.grid(True, alpha=0.3)
            
            plt.suptitle(f'{group_name.upper()} Group Analysis', fontsize=14, fontweight='bold')
            plt.tight_layout(rect=[0, 0, 1, 0.97])
            plt.savefig(self.output_dir / f'group_{group_name}.png', dpi=150, bbox_inches='tight')
            plt.close()
    
    def _plot_smoothness(self):
        """Plot smoothness/jitter analysis."""
        action_velocity = np.diff(self.actions, axis=0)
        action_acceleration = np.diff(action_velocity, axis=0)
        jitter_per_dim = np.mean(np.abs(action_acceleration), axis=0)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        ax1 = axes[0, 0]
        x = np.arange(self.action_dim)
        colors = plt.cm.RdYlGn_r(jitter_per_dim / np.max(jitter_per_dim))
        ax1.bar(x, jitter_per_dim, color=colors, alpha=0.8)
        ax1.set_xlabel('Dimension')
        ax1.set_ylabel('Jitter (Mean |Acceleration|)')
        ax1.set_title('Jitter per Action Dimension')
        ax1.set_xticks(x)
        ax1.set_xticklabels([self.action_names[i][:10] for i in range(self.action_dim)],
                          rotation=45, ha='right', fontsize=7)
        ax1.axhline(np.mean(jitter_per_dim), color='red', linestyle='--',
                   label=f'Mean: {np.mean(jitter_per_dim):.6f}')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        ax2 = axes[0, 1]
        group_jitters = []
        group_names = []
        for group_name, indices in DIM_GROUPS.items():
            valid_indices = [i for i in indices if i < self.action_dim]
            if valid_indices:
                group_jitters.append(np.mean(jitter_per_dim[valid_indices]))
                group_names.append(group_name)
        
        if group_jitters:
            colors = plt.cm.RdYlGn_r(np.array(group_jitters) / max(group_jitters))
            ax2.barh(group_names, group_jitters, color=colors, alpha=0.8)
        ax2.set_xlabel('Jitter')
        ax2.set_ylabel('Group')
        ax2.set_title('Jitter by Joint Group')
        ax2.grid(axis='x', alpha=0.3)
        
        ax3 = axes[1, 0]
        max_jitter_dim = np.argmax(jitter_per_dim)
        time_axis = self.timestamps[2:] - self.timestamps[0]
        ax3.plot(time_axis, action_acceleration[:, max_jitter_dim], 'b-', alpha=0.7)
        ax3.fill_between(time_axis, 0, action_acceleration[:, max_jitter_dim], alpha=0.3)
        ax3.axhline(0, color='black', linestyle='-', alpha=0.5)
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Acceleration')
        ax3.set_title(f'Jitter Over Time ({self.action_names[max_jitter_dim]})')
        ax3.grid(True, alpha=0.3)
        
        ax4 = axes[1, 1]
        velocity_flat = action_velocity.flatten()
        ax4.hist(velocity_flat, bins=100, color='steelblue', alpha=0.7, edgecolor='none')
        ax4.axvline(np.mean(velocity_flat), color='red', linestyle='--',
                   label=f'Mean: {np.mean(velocity_flat):.6f}')
        ax4.set_xlabel('Velocity (Action Change per Frame)')
        ax4.set_ylabel('Count')
        ax4.set_title('Action Velocity Distribution (All Dimensions)')
        ax4.legend()
        ax4.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'smoothness_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_tracking(self):
        """Plot tracking error analysis."""
        common_dim = min(self.state_dim, self.action_dim, 22)
        
        state_next = self.states[1:, :common_dim]
        action_prev = self.actions[:-1, :common_dim]
        tracking_error = state_next - action_prev
        rmse_per_dim = np.sqrt(np.mean(tracking_error ** 2, axis=0))
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        ax1 = axes[0, 0]
        x = np.arange(common_dim)
        colors = plt.cm.RdYlGn_r(rmse_per_dim / np.max(rmse_per_dim))
        ax1.bar(x, rmse_per_dim, color=colors, alpha=0.8)
        ax1.set_xlabel('Dimension')
        ax1.set_ylabel('Tracking RMSE')
        ax1.set_title('Tracking Error (state[t+1] - action[t]) per Dimension')
        ax1.set_xticks(x)
        ax1.set_xticklabels([self.action_names[i][:10] for i in range(common_dim)],
                          rotation=45, ha='right', fontsize=7)
        ax1.axhline(np.mean(rmse_per_dim), color='red', linestyle='--',
                   label=f'Mean RMSE: {np.mean(rmse_per_dim):.6f}')
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        ax2 = axes[0, 1]
        error_flat = tracking_error.flatten()
        ax2.hist(error_flat, bins=100, color='steelblue', alpha=0.7, edgecolor='none', density=True)
        mu, std = np.mean(error_flat), np.std(error_flat)
        x_range = np.linspace(error_flat.min(), error_flat.max(), 100)
        ax2.plot(x_range, stats.norm.pdf(x_range, mu, std), 'r-', linewidth=2,
                label=f'Normal fit (μ={mu:.4f}, σ={std:.4f})')
        ax2.axvline(0, color='green', linestyle='--', alpha=0.7, label='Zero Error')
        ax2.set_xlabel('Tracking Error')
        ax2.set_ylabel('Density')
        ax2.set_title('Tracking Error Distribution')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        ax3 = axes[1, 0]
        time_axis = self.timestamps[1:] - self.timestamps[0]
        show_dims = [0, 7, 14, 16] if common_dim > 16 else list(range(min(4, common_dim)))
        for dim in show_dims:
            ax3.plot(time_axis, tracking_error[:, dim], alpha=0.7,
                    label=self.action_names[dim][:15])
        ax3.axhline(0, color='black', linestyle='-', alpha=0.5)
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Tracking Error')
        ax3.set_title('Tracking Error Over Time (Selected Dimensions)')
        ax3.legend(loc='upper right', fontsize=8)
        ax3.grid(True, alpha=0.3)
        
        ax4 = axes[1, 1]
        group_rmse = []
        group_names = []
        for group_name, indices in DIM_GROUPS.items():
            valid_indices = [i for i in indices if i < common_dim]
            if valid_indices:
                group_rmse.append(np.sqrt(np.mean(tracking_error[:, valid_indices] ** 2)))
                group_names.append(group_name)
        
        if group_rmse:
            colors = plt.cm.RdYlGn_r(np.array(group_rmse) / max(group_rmse))
            ax4.barh(group_names, group_rmse, color=colors, alpha=0.8)
        ax4.set_xlabel('Tracking RMSE')
        ax4.set_ylabel('Group')
        ax4.set_title('Tracking Error by Joint Group')
        ax4.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'tracking_analysis.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def _plot_individual_dimensions(self):
        """Generate detailed plots for each dimension."""
        dim_dir = self.output_dir / 'dimensions'
        dim_dir.mkdir(parents=True, exist_ok=True)
        
        time_axis = self.timestamps - self.timestamps[0]
        common_dim = min(self.state_dim, self.action_dim, 22)
        
        logger.info(f"Generating {common_dim} dimension plots...")
        
        for dim_idx in range(common_dim):
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            state_name = self.state_names[dim_idx] if dim_idx < len(self.state_names) else f"dim_{dim_idx}"
            
            state_data = self.states[:, dim_idx]
            action_data = self.actions[:, dim_idx]
            tracking_error = self.states[1:, dim_idx] - self.actions[:-1, dim_idx]
            
            # Time series
            ax1 = axes[0, 0]
            ax1.plot(time_axis, state_data, 'b-', linewidth=1.5, alpha=0.8, label='State')
            ax1.plot(time_axis, action_data, 'r--', linewidth=1.5, alpha=0.8, label='Action')
            ax1.fill_between(time_axis, state_data, action_data, alpha=0.2, color='gray')
            ax1.set_xlabel('Time (s)')
            ax1.set_ylabel('Value')
            ax1.set_title('State vs Action Over Time')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Scatter plot
            ax2 = axes[0, 1]
            ax2.scatter(state_data, action_data, alpha=0.3, s=10, c='steelblue')
            min_val = min(state_data.min(), action_data.min())
            max_val = max(state_data.max(), action_data.max())
            ax2.plot([min_val, max_val], [min_val, max_val], 'r-', linewidth=2, label='y=x')
            corr = np.corrcoef(state_data, action_data)[0, 1]
            ax2.set_xlabel('State')
            ax2.set_ylabel('Action')
            ax2.set_title(f'Scatter Plot (Corr: {corr:.4f})')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            ax2.set_aspect('equal', adjustable='box')
            
            # Tracking error
            ax3 = axes[1, 0]
            ax3.plot(time_axis[1:], tracking_error, 'b-', alpha=0.7)
            ax3.fill_between(time_axis[1:], 0, tracking_error, alpha=0.3)
            ax3.axhline(0, color='red', linestyle='-', alpha=0.5)
            ax3.axhline(np.mean(tracking_error), color='orange', linestyle='--',
                       label=f'Mean: {np.mean(tracking_error):.4f}')
            ax3.set_xlabel('Time (s)')
            ax3.set_ylabel('Tracking Error')
            ax3.set_title('Tracking Error (state[t+1] - action[t])')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Error distribution
            ax4 = axes[1, 1]
            ax4.hist(tracking_error, bins=50, color='steelblue', alpha=0.7, edgecolor='black', density=True)
            mu, std = np.mean(tracking_error), np.std(tracking_error)
            x_range = np.linspace(tracking_error.min(), tracking_error.max(), 100)
            ax4.plot(x_range, stats.norm.pdf(x_range, mu, std), 'r-', linewidth=2,
                    label=f'Normal (μ={mu:.4f}, σ={std:.4f})')
            ax4.axvline(0, color='green', linestyle='--', alpha=0.7)
            ax4.set_xlabel('Tracking Error')
            ax4.set_ylabel('Density')
            ax4.set_title('Error Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            rmse = np.sqrt(np.mean(tracking_error ** 2))
            plt.suptitle(f'Dimension {dim_idx}: {state_name}\nTracking RMSE: {rmse:.6f}',
                        fontsize=14, fontweight='bold')
            
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            
            safe_name = state_name.replace('/', '_').replace(' ', '_')
            fig.savefig(dim_dir / f'dim_{dim_idx:02d}_{safe_name}.png', dpi=150, bbox_inches='tight')
            plt.close(fig)
        
        logger.info(f"Dimension plots saved to: {dim_dir}")
    
    def _plot_summary(self):
        """Generate summary report plot."""
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        ax_title = fig.add_subplot(gs[0, :])
        ax_title.axis('off')
        
        basic_stats = self.analysis_results.get('basic_stats', {})
        latency_stats = self.analysis_results.get('latency', {})
        tracking_stats = self.analysis_results.get('tracking', {})
        smoothness_stats = self.analysis_results.get('smoothness', {})
        
        title_text = f"""
OpenPI Inference Log Analysis Report
{'='*60}
Session: {self.metadata.get('session_name', 'Unknown')}
Checkpoint: {self.metadata.get('checkpoint_dir', 'Unknown')}
Config: {self.metadata.get('config_name', 'Unknown')}
Prompt: {self.metadata.get('default_prompt', 'Unknown')}

Basic Statistics:
  - Total Frames: {basic_stats.get('total_frames', 'N/A')}
  - Inference Frames: {basic_stats.get('inference_frames', 'N/A')}
  - Duration: {basic_stats.get('duration_seconds', 0):.2f} seconds
  - Average FPS: {basic_stats.get('avg_fps', 0):.2f}

Latency Statistics:
  - Mean Latency: {latency_stats.get('mean_ms', 0):.2f} ms
  - P95 Latency: {latency_stats.get('p95_ms', 0):.2f} ms

Tracking Performance:
  - Total Tracking RMSE: {tracking_stats.get('total_rmse', 0):.6f}

Smoothness:
  - Total Jitter Index: {smoothness_stats.get('total_jitter', 0):.6f}
"""
        ax_title.text(0.5, 0.5, title_text, transform=ax_title.transAxes,
                     fontsize=11, verticalalignment='center', horizontalalignment='center',
                     fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Latency distribution
        ax_lat = fig.add_subplot(gs[1, 0])
        inference_latencies = self.latencies[self.is_inference_frame]
        valid_latencies = inference_latencies[inference_latencies > 0.1]
        if len(valid_latencies) > 0:
            ax_lat.hist(valid_latencies, bins=30, color='coral', alpha=0.7, edgecolor='black')
            ax_lat.axvline(np.mean(valid_latencies), color='red', linestyle='--')
        ax_lat.set_xlabel('Latency (ms)')
        ax_lat.set_ylabel('Count')
        ax_lat.set_title('Inference Latency Distribution')
        ax_lat.grid(axis='y', alpha=0.3)
        
        # Tracking error
        ax_track = fig.add_subplot(gs[1, 1])
        common_dim = min(self.state_dim, self.action_dim, 22)
        tracking_error = self.states[1:, :common_dim] - self.actions[:-1, :common_dim]
        rmse_per_dim = np.sqrt(np.mean(tracking_error ** 2, axis=0))
        ax_track.barh(range(common_dim), rmse_per_dim, color='steelblue', alpha=0.8)
        ax_track.set_xlabel('Tracking RMSE')
        ax_track.set_ylabel('Dimension')
        ax_track.set_title('Tracking Error per Dimension')
        ax_track.grid(axis='x', alpha=0.3)
        
        # Jitter
        ax_jitter = fig.add_subplot(gs[1, 2])
        action_velocity = np.diff(self.actions, axis=0)
        action_acceleration = np.diff(action_velocity, axis=0)
        jitter_per_dim = np.mean(np.abs(action_acceleration), axis=0)
        ax_jitter.barh(range(self.action_dim), jitter_per_dim, color='coral', alpha=0.8)
        ax_jitter.set_xlabel('Jitter')
        ax_jitter.set_ylabel('Dimension')
        ax_jitter.set_title('Jitter per Dimension')
        ax_jitter.grid(axis='x', alpha=0.3)
        
        # Trajectory
        ax_traj = fig.add_subplot(gs[2, :])
        time_axis = self.timestamps - self.timestamps[0]
        n_show = min(500, len(time_axis))
        show_dims = [0, 7, 14, 16] if self.action_dim > 16 else list(range(min(4, self.action_dim)))
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(show_dims)))
        for dim, color in zip(show_dims, colors):
            if dim < self.state_dim:
                ax_traj.plot(time_axis[:n_show], self.states[:n_show, dim],
                           color=color, linestyle='-', alpha=0.7,
                           label=f'{self.state_names[dim]} (State)')
            if dim < self.action_dim:
                ax_traj.plot(time_axis[:n_show], self.actions[:n_show, dim],
                           color=color, linestyle='--', alpha=0.7,
                           label=f'{self.action_names[dim]} (Action)')
        
        ax_traj.set_xlabel('Time (s)')
        ax_traj.set_ylabel('Value')
        ax_traj.set_title('Sample Trajectory Comparison')
        ax_traj.legend(loc='upper right', fontsize=7, ncol=2)
        ax_traj.grid(True, alpha=0.3)
        
        plt.savefig(self.output_dir / 'analysis_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def save_results(self):
        """Save analysis results."""
        results_dict = {
            'metadata': self.metadata,
            'analysis': self.analysis_results
        }
        
        with open(self.output_dir / 'analysis_results.json', 'w') as f:
            json.dump(results_dict, f, indent=2, ensure_ascii=False)
        
        np.savez(
            self.output_dir / 'raw_data.npz',
            timestamps=self.timestamps,
            frame_indices=self.frame_indices,
            states=self.states,
            actions=self.actions,
            raw_actions=self.raw_actions,
            latencies=self.latencies,
            is_inference_frame=self.is_inference_frame
        )
        
        logger.info(f"Results saved to: {self.output_dir}")
    
    def load_sample_images(self, num_samples: int = 4) -> List[Tuple[int, Dict[str, np.ndarray]]]:
        """Load sample frame images."""
        images_dir = self.log_path / "images"
        if not images_dir.exists():
            logger.warning("images directory not found")
            return []
        
        frames_with_images = [f for f in self.frames if f.get('image_paths')]
        
        if not frames_with_images:
            logger.warning("No frames with images found")
            return []
        
        indices = np.linspace(0, len(frames_with_images)-1, num_samples, dtype=int)
        
        samples = []
        for idx in indices:
            frame = frames_with_images[idx]
            frame_images = {}
            for cam_name, img_path in frame.get('image_paths', {}).items():
                full_path = self.log_path / img_path
                if full_path.exists():
                    try:
                        img = Image.open(full_path)
                        frame_images[cam_name] = np.array(img)
                    except Exception as e:
                        logger.warning(f"Failed to load image {full_path}: {e}")
            
            if frame_images:
                samples.append((frame['frame_index'], frame_images))
        
        return samples
    
    def plot_sample_images(self):
        """Plot sample images."""
        samples = self.load_sample_images(4)
        if not samples:
            logger.warning("No images to display")
            return
        
        fig, axes = plt.subplots(len(samples), 4, figsize=(16, 4*len(samples)))
        
        for row_idx, (frame_idx, images) in enumerate(samples):
            for col_idx, cam_name in enumerate(CAMERA_NAMES):
                ax = axes[row_idx, col_idx] if len(samples) > 1 else axes[col_idx]
                if cam_name in images:
                    ax.imshow(images[cam_name])
                    ax.set_title(f'Frame {frame_idx}: {cam_name}')
                else:
                    ax.text(0.5, 0.5, 'No Image', ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'Frame {frame_idx}: {cam_name}')
                ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'sample_images.png', dpi=150, bbox_inches='tight')
        plt.close()
        logger.info("Sample images saved")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='OpenPI Inference Log Analyzer')
    parser.add_argument('--log_path', type=str, required=True,
                       help='Path to inference session directory (containing inference_log.jsonl)')
    parser.add_argument('--output_dir', type=str, default='./validation_results',
                       help='Output directory')
    parser.add_argument('--skip_images', action='store_true',
                       help='Skip image loading and plotting')
    
    args = parser.parse_args()
    
    analyzer = InferenceLogAnalyzer(
        log_path=args.log_path,
        output_dir=args.output_dir
    )
    
    results = analyzer.analyze_all()
    analyzer.plot_all()
    
    if not args.skip_images:
        analyzer.plot_sample_images()
    
    analyzer.save_results()
    
    logger.info("Analysis complete!")
    
    print("\n" + "=" * 60)
    print("Analysis Summary")
    print("=" * 60)
    
    basic = results.get('basic_stats', {})
    print(f"Total frames: {basic.get('total_frames', 'N/A')}")
    print(f"Duration: {basic.get('duration_seconds', 0):.2f} seconds")
    print(f"Average FPS: {basic.get('avg_fps', 0):.2f}")
    
    latency = results.get('latency', {})
    if 'error' not in latency:
        print(f"Mean latency: {latency.get('mean_ms', 0):.2f} ms")
        print(f"P95 latency: {latency.get('p95_ms', 0):.2f} ms")
    
    tracking = results.get('tracking', {})
    print(f"Total tracking RMSE: {tracking.get('total_rmse', 0):.6f}")
    
    smoothness = results.get('smoothness', {})
    print(f"Total jitter index: {smoothness.get('total_jitter', 0):.6f}")
    
    print("=" * 60)


if __name__ == "__main__":
    main()
