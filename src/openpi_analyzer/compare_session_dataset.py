#!/usr/bin/env python
"""
Session vs Dataset Inference Comparison Script (Multi-frame Analysis)

Experiment Design:
  1. Dataset State + Dataset Images → Prediction (Baseline/Ideal)
  2. Session State + Session Images → Prediction (Actual Inference)
  3. Dataset State + Session Images → Prediction (Image Effect)
  4. Session State + Dataset Images → Prediction (State Effect)

Then compare these predictions with Ground Truth to analyze
the impact of state and images on predictions.

Adapted from LeRobot Inference Analyzer for OpenPI environment.

Usage:
    python compare_session_dataset.py \
        --session_path /root/astribot_raw_datasets/session_2026-02-04_03-03-11 \
        --dataset_path /root/astribot_raw_datasets/astribot_lerobot_v2.1 \
        --checkpoint_dir /root/openpi/checkpoints/pi05_astribot_lora/astribot_lora_exp1/6000 \
        --config_name pi05_astribot_lora
"""

import argparse
import json
import logging
import os
import sys
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

# Add openpi to path
sys.path.insert(0, "/root/openpi")
sys.path.insert(0, "/root/openpi/src")

from .constants import (
    STATE_NAMES, ACTION_NAMES_22, ACTION_NAMES_25, DIM_GROUPS,
    CAMERA_NAMES, CHASSIS_MEAN, PLOT_COLORS
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SessionDatasetComparator:
    """Session vs Dataset Inference Comparator - Multi-frame Analysis with Four Experiments"""
    
    def __init__(
        self,
        session_path: str,
        dataset_path: str,
        checkpoint_dir: str,
        config_name: str = "pi05_astribot_lora",
        device: str = "cuda",
        output_dir: str = "./comparison_results",
        num_frames: int = 5,
        dataset_episode: int = 0
    ):
        """
        Initialize the comparator.
        
        Args:
            session_path: Path to inference session directory
            dataset_path: Path to LeRobot dataset
            checkpoint_dir: Path to OpenPI model checkpoint
            config_name: OpenPI config name (e.g., pi05_astribot_lora)
            device: Device to run inference (cuda/cpu)
            output_dir: Output directory for results
            num_frames: Number of frames to analyze
            dataset_episode: Dataset episode to use
        """
        self.session_path = Path(session_path)
        self.dataset_path = Path(dataset_path)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.config_name = config_name
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.num_frames = num_frames
        self.dataset_episode = dataset_episode
        
        # Load session data
        self._load_session_data()
        
        # Load OpenPI model
        self._load_model()
        
        # Load dataset
        self._load_dataset()
        
        # Parse action info
        self._parse_action_info()
        
        # Analyze session state statistics
        self._analyze_session_state()
    
    def _load_session_data(self):
        """Load session data."""
        logger.info(f"Loading Session data: {self.session_path}")
        
        # Load metadata
        metadata_path = self.session_path / "metadata.json"
        with open(metadata_path, 'r') as f:
            self.session_metadata = json.load(f)
        
        logger.info(f"Session checkpoint: {self.session_metadata.get('checkpoint_dir')}")
        logger.info(f"Session config: {self.session_metadata.get('config_name')}")
        
        # Load inference log
        log_path = self.session_path / "inference_log.jsonl"
        self.session_frames = []
        with open(log_path, 'r') as f:
            for line in f:
                if line.strip():
                    self.session_frames.append(json.loads(line))
        
        logger.info(f"Session frames: {len(self.session_frames)}")
        
        # Find inference frames (frames with images)
        self.inference_frames = [
            f for f in self.session_frames 
            if f.get('extra_info', {}).get('is_inference_frame', False)
        ]
        logger.info(f"Session inference frames: {len(self.inference_frames)}")
    
    def _load_model(self):
        """Load OpenPI model."""
        logger.info(f"Loading OpenPI model: {self.checkpoint_dir}")
        logger.info(f"Config: {self.config_name}")
        
        try:
            from openpi.training import config as _config
            from openpi.policies import policy_config
            
            # Get config
            self.config = _config.get_config(self.config_name)
            
            # Create policy
            self.policy = policy_config.create_trained_policy(
                self.config,
                str(self.checkpoint_dir)
            )
            
            logger.info("Model loaded successfully")
            
        except ImportError as e:
            logger.error(f"Failed to import OpenPI: {e}")
            logger.error("Please ensure OpenPI is installed and accessible")
            raise
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def _load_dataset(self):
        """Load LeRobot dataset."""
        logger.info(f"Loading dataset: {self.dataset_path}")
        
        try:
            # Try using datasets library for LeRobot format
            import pyarrow.parquet as pq
            
            # Load dataset info
            info_path = self.dataset_path / "meta" / "info.json"
            with open(info_path, 'r') as f:
                self.dataset_info = json.load(f)
            
            # Load episodes info
            episodes_path = self.dataset_path / "meta" / "episodes.jsonl"
            self.episodes = []
            with open(episodes_path, 'r') as f:
                for line in f:
                    if line.strip():
                        self.episodes.append(json.loads(line))
            
            logger.info(f"Dataset: {self.dataset_info.get('robot_type', 'Unknown')}")
            logger.info(f"Total episodes: {len(self.episodes)}")
            logger.info(f"Total frames: {self.dataset_info.get('total_frames', 'Unknown')}")
            
            # Load parquet data for the specified episode
            data_path = self.dataset_path / "data" / "chunk-000" / f"episode_{self.dataset_episode:06d}.parquet"
            if data_path.exists():
                self.episode_data = pq.read_table(data_path).to_pandas()
                logger.info(f"Loaded episode {self.dataset_episode}: {len(self.episode_data)} frames")
            else:
                logger.warning(f"Episode data not found: {data_path}")
                self.episode_data = None
                
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
    
    def _parse_action_info(self):
        """Parse action info from dataset."""
        info_path = self.dataset_path / "meta" / "info.json"
        with open(info_path, 'r') as f:
            info = json.load(f)
        
        self.action_info = info['features'].get('action', {})
        self.action_dim = self.action_info.get('shape', [25])[0]
        self.action_names = self.action_info.get('names', {}).get('axes', [])
        
        if not self.action_names:
            self.action_names = ACTION_NAMES_25[:self.action_dim]
        
        logger.info(f"Action dimension: {self.action_dim}")
    
    def _analyze_session_state(self):
        """Analyze session state statistics."""
        logger.info("Analyzing Session state statistics...")
        
        all_states = np.array([f['state'] for f in self.session_frames])
        
        self.session_state_stats = {
            'mean': np.mean(all_states, axis=0),
            'std': np.std(all_states, axis=0),
            'min': np.min(all_states, axis=0),
            'max': np.max(all_states, axis=0)
        }
        
        tiny_std_dims = np.where(self.session_state_stats['std'] < 1e-6)[0]
        if len(tiny_std_dims) > 0:
            logger.warning(f"  Found {len(tiny_std_dims)} dimensions with tiny std: {tiny_std_dims.tolist()}")
            for dim in tiny_std_dims:
                name = self.action_names[dim] if dim < len(self.action_names) else f"dim_{dim}"
                logger.warning(f"    {name} (dim {dim}): mean={self.session_state_stats['mean'][dim]:.6f}")
    
    def _load_session_images(self, frame: dict) -> Dict[str, np.ndarray]:
        """Load session images."""
        images = {}
        image_paths = frame.get('image_paths', {})
        
        for cam_name, rel_path in image_paths.items():
            img_path = self.session_path / rel_path
            if img_path.exists():
                img = Image.open(img_path).convert('RGB')
                img_array = np.array(img, dtype=np.uint8)
                images[f"observation.images.{cam_name}"] = img_array
                logger.debug(f"Loaded image {cam_name}: {img_array.shape}")
        
        return images
    
    def _load_dataset_images(self, frame_idx: int) -> Dict[str, np.ndarray]:
        """Load dataset images from video files using imageio (supports various codecs)."""
        images = {}

        for cam_name in CAMERA_NAMES:
            video_path = self.dataset_path / "videos" / "chunk-000" / f"observation.images.{cam_name}" / f"episode_{self.dataset_episode:06d}.mp4"
            if not video_path.exists():
                continue

            try:
                # Try imageio first (most compatible)
                import imageio.v3 as iio
                frame = iio.imread(str(video_path), index=frame_idx, plugin="pyav")
                images[f"observation.images.{cam_name}"] = frame
                logger.debug(f"Loaded dataset image {cam_name} with imageio: {frame.shape}")
            except Exception as e1:
                # Fallback to OpenCV
                try:
                    import cv2
                    cap = cv2.VideoCapture(str(video_path))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        images[f"observation.images.{cam_name}"] = frame_rgb
                        logger.debug(f"Loaded dataset image {cam_name} with OpenCV: {frame_rgb.shape}")
                except Exception as e2:
                    logger.warning(f"Failed to load {cam_name}: imageio error: {e1}, OpenCV error: {e2}")

        return images
    
    def _get_dataset_state(self, frame_idx: int) -> np.ndarray:
        """Get dataset state for a specific frame."""
        if self.episode_data is not None and frame_idx < len(self.episode_data):
            state = self.episode_data.iloc[frame_idx].get('observation.state')
            if state is not None:
                return np.array(state, dtype=np.float32)
        return None
    
    def _get_dataset_action(self, frame_idx: int, chunk_size: int = None) -> np.ndarray:
        """Get dataset action chunk (Ground Truth) starting from a specific frame.

        Args:
            frame_idx: Starting frame index
            chunk_size: Number of frames to include in the chunk (default: action_horizon from config)

        Returns:
            Action chunk of shape (chunk_size, action_dim)
        """
        if chunk_size is None:
            # Get action_horizon from config if available
            chunk_size = getattr(self.config.model, 'action_horizon', 50) if hasattr(self, 'config') else 50

        if self.episode_data is None:
            return None

        actions = []
        max_idx = len(self.episode_data)

        for i in range(chunk_size):
            idx = min(frame_idx + i, max_idx - 1)
            action = self.episode_data.iloc[idx].get('action')
            if action is not None:
                actions.append(np.array(action, dtype=np.float32))
            else:
                break

        if not actions:
            return None

        return np.stack(actions, axis=0)  # (chunk_size, action_dim)
    
    def _get_session_state(self, frame: dict) -> np.ndarray:
        """Get session state."""
        return np.array(frame.get('state', []), dtype=np.float32)
    
    def _build_observation(self, state: np.ndarray, images: Dict[str, np.ndarray], prompt: str = "") -> Dict[str, Any]:
        """Build observation dictionary for OpenPI policy."""
        obs = {
            'observation.state': state,
            'prompt': prompt
        }
        obs.update(images)
        return obs
    
    def predict_with_input(self, state: np.ndarray, images: Dict[str, np.ndarray], prompt: str = "") -> np.ndarray:
        """Run prediction with custom state and images."""
        obs = self._build_observation(state, images, prompt)
        
        try:
            # Run inference
            result = self.policy.infer(obs)
            pred_action = result.get('actions', result.get('action'))
            
            if isinstance(pred_action, torch.Tensor):
                pred_action = pred_action.cpu().numpy()
            
            return pred_action
            
        except Exception as e:
            logger.error(f"Prediction failed: {e}")
            raise
    
    def _save_input_images(self, session_frame: dict, dataset_frame_idx: int):
        """Save input images for comparison."""
        images_dir = self.output_dir / 'input_images'
        images_dir.mkdir(parents=True, exist_ok=True)
        
        # Save session images
        session_img_dir = images_dir / 'session'
        session_img_dir.mkdir(parents=True, exist_ok=True)
        
        image_paths = session_frame.get('image_paths', {})
        for cam_name, rel_path in image_paths.items():
            src_path = self.session_path / rel_path
            if src_path.exists():
                dst_path = session_img_dir / f'{cam_name}.jpg'
                shutil.copy(src_path, dst_path)
                logger.info(f"Saved Session image: {dst_path}")
        
        # Save dataset images
        dataset_img_dir = images_dir / 'dataset'
        dataset_img_dir.mkdir(parents=True, exist_ok=True)
        
        dataset_images = self._load_dataset_images(dataset_frame_idx)
        for key, img_array in dataset_images.items():
            cam_name = key.split('.')[-1]
            img = Image.fromarray(img_array)
            dst_path = dataset_img_dir / f'{cam_name}.jpg'
            img.save(dst_path, quality=95)
            logger.info(f"Saved Dataset image: {dst_path}")
        
        # Create comparison image
        self._create_image_comparison(session_img_dir, dataset_img_dir)
    
    def _create_image_comparison(self, session_dir: Path, dataset_dir: Path):
        """Create image comparison figure."""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle('Input Images Comparison: Session (Top) vs Dataset (Bottom)', fontsize=14)
        
        for idx, cam_name in enumerate(CAMERA_NAMES):
            # Session image
            session_img_path = session_dir / f'{cam_name}.jpg'
            if session_img_path.exists():
                img = Image.open(session_img_path)
                axes[0, idx].imshow(img)
                axes[0, idx].set_title(f'Session: {cam_name}', fontsize=11)
            else:
                axes[0, idx].text(0.5, 0.5, 'Not Found', ha='center', va='center')
                axes[0, idx].set_title(f'Session: {cam_name}', fontsize=11)
            axes[0, idx].axis('off')
            
            # Dataset image
            dataset_img_path = dataset_dir / f'{cam_name}.jpg'
            if dataset_img_path.exists():
                img = Image.open(dataset_img_path)
                axes[1, idx].imshow(img)
                axes[1, idx].set_title(f'Dataset: {cam_name}', fontsize=11)
            else:
                axes[1, idx].text(0.5, 0.5, 'Not Found', ha='center', va='center')
                axes[1, idx].set_title(f'Dataset: {cam_name}', fontsize=11)
            axes[1, idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'input_images_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Image comparison saved: {self.output_dir / 'input_images_comparison.png'}")
    
    def _fix_session_state(self, session_state: np.ndarray, dataset_state: np.ndarray) -> np.ndarray:
        """Fix session state with tiny std dimensions (chassis)."""
        fixed_state = session_state.copy()
        if len(fixed_state) > 22:
            fixed_state[22] = CHASSIS_MEAN[0]
            fixed_state[23] = CHASSIS_MEAN[1]
            fixed_state[24] = CHASSIS_MEAN[2]
        return fixed_state
    
    def compare_and_plot(self):
        """Execute comparison experiments and generate plots."""
        logger.info("=" * 70)
        logger.info("Starting Four Experiments Comparison (State vs Image Effect Analysis)")
        logger.info("=" * 70)
        
        # Select frames to analyze
        num_inference_frames = len(self.inference_frames)
        num_to_analyze = min(self.num_frames, num_inference_frames)
        
        if num_inference_frames > num_to_analyze:
            indices = np.linspace(0, num_inference_frames - 1, num_to_analyze, dtype=int)
        else:
            indices = np.arange(num_inference_frames)
        
        logger.info(f"Analyzing {len(indices)} frames (out of {num_inference_frames} inference frames)")
        
        # Collect results
        all_results = {
            'exp1_baseline': [],      # Dataset State + Dataset Images
            'exp2_session': [],       # Session State + Session Images
            'exp3_ds_state_sess_img': [],  # Dataset State + Session Images
            'exp4_sess_state_ds_img': [],  # Session State + Dataset Images
            'ground_truth': [],
            'session_recorded_action': [],
        }
        
        prompt = self.session_metadata.get('default_prompt', '')
        
        # Analyze each frame
        for i, frame_idx in enumerate(indices):
            session_frame = self.inference_frames[frame_idx]
            dataset_frame_idx = min(i, len(self.episode_data) - 1) if self.episode_data is not None else 0
            
            # Get states and images
            session_state = self._get_session_state(session_frame)
            session_images = self._load_session_images(session_frame)
            
            dataset_state = self._get_dataset_state(dataset_frame_idx)
            dataset_images = self._load_dataset_images(dataset_frame_idx)
            
            if dataset_state is None:
                logger.warning(f"Skipping frame {i}: dataset state not available")
                continue
            
            if i == 0:
                logger.info(f"\nFrame 0 details:")
                logger.info(f"  Session State shape: {session_state.shape}")
                logger.info(f"  Dataset State shape: {dataset_state.shape}")
                logger.info(f"  Session Images: {list(session_images.keys())}")
                logger.info(f"  Dataset Images: {list(dataset_images.keys())}")
                
                # Save first frame images
                self._save_input_images(session_frame, dataset_frame_idx)
            
            # Four experiments
            try:
                # Exp1: Dataset State + Dataset Images (Baseline)
                pred_1 = self.predict_with_input(dataset_state, dataset_images, prompt)
                
                # Exp2: Session State + Session Images (Actual Inference)
                pred_2 = self.predict_with_input(session_state, session_images, prompt)
                
                # Exp3: Dataset State + Session Images (Image Effect)
                pred_3 = self.predict_with_input(dataset_state, session_images, prompt)
                
                # Exp4: Session State + Dataset Images (State Effect)
                pred_4 = self.predict_with_input(session_state, dataset_images, prompt)
                
            except Exception as e:
                logger.warning(f"Skipping frame {i}: prediction failed - {e}")
                continue
            
            # Ground Truth - use same chunk_size as prediction
            chunk_size = pred_1.shape[0] if len(pred_1.shape) > 1 else 1
            gt_action = self._get_dataset_action(dataset_frame_idx, chunk_size=chunk_size)
            if gt_action is None:
                gt_action = pred_1.copy()
            
            # Session recorded action
            session_action = np.array(session_frame.get('action', []))
            
            all_results['exp1_baseline'].append(pred_1)
            all_results['exp2_session'].append(pred_2)
            all_results['exp3_ds_state_sess_img'].append(pred_3)
            all_results['exp4_sess_state_ds_img'].append(pred_4)
            all_results['ground_truth'].append(gt_action)
            all_results['session_recorded_action'].append(session_action)
            
            if (i + 1) % 5 == 0 or i == len(indices) - 1:
                logger.info(f"  Processed {i + 1}/{len(indices)} frames")
        
        if not all_results['exp1_baseline']:
            logger.error("No valid results collected")
            return {}
        
        # Process results
        self._process_results(all_results)
        
        # Compute statistics
        stats = self._compute_statistics(all_results)
        
        # Generate plots
        self._plot_all_comparisons(all_results, stats)
        
        # Save results
        self._save_comparison_results(all_results, stats)
        
        # Print summary
        self._print_summary(stats)
        
        return stats
    
    def _process_results(self, results: dict):
        """Process results to ensure consistent dimensions."""
        # Find minimum dimensions
        min_steps = float('inf')
        min_dim = float('inf')
        
        for key in ['exp1_baseline', 'exp2_session', 'exp3_ds_state_sess_img', 
                    'exp4_sess_state_ds_img', 'ground_truth']:
            for arr in results[key]:
                if len(arr.shape) == 1:
                    arr = arr.reshape(1, -1)
                if arr.shape[0] < min_steps:
                    min_steps = arr.shape[0]
                if arr.shape[1] < min_dim:
                    min_dim = arr.shape[1]
        
        # Clip to consistent dimensions
        for key in ['exp1_baseline', 'exp2_session', 'exp3_ds_state_sess_img',
                    'exp4_sess_state_ds_img', 'ground_truth']:
            processed = []
            for arr in results[key]:
                if len(arr.shape) == 1:
                    arr = arr.reshape(1, -1)
                processed.append(arr[:min_steps, :min_dim])
            results[key] = np.array(processed)
        
        # Process session recorded action
        session_dim = results['session_recorded_action'][0].shape[0] if len(results['session_recorded_action'][0]) > 0 else 0
        if session_dim > 0:
            results['session_recorded_action'] = np.array([
                arr[:min_dim] if len(arr) >= min_dim else np.pad(arr, (0, min_dim - len(arr)))
                for arr in results['session_recorded_action']
            ])
        
        self.min_steps = min_steps
        self.min_dim = min_dim
        logger.info(f"Unified dimensions: chunk_size={min_steps}, action_dim={min_dim}")
    
    def _compute_statistics(self, results: dict) -> dict:
        """Compute statistics."""
        gt = results['ground_truth']
        
        # Compute MSE for each experiment vs GT
        mse_exp1 = np.mean((results['exp1_baseline'] - gt) ** 2)
        mse_exp2 = np.mean((results['exp2_session'] - gt) ** 2)
        mse_exp3 = np.mean((results['exp3_ds_state_sess_img'] - gt) ** 2)
        mse_exp4 = np.mean((results['exp4_sess_state_ds_img'] - gt) ** 2)
        
        # Per-dimension MSE
        mse_per_dim_exp1 = np.mean((results['exp1_baseline'] - gt) ** 2, axis=(0, 1))
        mse_per_dim_exp2 = np.mean((results['exp2_session'] - gt) ** 2, axis=(0, 1))
        mse_per_dim_exp3 = np.mean((results['exp3_ds_state_sess_img'] - gt) ** 2, axis=(0, 1))
        mse_per_dim_exp4 = np.mean((results['exp4_sess_state_ds_img'] - gt) ** 2, axis=(0, 1))
        
        # Effect analysis
        image_effect = mse_exp3 - mse_exp1  # Same state, different images
        state_effect = mse_exp4 - mse_exp1  # Same images, different state
        
        stats = {
            'total_mse': {
                'exp1_baseline': float(mse_exp1),
                'exp2_session': float(mse_exp2),
                'exp3_ds_state_sess_img': float(mse_exp3),
                'exp4_sess_state_ds_img': float(mse_exp4),
            },
            'per_dim_mse': {
                'exp1_baseline': mse_per_dim_exp1.tolist(),
                'exp2_session': mse_per_dim_exp2.tolist(),
                'exp3_ds_state_sess_img': mse_per_dim_exp3.tolist(),
                'exp4_sess_state_ds_img': mse_per_dim_exp4.tolist(),
            },
            'effect_analysis': {
                'image_effect_mse': float(image_effect),
                'state_effect_mse': float(state_effect),
                'dominant_factor': 'IMAGE' if abs(image_effect) > abs(state_effect) else 'STATE',
            },
            'n_frames': len(results['exp1_baseline']),
            'chunk_size': self.min_steps,
            'action_dim': self.min_dim,
        }
        
        return stats
    
    def _plot_all_comparisons(self, results: dict, stats: dict):
        """Generate all comparison plots."""
        # 1. Overview plots
        self._plot_overview_4way(results, stats)
        
        # 2. Per-dimension details
        self._plot_dimension_details(results, stats)
        
        # 3. MSE comparison
        self._plot_mse_comparison(stats)
        
        # 4. Effect analysis
        self._plot_effect_analysis(results, stats)
        
        # 5. First frame details
        self._plot_first_frame_detail(results)
    
    def _plot_overview_4way(self, results: dict, stats: dict):
        """Plot four experiments overview (per frame)."""
        n_dims = self.min_dim
        n_steps = self.min_steps
        n_frames = len(results['ground_truth'])
        time_axis = np.arange(n_steps)
        action_names = self.action_names[:n_dims]
        
        n_cols = 5
        n_rows = (n_dims + n_cols - 1) // n_cols
        
        colors = PLOT_COLORS
        
        for frame_idx in range(n_frames):
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(28, n_rows * 4))
            axes = axes.flatten()
            
            fig.suptitle(f'Four Experiments Comparison (Frame {frame_idx})\n'
                         'Exp1: DS_State+DS_Img (Baseline) | Exp2: Sess_State+Sess_Img | '
                         'Exp3: DS_State+Sess_Img | Exp4: Sess_State+DS_Img', 
                         fontsize=13, fontweight='bold')
            
            gt = results['ground_truth'][frame_idx]
            exp1 = results['exp1_baseline'][frame_idx]
            exp2 = results['exp2_session'][frame_idx]
            exp3 = results['exp3_ds_state_sess_img'][frame_idx]
            exp4 = results['exp4_sess_state_ds_img'][frame_idx]
            
            for dim_idx in range(n_dims):
                ax = axes[dim_idx]
                name = action_names[dim_idx] if dim_idx < len(action_names) else f"dim_{dim_idx}"
                
                ax.plot(time_axis, gt[:, dim_idx], color=colors['gt'], linewidth=2, label='GT')
                ax.plot(time_axis, exp1[:, dim_idx], color=colors['exp1'], linestyle='--', linewidth=1.5, label='E1')
                ax.plot(time_axis, exp2[:, dim_idx], color=colors['exp2'], linestyle=':', linewidth=1.5, label='E2')
                ax.plot(time_axis, exp3[:, dim_idx], color=colors['exp3'], linestyle='-.', linewidth=1.5, label='E3')
                ax.plot(time_axis, exp4[:, dim_idx], color=colors['exp4'], linestyle='-', linewidth=1.5, label='E4')
                
                mse_1 = np.mean((exp1[:, dim_idx] - gt[:, dim_idx])**2)
                mse_2 = np.mean((exp2[:, dim_idx] - gt[:, dim_idx])**2)
                
                ax.set_title(f'{dim_idx}: {name[:12]}\nE1:{mse_1:.4f} E2:{mse_2:.4f}', fontsize=8)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=5, loc='best')
                ax.tick_params(labelsize=6)
            
            for idx in range(n_dims, len(axes)):
                axes[idx].axis('off')
            
            plt.tight_layout(rect=[0, 0, 1, 0.94])
            plt.savefig(self.output_dir / f'all_joints_overview_frame_{frame_idx:02d}.png', dpi=120, bbox_inches='tight')
            plt.close()
        
        logger.info(f"Overview plots saved: {self.output_dir / 'all_joints_overview_frame_*.png'} ({n_frames} frames)")
    
    def _plot_dimension_details(self, results: dict, stats: dict):
        """Plot per-dimension details (per frame)."""
        dim_dir = self.output_dir / 'joint_trajectories'
        dim_dir.mkdir(parents=True, exist_ok=True)
        
        n_dims = self.min_dim
        n_steps = self.min_steps
        n_frames = len(results['ground_truth'])
        time_axis = np.arange(n_steps)
        action_names = self.action_names[:n_dims]
        
        colors = PLOT_COLORS
        
        logger.info(f"Generating {n_dims} joints × {n_frames} frames detailed plots...")
        
        for frame_idx in range(n_frames):
            frame_dir = dim_dir / f'frame_{frame_idx:02d}'
            frame_dir.mkdir(parents=True, exist_ok=True)
            
            for dim_idx in range(n_dims):
                fig, ax = plt.subplots(figsize=(14, 6))
                
                name = action_names[dim_idx] if dim_idx < len(action_names) else f"dim_{dim_idx}"
                
                gt = results['ground_truth'][frame_idx][:, dim_idx]
                exp1 = results['exp1_baseline'][frame_idx][:, dim_idx]
                exp2 = results['exp2_session'][frame_idx][:, dim_idx]
                exp3 = results['exp3_ds_state_sess_img'][frame_idx][:, dim_idx]
                exp4 = results['exp4_sess_state_ds_img'][frame_idx][:, dim_idx]
                
                ax.plot(time_axis, gt, color=colors['gt'], linewidth=3, marker='o', markersize=4,
                       label='GT (Ground Truth)', alpha=0.9, zorder=5)
                ax.plot(time_axis, exp1, color=colors['exp1'], linewidth=2.5, marker='s', markersize=3,
                       linestyle='--', label='E1: DS_State + DS_Img (Baseline)', alpha=0.85, zorder=4)
                ax.plot(time_axis, exp2, color=colors['exp2'], linewidth=2.5, marker='^', markersize=3,
                       linestyle=':', label='E2: Sess_State + Sess_Img', alpha=0.85, zorder=3)
                ax.plot(time_axis, exp3, color=colors['exp3'], linewidth=2.5, marker='D', markersize=3,
                       linestyle='-.', label='E3: DS_State + Sess_Img (Image Effect)', alpha=0.85, zorder=2)
                ax.plot(time_axis, exp4, color=colors['exp4'], linewidth=2.5, marker='p', markersize=3,
                       linestyle='-', label='E4: Sess_State + DS_Img (State Effect)', alpha=0.85, zorder=1)
                
                mse_1 = np.mean((exp1 - gt)**2)
                mse_2 = np.mean((exp2 - gt)**2)
                mse_3 = np.mean((exp3 - gt)**2)
                mse_4 = np.mean((exp4 - gt)**2)
                
                ax.set_xlabel('Time Step (in chunk)', fontsize=12)
                ax.set_ylabel('Action Value', fontsize=12)
                ax.set_title(f'Frame {frame_idx} | Joint {dim_idx}: {name}\n'
                            f'MSE → E1:{mse_1:.4f} | E2:{mse_2:.4f} | E3:{mse_3:.4f} | E4:{mse_4:.4f}',
                            fontsize=12, fontweight='bold')
                ax.legend(loc='best', fontsize=9)
                ax.grid(True, alpha=0.3)
                
                plt.tight_layout()
                safe_name = name.replace('/', '_').replace(' ', '_')
                fig.savefig(frame_dir / f'joint_{dim_idx:02d}_{safe_name}.png', dpi=120, bbox_inches='tight')
                plt.close()
            
            logger.info(f"  Frame {frame_idx} joint trajectory plots saved")
        
        logger.info(f"All joint trajectory plots saved to: {dim_dir}")
    
    def _plot_mse_comparison(self, stats: dict):
        """Plot MSE comparison bar chart."""
        fig, axes = plt.subplots(2, 1, figsize=(16, 12))
        
        n_dims = self.min_dim
        action_names = self.action_names[:n_dims]
        
        # Top: Total MSE for each experiment
        ax1 = axes[0]
        experiments = ['E1: Baseline\n(DS_S+DS_I)', 'E2: Session\n(Se_S+Se_I)', 
                      'E3: Image Effect\n(DS_S+Se_I)', 'E4: State Effect\n(Se_S+DS_I)']
        mse_values = [
            stats['total_mse']['exp1_baseline'],
            stats['total_mse']['exp2_session'],
            stats['total_mse']['exp3_ds_state_sess_img'],
            stats['total_mse']['exp4_sess_state_ds_img'],
        ]
        colors = ['#3498DB', '#E74C3C', '#9B59B6', '#F39C12']
        
        bars = ax1.bar(experiments, mse_values, color=colors, alpha=0.8, edgecolor='black')
        ax1.set_ylabel('MSE vs Ground Truth', fontsize=12)
        ax1.set_title('Total MSE Comparison Across Experiments', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        for bar, val in zip(bars, mse_values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Bottom: Per-dimension MSE
        ax2 = axes[1]
        x = np.arange(n_dims)
        width = 0.2
        
        ax2.bar(x - 1.5*width, stats['per_dim_mse']['exp1_baseline'], width, 
               label='E1: Baseline', color='#3498DB', alpha=0.8)
        ax2.bar(x - 0.5*width, stats['per_dim_mse']['exp2_session'], width,
               label='E2: Session', color='#E74C3C', alpha=0.8)
        ax2.bar(x + 0.5*width, stats['per_dim_mse']['exp3_ds_state_sess_img'], width,
               label='E3: Image Effect', color='#9B59B6', alpha=0.8)
        ax2.bar(x + 1.5*width, stats['per_dim_mse']['exp4_sess_state_ds_img'], width,
               label='E4: State Effect', color='#F39C12', alpha=0.8)
        
        ax2.set_xlabel('Joint', fontsize=12)
        ax2.set_ylabel('MSE', fontsize=12)
        ax2.set_title('MSE per Dimension Across Experiments', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels([name[:10] for name in action_names], rotation=45, ha='right', fontsize=8)
        ax2.legend(fontsize=9, loc='upper right')
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'mse_comparison.png', dpi=120, bbox_inches='tight')
        plt.close()
        
        logger.info(f"MSE comparison plot saved: {self.output_dir / 'mse_comparison.png'}")
    
    def _plot_effect_analysis(self, results: dict, stats: dict):
        """Plot effect analysis."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        n_dims = self.min_dim
        action_names = self.action_names[:n_dims]
        
        # Per-dimension effects
        mse_exp1 = np.array(stats['per_dim_mse']['exp1_baseline'])
        mse_exp3 = np.array(stats['per_dim_mse']['exp3_ds_state_sess_img'])
        mse_exp4 = np.array(stats['per_dim_mse']['exp4_sess_state_ds_img'])
        
        image_effect_per_dim = mse_exp3 - mse_exp1
        state_effect_per_dim = mse_exp4 - mse_exp1
        
        # Top-left: Image effect
        ax1 = axes[0, 0]
        colors = ['#9B59B6' if e >= 0 else '#27AE60' for e in image_effect_per_dim]
        ax1.bar(range(n_dims), image_effect_per_dim, color=colors, alpha=0.8)
        ax1.axhline(0, color='black', linestyle='-', linewidth=1)
        ax1.set_xlabel('Joint', fontsize=11)
        ax1.set_ylabel('MSE Difference (E3 - E1)', fontsize=11)
        ax1.set_title(f'IMAGE Effect per Dimension\n(Positive = Session Image Worse)', fontsize=12, fontweight='bold')
        ax1.set_xticks(range(n_dims))
        ax1.set_xticklabels([name[:8] for name in action_names], rotation=45, ha='right', fontsize=7)
        ax1.grid(axis='y', alpha=0.3)
        
        # Top-right: State effect
        ax2 = axes[0, 1]
        colors = ['#F39C12' if e >= 0 else '#27AE60' for e in state_effect_per_dim]
        ax2.bar(range(n_dims), state_effect_per_dim, color=colors, alpha=0.8)
        ax2.axhline(0, color='black', linestyle='-', linewidth=1)
        ax2.set_xlabel('Joint', fontsize=11)
        ax2.set_ylabel('MSE Difference (E4 - E1)', fontsize=11)
        ax2.set_title(f'STATE Effect per Dimension\n(Positive = Session State Worse)', fontsize=12, fontweight='bold')
        ax2.set_xticks(range(n_dims))
        ax2.set_xticklabels([name[:8] for name in action_names], rotation=45, ha='right', fontsize=7)
        ax2.grid(axis='y', alpha=0.3)
        
        # Bottom-left: Effect comparison
        ax3 = axes[1, 0]
        x = np.arange(n_dims)
        width = 0.35
        ax3.bar(x - width/2, np.abs(image_effect_per_dim), width, label='|Image Effect|', color='#9B59B6', alpha=0.8)
        ax3.bar(x + width/2, np.abs(state_effect_per_dim), width, label='|State Effect|', color='#F39C12', alpha=0.8)
        ax3.set_xlabel('Joint', fontsize=11)
        ax3.set_ylabel('Absolute MSE Difference', fontsize=11)
        ax3.set_title('Image vs State Effect Comparison', fontsize=12, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels([name[:8] for name in action_names], rotation=45, ha='right', fontsize=7)
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        # Bottom-right: Pie chart
        ax4 = axes[1, 1]
        image_total = np.sum(np.abs(image_effect_per_dim))
        state_total = np.sum(np.abs(state_effect_per_dim))
        
        if image_total + state_total > 0:
            sizes = [image_total, state_total]
            labels = [f'Image Effect\n{image_total:.4f}', f'State Effect\n{state_total:.4f}']
            colors_pie = ['#9B59B6', '#F39C12']
            explode = (0.05, 0.05)
            
            ax4.pie(sizes, explode=explode, labels=labels, colors=colors_pie, autopct='%1.1f%%',
                   shadow=True, startangle=90)
            ax4.set_title(f'Overall Effect Distribution\nDominant: {stats["effect_analysis"]["dominant_factor"]}',
                         fontsize=12, fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'No significant difference', ha='center', va='center', fontsize=12)
            ax4.set_title('Effect Distribution', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'effect_analysis.png', dpi=120, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Effect analysis plot saved: {self.output_dir / 'effect_analysis.png'}")
    
    def _plot_first_frame_detail(self, results: dict):
        """Plot first frame details."""
        fig, axes = plt.subplots(2, 1, figsize=(18, 12))
        
        n_dims = self.min_dim
        action_names = self.action_names[:n_dims]
        x = np.arange(n_dims)
        width = 0.15
        
        # First frame, first step values
        gt = results['ground_truth'][0][0]
        exp1 = results['exp1_baseline'][0][0]
        exp2 = results['exp2_session'][0][0]
        exp3 = results['exp3_ds_state_sess_img'][0][0]
        exp4 = results['exp4_sess_state_ds_img'][0][0]
        
        # Top: Five value comparison
        ax1 = axes[0]
        ax1.bar(x - 2*width, gt, width, label='GT', color='#27AE60', alpha=0.9)
        ax1.bar(x - 1*width, exp1, width, label='E1: Baseline', color='#3498DB', alpha=0.9)
        ax1.bar(x + 0*width, exp2, width, label='E2: Session', color='#E74C3C', alpha=0.9)
        ax1.bar(x + 1*width, exp3, width, label='E3: Image Effect', color='#9B59B6', alpha=0.9)
        ax1.bar(x + 2*width, exp4, width, label='E4: State Effect', color='#F39C12', alpha=0.9)
        
        ax1.set_xlabel('Joint', fontsize=11)
        ax1.set_ylabel('Action Value', fontsize=11)
        ax1.set_title('First Frame, First Step: Action Values Comparison', fontsize=13, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(action_names, rotation=45, ha='right', fontsize=8)
        ax1.legend(fontsize=8, loc='upper right', ncol=5)
        ax1.grid(axis='y', alpha=0.3)
        
        # Bottom: Error comparison
        ax2 = axes[1]
        err_exp1 = np.abs(exp1 - gt)
        err_exp2 = np.abs(exp2 - gt)
        err_exp3 = np.abs(exp3 - gt)
        err_exp4 = np.abs(exp4 - gt)
        
        width = 0.2
        ax2.bar(x - 1.5*width, err_exp1, width, label='E1 Error', color='#3498DB', alpha=0.8)
        ax2.bar(x - 0.5*width, err_exp2, width, label='E2 Error', color='#E74C3C', alpha=0.8)
        ax2.bar(x + 0.5*width, err_exp3, width, label='E3 Error', color='#9B59B6', alpha=0.8)
        ax2.bar(x + 1.5*width, err_exp4, width, label='E4 Error', color='#F39C12', alpha=0.8)
        
        ax2.set_xlabel('Joint', fontsize=11)
        ax2.set_ylabel('Absolute Error vs GT', fontsize=11)
        ax2.set_title('First Frame, First Step: Absolute Error Comparison', fontsize=13, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(action_names, rotation=45, ha='right', fontsize=8)
        ax2.legend(fontsize=9)
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'first_step_comparison.png', dpi=120, bbox_inches='tight')
        plt.close()
        
        logger.info(f"First step comparison plot saved: {self.output_dir / 'first_step_comparison.png'}")
    
    def _save_comparison_results(self, results: dict, stats: dict):
        """Save comparison results."""
        output = {
            'experiment_description': {
                'exp1_baseline': 'Dataset State + Dataset Images (Ideal/Baseline)',
                'exp2_session': 'Session State + Session Images (Actual Inference)',
                'exp3_ds_state_sess_img': 'Dataset State + Session Images (Image Effect)',
                'exp4_sess_state_ds_img': 'Session State + Dataset Images (State Effect)',
            },
            'statistics': stats,
            'session_path': str(self.session_path),
            'dataset_path': str(self.dataset_path),
            'checkpoint_dir': str(self.checkpoint_dir),
            'config_name': self.config_name,
        }
        
        with open(self.output_dir / 'comparison_results.json', 'w') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        
        # Save raw data
        np.savez(
            self.output_dir / 'raw_results.npz',
            exp1_baseline=results['exp1_baseline'],
            exp2_session=results['exp2_session'],
            exp3_ds_state_sess_img=results['exp3_ds_state_sess_img'],
            exp4_sess_state_ds_img=results['exp4_sess_state_ds_img'],
            ground_truth=results['ground_truth'],
        )
        
        logger.info(f"Results saved to: {self.output_dir}")
    
    def _print_summary(self, stats: dict):
        """Print summary."""
        logger.info("\n" + "=" * 70)
        logger.info("Experiment Results Summary")
        logger.info("=" * 70)
        
        logger.info(f"\nFrames analyzed: {stats['n_frames']}")
        logger.info(f"Chunk size: {stats['chunk_size']}")
        logger.info(f"Action dimension: {stats['action_dim']}")
        
        logger.info(f"\nMSE per Experiment (vs Ground Truth):")
        logger.info(f"  E1 Baseline (DS_State + DS_Img): {stats['total_mse']['exp1_baseline']:.6f}")
        logger.info(f"  E2 Session  (Se_State + Se_Img): {stats['total_mse']['exp2_session']:.6f}")
        logger.info(f"  E3 Image    (DS_State + Se_Img): {stats['total_mse']['exp3_ds_state_sess_img']:.6f}")
        logger.info(f"  E4 State    (Se_State + DS_Img): {stats['total_mse']['exp4_sess_state_ds_img']:.6f}")
        
        logger.info(f"\nEffect Analysis:")
        logger.info(f"  Image Effect (E3 - E1): {stats['effect_analysis']['image_effect_mse']:.6f}")
        logger.info(f"  State Effect (E4 - E1): {stats['effect_analysis']['state_effect_mse']:.6f}")
        logger.info(f"  Dominant Factor: {stats['effect_analysis']['dominant_factor']}")
        
        logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='OpenPI Session vs Dataset Comparison (Multi-frame Analysis)')
    parser.add_argument('--session_path', type=str, required=True,
                       help='Session data path')
    parser.add_argument('--dataset_path', type=str, required=True,
                       help='Dataset path')
    parser.add_argument('--checkpoint_dir', type=str, required=True,
                       help='OpenPI checkpoint directory')
    parser.add_argument('--config_name', type=str, default='pi05_astribot_lora',
                       help='OpenPI config name')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda/cpu)')
    parser.add_argument('--output_dir', type=str, default='./comparison_results',
                       help='Output directory')
    parser.add_argument('--num_frames', type=int, default=5,
                       help='Number of frames to analyze')
    parser.add_argument('--dataset_episode', type=int, default=0,
                       help='Dataset episode to use')
    
    args = parser.parse_args()
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA not available, switching to CPU")
        args.device = 'cpu'
    
    # Create comparator
    comparator = SessionDatasetComparator(
        session_path=args.session_path,
        dataset_path=args.dataset_path,
        checkpoint_dir=args.checkpoint_dir,
        config_name=args.config_name,
        device=args.device,
        output_dir=args.output_dir,
        num_frames=args.num_frames,
        dataset_episode=args.dataset_episode
    )
    
    # Execute comparison
    results = comparator.compare_and_plot()
    
    logger.info("\nComparison complete!")
    logger.info(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
