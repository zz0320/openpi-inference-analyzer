# OpenPI Inference Analyzer Usage Guide

## Overview

OpenPI Inference Analyzer is a toolkit for analyzing and validating OpenPI model inference results. It provides two main functionalities:

1. **Inference Log Analysis**: Analyze inference session logs to understand latency, smoothness, tracking error, and other metrics.

2. **Session-Dataset Comparison**: Compare actual inference results with dataset ground truth using a four-way experimental design to isolate state and image effects.

## Installation

```bash
cd /root/openpi-inference-analyzer
pip install -e .
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Analyze Inference Session

Analyze an inference session to get detailed statistics and visualizations:

```bash
# Using CLI
openpi-analyze inference \
    --log_path /root/astribot_raw_datasets/session_2026-02-04_03-03-11 \
    --output_dir ./validation_results

# Or using Python
python -m openpi_analyzer.inference_validation \
    --log_path /root/astribot_raw_datasets/session_2026-02-04_03-03-11 \
    --output_dir ./validation_results
```

### 2. Compare Session with Dataset

Run four-way comparison experiments to analyze state and image effects:

```bash
# Using CLI
openpi-analyze compare \
    --session_path /root/astribot_raw_datasets/session_2026-02-04_03-03-11 \
    --dataset_path /root/astribot_raw_datasets/astribot_lerobot_v2.1 \
    --checkpoint_dir /root/openpi/checkpoints/pi05_astribot_lora/astribot_lora_exp1/6000 \
    --config_name pi05_astribot_lora \
    --output_dir ./comparison_results \
    --num_frames 5

# Or using Python
python -m openpi_analyzer.compare_session_dataset \
    --session_path /path/to/session \
    --dataset_path /path/to/dataset \
    --checkpoint_dir /path/to/checkpoint \
    --config_name pi05_astribot_lora
```

## Python API

### InferenceLogAnalyzer

```python
from openpi_analyzer import InferenceLogAnalyzer

# Create analyzer
analyzer = InferenceLogAnalyzer(
    log_path="/path/to/session",
    output_dir="./results"
)

# Run all analyses
results = analyzer.analyze_all()

# Generate plots
analyzer.plot_all()

# Save results
analyzer.save_results()

# Access results
print(f"Total frames: {results['basic_stats']['total_frames']}")
print(f"Mean latency: {results['latency']['mean_ms']:.2f} ms")
print(f"Tracking RMSE: {results['tracking']['total_rmse']:.6f}")
```

### SessionDatasetComparator

```python
from openpi_analyzer import SessionDatasetComparator

# Create comparator
comparator = SessionDatasetComparator(
    session_path="/path/to/session",
    dataset_path="/path/to/dataset",
    checkpoint_dir="/path/to/checkpoint",
    config_name="pi05_astribot_lora",
    device="cuda",
    output_dir="./results",
    num_frames=5
)

# Run comparison
stats = comparator.compare_and_plot()

# Access results
print(f"Baseline MSE: {stats['total_mse']['exp1_baseline']:.6f}")
print(f"Dominant factor: {stats['effect_analysis']['dominant_factor']}")
```

## Output Files

### Inference Analysis Output

| File | Description |
|------|-------------|
| `analysis_results.json` | Complete analysis results in JSON format |
| `raw_data.npz` | Raw numpy arrays (timestamps, states, actions, etc.) |
| `overview.png` | Time series overview of all joint groups |
| `latency_analysis.png` | Latency distribution, CDF, and statistics |
| `dimensions_comparison.png` | State vs Action mean and std per dimension |
| `smoothness_analysis.png` | Jitter analysis per dimension and group |
| `tracking_analysis.png` | Tracking error (state[t+1] - action[t]) |
| `analysis_summary.png` | Comprehensive summary report |
| `group_*.png` | Per-group (arm_left, arm_right, etc.) analysis |
| `dimensions/dim_*.png` | Per-dimension detailed analysis |
| `sample_images.png` | Sample input images from the session |

### Comparison Output

| File | Description |
|------|-------------|
| `comparison_results.json` | Complete comparison statistics |
| `raw_results.npz` | Raw prediction arrays for all experiments |
| `input_images_comparison.png` | Session vs Dataset input images |
| `all_joints_overview_frame_*.png` | Four-way comparison overview per frame |
| `mse_comparison.png` | MSE comparison across experiments |
| `effect_analysis.png` | Image vs State effect analysis |
| `first_step_comparison.png` | First step action values comparison |
| `joint_trajectories/` | Per-frame, per-joint detailed trajectories |

## Experiment Design

The four-way comparison experiments help isolate the effects of state and images on model predictions:

| Experiment | State | Images | Purpose |
|------------|-------|--------|---------|
| E1 (Baseline) | Dataset | Dataset | Ideal case - what the model should predict |
| E2 (Session) | Session | Session | Actual inference - what actually happened |
| E3 (Image Effect) | Dataset | Session | Same state, different images → isolate image effect |
| E4 (State Effect) | Session | Dataset | Same images, different state → isolate state effect |

### Effect Analysis

- **Image Effect** = MSE(E3) - MSE(E1): How much do different images affect predictions
- **State Effect** = MSE(E4) - MSE(E1): How much do different states affect predictions
- **Dominant Factor**: Which factor (IMAGE or STATE) has larger effect

## Configuration

### Dimension Groups

The analyzer groups dimensions for easier analysis:

```python
DIM_GROUPS = {
    "arm_left": [0, 1, 2, 3, 4, 5, 6],    # 7 DOF
    "arm_right": [7, 8, 9, 10, 11, 12, 13], # 7 DOF
    "gripper": [14, 15],                    # 2 DOF
    "head": [16, 17],                       # 2 DOF
    "torso": [18, 19, 20, 21],              # 4 DOF
    "chassis": [22, 23, 24],                # 3 DOF (state only)
}
```

### Camera Names

```python
CAMERA_NAMES = ['head', 'torso', 'wrist_left', 'wrist_right']
```

## Troubleshooting

### CUDA Out of Memory

If you encounter CUDA OOM errors during comparison:
- Use `--device cpu` for CPU inference
- Reduce `--num_frames` to analyze fewer frames

### Missing OpenPI

Ensure OpenPI is installed and accessible:
```bash
export PYTHONPATH=$PYTHONPATH:/root/openpi:/root/openpi/src
```

### Missing Dataset Videos

If dataset videos are not found, ensure the dataset structure follows LeRobot format:
```
dataset/
├── data/chunk-000/episode_*.parquet
├── videos/chunk-000/observation.images.*/episode_*.mp4
└── meta/info.json, episodes.jsonl, etc.
```

## References

- [OpenPI](https://github.com/Physical-Intelligence/openpi)
- [LeRobot](https://github.com/huggingface/lerobot)
- [LeRobot Inference Analyzer](https://github.com/zz0320/lerobot-inference-analyzer)
