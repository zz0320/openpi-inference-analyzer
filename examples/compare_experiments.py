#!/usr/bin/env python
"""
Example: Compare session with dataset using four experiments.

This example demonstrates how to use the SessionDatasetComparator
to compare inference results with ground truth using the four-way
experimental design:
  - Exp1: Dataset State + Dataset Images (Baseline)
  - Exp2: Session State + Session Images (Actual Inference)
  - Exp3: Dataset State + Session Images (Image Effect)
  - Exp4: Session State + Dataset Images (State Effect)
"""

import sys
sys.path.insert(0, "/root/openpi-inference-analyzer/src")

from openpi_analyzer import SessionDatasetComparator


def main():
    # Paths - modify these to your actual paths
    session_path = "/root/astribot_raw_datasets/session_2026-02-04_03-03-11"
    dataset_path = "/root/astribot_raw_datasets/astribot_lerobot_v2.1"
    checkpoint_dir = "/root/openpi/checkpoints/pi05_astribot_lora/astribot_lora_exp1/6000"
    config_name = "pi05_astribot_lora"
    output_dir = "./comparison_results"
    
    print(f"Session path: {session_path}")
    print(f"Dataset path: {dataset_path}")
    print(f"Checkpoint: {checkpoint_dir}")
    print(f"Config: {config_name}")
    print(f"Output directory: {output_dir}")
    print("=" * 70)
    
    # Create comparator
    comparator = SessionDatasetComparator(
        session_path=session_path,
        dataset_path=dataset_path,
        checkpoint_dir=checkpoint_dir,
        config_name=config_name,
        device="cuda",  # or "cpu" if no GPU
        output_dir=output_dir,
        num_frames=5,  # Number of frames to analyze
        dataset_episode=0  # Which dataset episode to use
    )
    
    # Run comparison experiments
    stats = comparator.compare_and_plot()
    
    # Print detailed results
    if stats:
        print("\n" + "=" * 70)
        print("Detailed Results")
        print("=" * 70)
        
        print(f"\nExperiment Design:")
        print("  E1: Dataset State + Dataset Images (Baseline/Ideal)")
        print("  E2: Session State + Session Images (Actual Inference)")
        print("  E3: Dataset State + Session Images (Image Effect Analysis)")
        print("  E4: Session State + Dataset Images (State Effect Analysis)")
        
        print(f"\nTotal MSE vs Ground Truth:")
        print(f"  E1 (Baseline): {stats['total_mse']['exp1_baseline']:.6f}")
        print(f"  E2 (Session):  {stats['total_mse']['exp2_session']:.6f}")
        print(f"  E3 (Img Eff):  {stats['total_mse']['exp3_ds_state_sess_img']:.6f}")
        print(f"  E4 (St Eff):   {stats['total_mse']['exp4_sess_state_ds_img']:.6f}")
        
        print(f"\nEffect Analysis:")
        print(f"  Image Effect (E3 - E1): {stats['effect_analysis']['image_effect_mse']:.6f}")
        print(f"  State Effect (E4 - E1): {stats['effect_analysis']['state_effect_mse']:.6f}")
        print(f"  Dominant Factor: {stats['effect_analysis']['dominant_factor']}")
        
        print("=" * 70)
        print(f"\nResults saved to: {output_dir}")
        print("Generated files:")
        print("  - comparison_results.json (analysis data)")
        print("  - raw_results.npz (raw numpy data)")
        print("  - input_images_comparison.png (input images)")
        print("  - all_joints_overview_frame_*.png (per-frame overview)")
        print("  - mse_comparison.png (MSE comparison)")
        print("  - effect_analysis.png (state vs image effect)")
        print("  - first_step_comparison.png (first step details)")
        print("  - joint_trajectories/frame_*/joint_*.png (per-joint details)")


if __name__ == "__main__":
    main()
