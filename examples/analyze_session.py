#!/usr/bin/env python
"""
Example: Analyze OpenPI inference session log.

This example demonstrates how to use the InferenceLogAnalyzer
to analyze an inference session's log data.
"""

import sys
sys.path.insert(0, "/root/openpi-inference-analyzer/src")

from openpi_analyzer import InferenceLogAnalyzer


def main():
    # Session path - modify this to your session path
    session_path = "/root/astribot_raw_datasets/session_2026-02-04_03-03-11"
    output_dir = "./validation_results"
    
    print(f"Analyzing session: {session_path}")
    print(f"Output directory: {output_dir}")
    print("=" * 60)
    
    # Create analyzer
    analyzer = InferenceLogAnalyzer(
        log_path=session_path,
        output_dir=output_dir
    )
    
    # Run all analyses
    results = analyzer.analyze_all()
    
    # Generate visualization plots
    analyzer.plot_all()
    
    # Plot sample images (optional)
    analyzer.plot_sample_images()
    
    # Save results
    analyzer.save_results()
    
    # Print summary
    print("\n" + "=" * 60)
    print("Analysis Summary")
    print("=" * 60)
    
    basic = results.get('basic_stats', {})
    print(f"Total frames: {basic.get('total_frames', 'N/A')}")
    print(f"Duration: {basic.get('duration_seconds', 0):.2f} seconds")
    print(f"Average FPS: {basic.get('avg_fps', 0):.2f}")
    print(f"Prompt: {basic.get('prompt', 'Unknown')}")
    
    latency = results.get('latency', {})
    if 'error' not in latency:
        print(f"\nLatency Statistics:")
        print(f"  Mean latency: {latency.get('mean_ms', 0):.2f} ms")
        print(f"  P95 latency: {latency.get('p95_ms', 0):.2f} ms")
        print(f"  P99 latency: {latency.get('p99_ms', 0):.2f} ms")
    
    tracking = results.get('tracking', {})
    print(f"\nTracking Performance:")
    print(f"  Total tracking RMSE: {tracking.get('total_rmse', 0):.6f}")
    
    smoothness = results.get('smoothness', {})
    print(f"\nSmoothness:")
    print(f"  Total jitter index: {smoothness.get('total_jitter', 0):.6f}")
    
    print("=" * 60)
    print(f"\nResults saved to: {output_dir}")
    print("Generated files:")
    print("  - analysis_results.json (analysis data)")
    print("  - raw_data.npz (raw numpy data)")
    print("  - overview.png (time series overview)")
    print("  - latency_analysis.png (latency statistics)")
    print("  - dimensions_comparison.png (state vs action)")
    print("  - smoothness_analysis.png (jitter analysis)")
    print("  - tracking_analysis.png (tracking error)")
    print("  - analysis_summary.png (summary report)")
    print("  - group_*.png (per-group analysis)")
    print("  - dimensions/*.png (per-dimension analysis)")


if __name__ == "__main__":
    main()
