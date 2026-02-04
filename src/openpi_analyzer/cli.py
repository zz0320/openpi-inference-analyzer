#!/usr/bin/env python
"""
Command-line interface for OpenPI Inference Analyzer.
"""

import argparse
import sys


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description='OpenPI Inference Analyzer - Analyze and validate robot inference results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze inference log
  openpi-analyze inference --log_path /path/to/session --output_dir ./results

  # Compare session with dataset (four experiments)
  openpi-analyze compare \\
      --session_path /path/to/session \\
      --dataset_path /path/to/dataset \\
      --checkpoint_dir /path/to/checkpoint \\
      --config_name pi05_astribot_lora

For more information, see the documentation.
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Inference analysis command
    inference_parser = subparsers.add_parser(
        'inference',
        help='Analyze inference session log'
    )
    inference_parser.add_argument('--log_path', type=str, required=True,
                                  help='Path to inference session directory')
    inference_parser.add_argument('--output_dir', type=str, default='./validation_results',
                                  help='Output directory')
    inference_parser.add_argument('--skip_images', action='store_true',
                                  help='Skip image loading and plotting')
    
    # Comparison command
    compare_parser = subparsers.add_parser(
        'compare',
        help='Compare session with dataset (four experiments)'
    )
    compare_parser.add_argument('--session_path', type=str, required=True,
                                help='Session data path')
    compare_parser.add_argument('--dataset_path', type=str, required=True,
                                help='Dataset path')
    compare_parser.add_argument('--checkpoint_dir', type=str, required=True,
                                help='OpenPI checkpoint directory')
    compare_parser.add_argument('--config_name', type=str, default='pi05_astribot_lora',
                                help='OpenPI config name')
    compare_parser.add_argument('--device', type=str, default='cuda',
                                help='Device (cuda/cpu)')
    compare_parser.add_argument('--output_dir', type=str, default='./comparison_results',
                                help='Output directory')
    compare_parser.add_argument('--num_frames', type=int, default=5,
                                help='Number of frames to analyze')
    compare_parser.add_argument('--dataset_episode', type=int, default=0,
                                help='Dataset episode to use')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    if args.command == 'inference':
        from .inference_validation import InferenceLogAnalyzer
        
        analyzer = InferenceLogAnalyzer(
            log_path=args.log_path,
            output_dir=args.output_dir
        )
        
        results = analyzer.analyze_all()
        analyzer.plot_all()
        
        if not args.skip_images:
            analyzer.plot_sample_images()
        
        analyzer.save_results()
        
        print(f"\nAnalysis complete! Results saved to: {args.output_dir}")
    
    elif args.command == 'compare':
        from .compare_session_dataset import SessionDatasetComparator
        import torch
        
        device = args.device
        if device == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, switching to CPU")
            device = 'cpu'
        
        comparator = SessionDatasetComparator(
            session_path=args.session_path,
            dataset_path=args.dataset_path,
            checkpoint_dir=args.checkpoint_dir,
            config_name=args.config_name,
            device=device,
            output_dir=args.output_dir,
            num_frames=args.num_frames,
            dataset_episode=args.dataset_episode
        )
        
        results = comparator.compare_and_plot()
        
        print(f"\nComparison complete! Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
