"""
Visualization utilities for OpenPI Inference Analyzer.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Optional, Tuple

# Set font for plots
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


def plot_trajectory(
    time_axis: np.ndarray,
    data_dict: Dict[str, np.ndarray],
    title: str = "Trajectory",
    xlabel: str = "Time (s)",
    ylabel: str = "Value",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 6),
    linestyles: Optional[Dict[str, str]] = None,
    colors: Optional[Dict[str, str]] = None,
    alpha: float = 0.8
):
    """
    Plot multiple trajectories on the same figure.
    
    Args:
        time_axis: Time values for x-axis
        data_dict: Dictionary mapping label names to data arrays
        title: Plot title
        xlabel: X-axis label
        ylabel: Y-axis label
        save_path: Path to save the figure (optional)
        figsize: Figure size
        linestyles: Dictionary mapping labels to linestyles
        colors: Dictionary mapping labels to colors
        alpha: Line transparency
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    default_colors = plt.cm.tab10(np.linspace(0, 1, len(data_dict)))
    
    for i, (label, data) in enumerate(data_dict.items()):
        color = colors.get(label, default_colors[i]) if colors else default_colors[i]
        linestyle = linestyles.get(label, '-') if linestyles else '-'
        ax.plot(time_axis, data, label=label, color=color, linestyle=linestyle, alpha=alpha)
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        return fig, ax


def plot_comparison(
    data1: np.ndarray,
    data2: np.ndarray,
    label1: str = "Data 1",
    label2: str = "Data 2",
    title: str = "Comparison",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10)
):
    """
    Create a comparison plot with scatter plot and error distribution.
    
    Args:
        data1: First data array
        data2: Second data array
        label1: Label for first data
        label2: Label for second data
        title: Plot title
        save_path: Path to save the figure (optional)
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Scatter plot
    ax1 = axes[0]
    ax1.scatter(data1, data2, alpha=0.3, s=10, c='steelblue')
    
    min_val = min(data1.min(), data2.min())
    max_val = max(data1.max(), data2.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r-', linewidth=2, label='y=x')
    
    corr = np.corrcoef(data1.flatten(), data2.flatten())[0, 1]
    ax1.set_xlabel(label1, fontsize=12)
    ax1.set_ylabel(label2, fontsize=12)
    ax1.set_title(f'Scatter Plot (Correlation: {corr:.4f})', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal', adjustable='box')
    
    # Error distribution
    ax2 = axes[1]
    error = data2 - data1
    ax2.hist(error.flatten(), bins=50, color='steelblue', alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(error), color='red', linestyle='--',
               label=f'Mean: {np.mean(error):.4f}')
    ax2.axvline(0, color='green', linestyle='--', alpha=0.7, label='Zero')
    ax2.set_xlabel('Error', fontsize=12)
    ax2.set_ylabel('Count', fontsize=12)
    ax2.set_title('Error Distribution', fontsize=12)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        return fig, axes


def plot_bar_comparison(
    labels: List[str],
    values_dict: Dict[str, List[float]],
    title: str = "Comparison",
    ylabel: str = "Value",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 6),
    colors: Optional[List[str]] = None
):
    """
    Create a grouped bar chart for comparison.
    
    Args:
        labels: X-axis labels
        values_dict: Dictionary mapping group names to value lists
        title: Plot title
        ylabel: Y-axis label
        save_path: Path to save the figure (optional)
        figsize: Figure size
        colors: Optional list of colors for each group
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    x = np.arange(len(labels))
    n_groups = len(values_dict)
    width = 0.8 / n_groups
    
    default_colors = plt.cm.tab10(np.linspace(0, 1, n_groups))
    if colors is None:
        colors = default_colors
    
    for i, (name, values) in enumerate(values_dict.items()):
        offset = (i - n_groups/2 + 0.5) * width
        ax.bar(x + offset, values, width, label=name, color=colors[i], alpha=0.8)
    
    ax.set_xlabel('Dimension', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        return fig, ax


def plot_heatmap(
    data: np.ndarray,
    row_labels: List[str],
    col_labels: List[str],
    title: str = "Heatmap",
    cmap: str = "RdYlGn_r",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 8)
):
    """
    Create a heatmap visualization.
    
    Args:
        data: 2D data array
        row_labels: Labels for rows
        col_labels: Labels for columns
        title: Plot title
        cmap: Colormap name
        save_path: Path to save the figure (optional)
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(data, cmap=cmap, aspect='auto')
    
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha='right', fontsize=8)
    ax.set_yticklabels(row_labels, fontsize=8)
    
    plt.colorbar(im, ax=ax)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        return fig, ax


def plot_multi_panel(
    data_list: List[Dict[str, np.ndarray]],
    time_axes: List[np.ndarray],
    titles: List[str],
    nrows: int,
    ncols: int,
    xlabel: str = "Time (s)",
    ylabel: str = "Value",
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None
):
    """
    Create a multi-panel plot.
    
    Args:
        data_list: List of data dictionaries (one per panel)
        time_axes: List of time axes (one per panel)
        titles: List of titles (one per panel)
        nrows: Number of rows
        ncols: Number of columns
        xlabel: X-axis label
        ylabel: Y-axis label
        save_path: Path to save the figure (optional)
        figsize: Figure size
    """
    if figsize is None:
        figsize = (ncols * 5, nrows * 4)
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    
    for i, (data_dict, time_axis, title) in enumerate(zip(data_list, time_axes, titles)):
        if i >= len(axes):
            break
        
        ax = axes[i]
        colors = plt.cm.tab10(np.linspace(0, 1, len(data_dict)))
        
        for j, (label, data) in enumerate(data_dict.items()):
            ax.plot(time_axis, data, label=label, color=colors[j], alpha=0.8)
        
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.legend(loc='best', fontsize=7)
        ax.grid(True, alpha=0.3)
    
    # Hide empty subplots
    for i in range(len(data_list), len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        return fig, axes
