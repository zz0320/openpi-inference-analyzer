#!/bin/bash
# 使用 openpi 的 uv 环境运行 openpi-inference-analyzer
#
# 用法:
#   ./run.sh inference --log_path /path/to/log
#   ./run.sh compare --session_path ... --dataset_path ... --checkpoint_dir ...
#   ./run.sh python script.py  # 运行自定义脚本

OPENPI_DIR="/root/openpi"
ANALYZER_SRC="/root/openpi-inference-analyzer/src"

# 检查 openpi 目录
if [ ! -d "$OPENPI_DIR" ]; then
    echo "Error: openpi directory not found at $OPENPI_DIR"
    exit 1
fi

# 设置 PYTHONPATH 包含 analyzer 源码
export PYTHONPATH="${ANALYZER_SRC}:${PYTHONPATH}"

# 进入 openpi 目录使用其 uv 环境
cd "$OPENPI_DIR"

if [ "$1" = "python" ]; then
    # 直接运行 python，后面跟任意参数
    shift
    exec uv run python "$@"
elif [ "$1" = "inference" ] || [ "$1" = "compare" ]; then
    # 运行 CLI 命令
    exec uv run python -m openpi_analyzer.cli "$@"
else
    # 默认显示帮助
    echo "OpenPI Inference Analyzer (using openpi's uv environment)"
    echo ""
    echo "Usage:"
    echo "  $0 inference --log_path <path> [options]     # 分析推理日志"
    echo "  $0 compare --session_path <p> --dataset_path <p> --checkpoint_dir <p> [options]"
    echo "  $0 python <script.py> [args]                 # 运行自定义脚本"
    echo ""
    echo "Examples:"
    echo "  $0 inference --log_path ./logs/session_001 --output_dir ./results"
    echo "  $0 python examples/analyze_session.py"
    echo ""
    echo "For full help:"
    echo "  $0 python -m openpi_analyzer.cli --help"
fi
