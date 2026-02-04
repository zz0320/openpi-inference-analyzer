"""
Constants and configuration for OpenPI Inference Analyzer.

Adapted from LeRobot Inference Analyzer for OpenPI environment.
"""

# State dimension names (25 dimensions including chassis)
STATE_NAMES = [
    "arm_left_joint_0", "arm_left_joint_1", "arm_left_joint_2", "arm_left_joint_3",
    "arm_left_joint_4", "arm_left_joint_5", "arm_left_joint_6",
    "arm_right_joint_0", "arm_right_joint_1", "arm_right_joint_2", "arm_right_joint_3",
    "arm_right_joint_4", "arm_right_joint_5", "arm_right_joint_6",
    "gripper_left", "gripper_right",
    "head_joint_0", "head_joint_1",
    "torso_joint_0", "torso_joint_1", "torso_joint_2", "torso_joint_3",
    "chassis_joint_0", "chassis_joint_1", "chassis_joint_2"
]

# Action dimension names (22 dimensions, without chassis)
ACTION_NAMES_22 = [
    "arm_left_joint_0", "arm_left_joint_1", "arm_left_joint_2", "arm_left_joint_3",
    "arm_left_joint_4", "arm_left_joint_5", "arm_left_joint_6",
    "arm_right_joint_0", "arm_right_joint_1", "arm_right_joint_2", "arm_right_joint_3",
    "arm_right_joint_4", "arm_right_joint_5", "arm_right_joint_6",
    "gripper_left", "gripper_right",
    "head_joint_0", "head_joint_1",
    "torso_joint_0", "torso_joint_1", "torso_joint_2", "torso_joint_3"
]

# Action dimension names (25 dimensions, with chassis - same as state)
ACTION_NAMES_25 = STATE_NAMES

# Dimension groups for analysis
DIM_GROUPS = {
    "arm_left": list(range(0, 7)),
    "arm_right": list(range(7, 14)),
    "gripper": [14, 15],
    "head": [16, 17],
    "torso": list(range(18, 22)),
    "chassis": [22, 23, 24]  # Only in state and raw_action
}

# Default chassis mean values (for normalization fix)
CHASSIS_MEAN = [-0.00043840782657331026, 0.0022242059211047163, -0.06931043601570931]

# Plot colors
PLOT_COLORS = {
    'gt': '#27AE60',        # Green: Ground Truth
    'baseline': '#3498DB',   # Blue: Baseline
    'exp1': '#3498DB',       # Blue: Experiment 1 (Dataset State + Dataset Images)
    'exp2': '#E74C3C',       # Red: Experiment 2 (Session State + Session Images)
    'exp3': '#9B59B6',       # Purple: Experiment 3 (Dataset State + Session Images)
    'exp4': '#F39C12',       # Orange: Experiment 4 (Session State + Dataset Images)
    'original': '#E74C3C',   # Red: Original (problem)
    'fixed': '#F39C12',      # Orange: Fixed
    'state': '#3498DB',      # Blue: State
    'action': '#E74C3C',     # Red: Action
}

# Camera names for Astribot
CAMERA_NAMES = ['head', 'torso', 'wrist_left', 'wrist_right']

# OpenPI specific configurations
OPENPI_CONFIG = {
    'default_config': 'pi05_astribot_lora',
    'action_horizon': 50,  # Default action chunk size
    'control_freq': 30.0,  # Default control frequency in Hz
}

# Image specifications
IMAGE_SPECS = {
    'head': {'shape': (720, 1280, 3), 'resize': (224, 224)},
    'torso': {'shape': (720, 1280, 3), 'resize': (224, 224)},
    'wrist_left': {'shape': (360, 640, 3), 'resize': (224, 224)},
    'wrist_right': {'shape': (360, 640, 3), 'resize': (224, 224)},
}
