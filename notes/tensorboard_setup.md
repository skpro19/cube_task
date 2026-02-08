# TensorBoard Setup for RL Training Metrics

## Overview
TensorBoard is used to monitor and visualize reinforcement learning training metrics for the pick-and-place task (`Template-Proj-1-v0`).

## Running TensorBoard

### Command Used
```bash
export TERM=xterm
source /ssd/.venv-issac/bin/activate && cd /ssd/isaaclab_projects/proj_1 && \
tensorboard --logdir logs/rl_games/pick_and_place_v1/ --port 6006 --host 0.0.0.0
```

### Parameters Explained
- `--logdir`: Path to the training logs directory containing TensorBoard event files
- `--port 6006`: Port number for the web interface
- `--host 0.0.0.0`: Bind to all network interfaces (enables remote access/port forwarding)

## Access URLs

### Local Access
- **URL**: `http://localhost:6006`
- **Access**: Direct browser access on the same machine

### Remote Access (Port Forwarding)
```bash
# SSH port forwarding from local machine
ssh -N -f -L localhost:6006:localhost:6006 user@SERVER_IP
```
Then access at: `http://localhost:6006`

### Direct Remote Access
- **URL**: `http://YOUR_SERVER_IP:6006`
- **Requirements**: Firewall must allow port 6006, server must have public IP

## Metrics Available

### Reward Components (from RewardsCfg)
- `task_success`: High reward (100.0) when cube is placed in bin
- `grasp_success`: Reward (50.0) for successful grasping
- `gripper_to_cube_distance_reward`: Dense reward for approaching cube
- `cube_to_bin_distance_reward`: Dense reward for moving cube to bin
- `lift_cube_reward`: Reward for lifting cube above table
- Penalty terms: `joint_vel_penalty`, `action_smoothness`, `joint_limits_penalty`, `cube_dropped`, `time_penalty`

### Episode Statistics
- `Rewards/Total`: Overall episode reward
- `Episode/Length`: Steps per episode
- `Train/SuccessRate`: Task completion rate

### Algorithm Performance
- Policy and value function losses
- Learning rate (if using scheduler)
- Entropy coefficient
- KL divergence

## Log Directory Structure
```
logs/rl_games/pick_and_place_v1/
└── YYYY-MM-DD_HH-MM-SS/
    ├── summaries/          # TensorBoard event files
    │   └── events.out.tfevents.*
    ├── nn/                 # Neural network checkpoints
    └── params/             # Configuration files
```

## Notes
- TensorBoard automatically refreshes as new training data is logged
- Multiple training runs can be compared by pointing TensorBoard to the parent logs directory
- The `--host 0.0.0.0` flag is essential for remote access and port forwarding