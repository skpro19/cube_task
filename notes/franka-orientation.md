# Franka End-Effector Orientation Constraints

This document documents the joint limitations and orientation constraints for the Franka Emika Panda robotic arm, used to inform the randomization strategy in our reach task.

## Joint Configuration

### Joint Limits (from URDF)

**Revolute Joints:**
- **Joint 1 (Shoulder)**: ±2.897 rad (±166°)
- **Joint 2 (Upper arm)**: ±1.763 rad (±101°)
- **Joint 3 (Forearm)**: ±2.897 rad (±166°)
- **Joint 4 (Middle joint)**: -3.072 to -0.070 rad (-176° to -4°)
- **Joint 5 (Wrist 1)**: ±2.897 rad (±166°)
- **Joint 6 (Wrist 2)**: -0.018 to 3.753 rad (-1° to 215°)
- **Joint 7 (Wrist 3)**: ±2.897 rad (±166°)

**Critical joints for end-effector orientation:**
- Joint 7 (Wrist 3) provides the primary yaw rotation capability with ±2.897 rad range
- Joint 6 (Wrist 2) provides additional orientation flexibility

## End-Effector Orientation Configuration

### Current Configuration (Position Randomization Only)

From `source/reach_task/reach_task/tasks/manager_based/reach_task/reach_task_env_cfg.py`:

```python
e e_pose = UniformPoseCommandCfg(
    asset_name="robot",
    body_name="panda_hand",
    resampling_time_range=(4.0, 4.0),
    debug_vis=True,
    ranges=UniformPoseCommandCfg.Ranges(
        pos_x=(0.35, 0.65),        # Random x position
        pos_y=(-0.2, 0.2),         # Random y position
        pos_z=(0.15, 0.5),         # Random z position
        roll=(0.0, 0.0),           # Fixed roll
        pitch=(math.pi, math.pi),  # Fixed pitch - Franka end-effector points downward
        yaw=(math.pi, math.pi),    # Fixed yaw
    ),
)
```

### Recommended Configuration (Position + Orientation Randomization)

```python
ee_pose = UniformPoseCommandCfg(
    asset_name="robot",
    body_name="panda_hand",
    resampling_time_range=(4.0, 4.0),
    debug_vis=True,
    ranges=UniformPoseCommandCfg.Ranges(
        pos_x=(0.35, 0.65),        # Random x position
        pos_y=(-0.2, 0.2),         # Random y position
        pos_z=(0.15, 0.5),         # Random z position
        roll=(0.0, 0.0),           # Fixed roll - maintains consistent palm orientation
        pitch=(math.pi, math.pi),  # Fixed pitch at π - keeps gripper pointing downward
        yaw=(-3.14, 3.14),         # Full 360° rotation around vertical axis
    ),
)
```

## Rationale for Orientation Constraints

### Fixed Roll & Pitch
- **Pitch = π (180°)**: Maintains the end-effector pointing downward toward the table, which is physically natural for reaching tasks
- **Roll = 0**: Maintains consistent palm orientation, preventing unnatural wrist rotations
- These values match the standard Franka configuration when the end-effector is positioned for manipulation tasks
- The fixed roll/pitch orientation is referenced in the IsaacLab base configuration and Franka arm configuration files

### Full Yaw Rotation
- **Yaw = ±π (±180°)**: Enables full 360° rotation around the vertical axis
- Joint 7 (Wrist 3) has a range of ±2.897 rad (±166°), which combined with Joint 6 allows for full 360° end-effector orientation
- This provides sufficient randomization to test the policy's ability to reach targets from any approach angle while maintaining the natural "gripper-down" orientation

## Reference Files

- **IsaacLab base config**: `/ssd-500/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/reach_env_cfg.py`
- **Franka-specific config**: `/ssd-500/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/reach/config/franka/joint_pos_env_cfg.py`
- **Franka robot definition**: `/ssd-500/IsaacLab/source/isaaclab_assets/isaaclab_assets/robots/franka.py`
- **URDF with joint limits**: `/ssd-500/IsaacLab/source/isaaclab/isaaclab/controllers/config/data/lula_franka_gen.urdf`

## Implementation Notes

When implementing orientation randomization:
1. Start with yaw only (as recommended above)
2. Monitor training metrics to ensure the policy adapts without performance degradation
3. If training stalls, consider reducing yaw range initially (e.g., ±45° = ±0.785 rad) and gradually expand
4. The gripper's coordinate frame orientation matters: with pitch=π, the gripper points downward along the negative z-axis in the world frame