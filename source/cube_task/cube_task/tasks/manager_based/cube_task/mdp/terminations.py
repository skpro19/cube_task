# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs.mdp import time_out as isaaclab_time_out, joint_pos_out_of_limit as isaaclab_joint_pos_out_of_limit

from .rewards import compute_ee_cube_distance

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def task_success(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Terminate successfully when cube reaches the goal position."""
    cube: RigidObject = env.scene[cube_cfg.name]
    goal: RigidObject = env.scene[goal_cfg.name]

    cube_pos = cube.data.root_pos_w[:, :3]
    goal_pos = goal.data.root_pos_w[:, :3]

    distance = torch.norm(cube_pos - goal_pos, dim=1)
    terminated = distance < distance_threshold
    if terminated.any():
        print(f"Termination triggered: task_success - cube reached goal (distance: {distance[terminated].min().item():.4f})")
    return terminated


def time_out_with_print(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate when episode times out with print statement."""
    terminated = isaaclab_time_out(env)
    if terminated.any():
        print("Termination triggered: time_out - episode timed out")
    return terminated


def joint_pos_out_of_limit_with_print(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Terminate when joint positions go out of limit with print statement."""
    terminated = isaaclab_joint_pos_out_of_limit(env, asset_cfg=asset_cfg)
    # if terminated.any():
        # print("Termination triggered: joint_pos_out_of_limit - robot joint positions exceeded limits")
    return terminated


def ee_near_cube(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Terminate when end-effector reaches near the cube within a threshold distance."""
    # compute distance using shared utility
    distance = compute_ee_cube_distance(env, robot_cfg, cube_cfg)
    terminated = distance < distance_threshold
    # if terminated.any():
    #     print(f"Termination triggered: ee_near_cube - end-effector reached near cube (distance: {distance[terminated].min().item():.4f})")
    return terminated


def base_cube_distance_out_of_range(
    env: ManagerBasedRLEnv,
    min_distance: float,
    max_distance: float,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Terminate when distance between robot base and cube is outside the specified range."""
    # extract the used quantities (to enable type-hinting)
    robot: RigidObject = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]

    # get robot base position and cube position in world frame
    base_pos = robot.data.root_pos_w[:, :3]
    cube_pos = cube.data.root_pos_w[:, :3]

    # compute distance
    distance = torch.norm(base_pos - cube_pos, dim=1)

    # terminate if distance is outside the range [min_distance, max_distance]
    terminated = (distance < min_distance) | (distance > max_distance)
    if terminated.any():
        print(f"Termination triggered: base_cube_distance_out_of_range - distance {distance[terminated].mean().item():.4f} outside range [{min_distance}, {max_distance}]")
    return terminated