# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi


def compute_ee_cube_distance(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Compute distance between end-effector and cube.

    Args:
        env: The RL environment instance.
        robot_cfg: Configuration for the robot entity.
        cube_cfg: Configuration for the cube entity.

    Returns:
        Distance between end-effector and cube as a tensor.
    """
    # extract the used quantities (to enable type-hinting)
    robot: RigidObject = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]

    # get end-effector position in world frame
    ee_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids[0], :]
    cube_pos = cube.data.root_pos_w[:, :3]

    # compute distance
    return torch.norm(ee_pos - cube_pos, dim=1)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def ee_cube_distance_reward(
    env: ManagerBasedRLEnv,
    std: float,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward end-effector moving closer to the cube using exponential decay."""
    # extract the used quantities (to enable type-hinting)
    robot: RigidObject = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]

    # get end-effector position in world frame
    ee_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids[0], :]
    cube_pos = cube.data.root_pos_w[:, :3]

    # compute distance
    distance = torch.norm(ee_pos - cube_pos, dim=1)

    # exponential reward (higher when closer)
    return torch.exp(-distance / std**2)


def ee_cube_distance_reward_linear(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward end-effector moving closer to the cube using linear distance penalty."""
    # extract the used quantities (to enable type-hinting)
    robot: RigidObject = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]

    # get end-effector position in world frame
    ee_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids[0], :]
    cube_pos = cube.data.root_pos_w[:, :3]

    # compute distance
    distance = torch.norm(ee_pos - cube_pos, dim=1)

    # linear reward (higher when closer, negative distance for reward maximization)
    return -distance


def ee_cube_distance_reward_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward end-effector moving closer to the cube using tanh-based fine-grained reward."""
    # extract the used quantities (to enable type-hinting)
    robot: RigidObject = env.scene[robot_cfg.name]
    cube: RigidObject = env.scene[cube_cfg.name]

    # get end-effector position in world frame
    ee_pos = robot.data.body_link_pos_w[:, robot_cfg.body_ids[0], :]
    cube_pos = cube.data.root_pos_w[:, :3]

    # compute distance
    distance = torch.norm(ee_pos - cube_pos, dim=1)

    # tanh-based reward (smooth, fine-grained reward that saturates at extremes)
    return 1 - torch.tanh(distance / std)


# def cube_gripping_reward(
#     env: ManagerBasedRLEnv,
#     robot_cfg: SceneEntityCfg,
#     cube_cfg: SceneEntityCfg,
#     gripper_cfg: SceneEntityCfg
# ) -> torch.Tensor:
#     """Reward successful gripping of the cube."""
#     # extract the used quantities (to enable type-hinting)
#     robot: Articulation = env.scene[robot_cfg.name]
#     cube: RigidObject = env.scene[cube_cfg.name]

#     # check if gripper is closed (fingers are close together)
#     gripper_pos = robot.data.joint_pos[:, gripper_cfg.joint_ids]
#     gripper_closed = torch.all(torch.abs(gripper_pos) < 0.01, dim=1)  # fingers closed

#     # check if cube is not moving (stable grasp)
#     cube_vel = torch.norm(cube.data.root_lin_vel_w, dim=1)
#     cube_stable = cube_vel < 0.1

#     # reward when gripper is closed AND cube is stable
#     return (gripper_closed & cube_stable).float()


def cube_lifting_reward(
    env: ManagerBasedRLEnv,
    target_height: float,
    cube_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward lifting the cube above a target height."""
    # extract the used quantities (to enable type-hinting)
    cube: RigidObject = env.scene[cube_cfg.name]

    # get cube height
    cube_height = cube.data.root_pos_w[:, 2]

    # reward when cube is above target height
    lifted = (cube_height > target_height).float()

    return lifted


def cube_goal_distance_reward(
    env: ManagerBasedRLEnv,
    std: float,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward cube moving closer to the goal using exponential decay."""
    # extract the used quantities (to enable type-hinting)
    cube: RigidObject = env.scene[cube_cfg.name]
    goal: RigidObject = env.scene[goal_cfg.name]

    # get positions
    cube_pos = cube.data.root_pos_w[:, :3]
    goal_pos = goal.data.root_pos_w[:, :3]

    # compute distance
    distance = torch.norm(cube_pos - goal_pos, dim=1)

    # exponential reward (higher when closer)
    return torch.exp(-distance / std**2)


def cube_goal_distance_reward_linear(
    env: ManagerBasedRLEnv,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward cube moving closer to the goal using linear distance penalty."""
    # extract the used quantities (to enable type-hinting)
    cube: RigidObject = env.scene[cube_cfg.name]
    goal: RigidObject = env.scene[goal_cfg.name]

    # get positions
    cube_pos = cube.data.root_pos_w[:, :3]
    goal_pos = goal.data.root_pos_w[:, :3]

    # compute distance
    distance = torch.norm(cube_pos - goal_pos, dim=1)

    # linear reward (higher when closer, negative distance for reward maximization)
    return -distance


def cube_goal_distance_reward_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward cube moving closer to the goal using tanh-based fine-grained reward."""
    # extract the used quantities (to enable type-hinting)
    cube: RigidObject = env.scene[cube_cfg.name]
    goal: RigidObject = env.scene[goal_cfg.name]

    # get positions
    cube_pos = cube.data.root_pos_w[:, :3]
    goal_pos = goal.data.root_pos_w[:, :3]

    # compute distance
    distance = torch.norm(cube_pos - goal_pos, dim=1)

    # tanh-based reward (smooth, fine-grained reward that saturates at extremes)
    return 1 - torch.tanh(distance / std)


def ee_near_cube_reward(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    robot_cfg: SceneEntityCfg,
    cube_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward when end-effector reaches near the cube within a threshold distance."""
    # compute distance using shared utility
    distance = compute_ee_cube_distance(env, robot_cfg, cube_cfg)

    # reward when end-effector is within threshold distance of cube
    return (distance < distance_threshold).float()


def task_success(
    env: ManagerBasedRLEnv,
    distance_threshold: float,
    cube_cfg: SceneEntityCfg,
    goal_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward for task success when cube is within threshold distance of goal."""
    # extract the used quantities (to enable type-hinting)
    cube: RigidObject = env.scene[cube_cfg.name]
    goal: RigidObject = env.scene[goal_cfg.name]

    # get positions
    cube_pos = cube.data.root_pos_w[:, :3]
    goal_pos = goal.data.root_pos_w[:, :3]

    # compute distance
    distance = torch.norm(cube_pos - goal_pos, dim=1)

    # success when distance is less than threshold (0.02 cm = 0.0002 m)
    return (distance < distance_threshold).float()
