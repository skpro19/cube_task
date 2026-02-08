# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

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
    return distance < distance_threshold