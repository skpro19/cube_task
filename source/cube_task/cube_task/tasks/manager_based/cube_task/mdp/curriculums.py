# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def linear_decay_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    old_value: float,
    initial_value: float,
    final_value: float,
    num_steps: int,
    param_name: str
) -> float:
    """Linearly decay a parameter from initial_value to final_value over num_steps.

    Args:
        env: The learning environment.
        env_ids: The sub-environment indices.
        old_value: The current value of the parameter.
        initial_value: The starting value for the curriculum.
        final_value: The target value for the curriculum.
        num_steps: Number of steps over which to decay the value.
        param_name: The name of the parameter being decayed.

    Returns:
        The new parameter value.
    """
    progress = min(env.common_step_counter / num_steps, 1.0)
    new_value = initial_value + (final_value - initial_value) * progress
    percentage = progress * 100

    # Print only after every num_envs environment steps (i.e., once per training epoch)
    if env.common_step_counter % env.num_envs == 0:
        print(f"[{env.common_step_counter} | {percentage:.1f}% | {param_name} | {old_value} => {new_value}]")

    return new_value