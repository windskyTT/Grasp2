# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to activate certain terminations for the lift task.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
定义强化学习环境的终止条件（Termination Conditions）。
在当前时间步结束时，是否应该结束某个并行环境中的本轮训练回合？
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_out_of_bounds(  # 物体飞出工作空间终止项
    env: ManagerBasedRLEnv, max_distance: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """物体中心到所在环境原点的距离超过 max_distance (m) 时终止: (num_envs,) bool。

    物体被手指弹飞后会落到很远处，位置、点云观测随之变得很大，导致价值估计失真；及时终止并重置。
    """
    object: RigidObject = env.scene[object_cfg.name]
    return torch.norm(object.data.root_pos_w - env.scene.env_origins, dim=1) > max_distance
