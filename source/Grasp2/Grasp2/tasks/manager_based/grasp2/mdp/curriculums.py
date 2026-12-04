# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""课程函数。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def linear_reward_weight(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    start_weight: float,
    end_weight: float,
    start_step: int,
    end_step: int,
) -> float:
    """把奖励项权重从 start_weight 线性过渡到 end_weight，返回当前权重（记录到 Curriculum/<课程项名>）。

    步数为环境控制步 common_step_counter：不超过 start_step 时为 start_weight，达到 end_step 后保持 end_weight。
    """
    progress = (env.common_step_counter - start_step) / (end_step - start_step)
    progress = min(max(progress, 0.0), 1.0)
    weight = start_weight + (end_weight - start_weight) * progress
    term_cfg = env.reward_manager.get_term_cfg(term_name)
    term_cfg.weight = weight
    env.reward_manager.set_term_cfg(term_name, term_cfg)
    return weight
