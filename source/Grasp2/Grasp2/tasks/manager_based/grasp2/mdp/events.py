# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""事件函数。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

from .observations import object_half_size

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def set_object_rest_height(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """把各环境物体的默认高度设为其半高，使不同高度的物体重置时都贴在桌面上（startup 事件）。"""
    object: RigidObject = env.scene[object_cfg.name]
    object.data.default_root_state[:, 2] = object_half_size(env, object_cfg)[:, 2]


def set_object_collision_approximation(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    approximation: str,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """设置各环境物体网格的碰撞近似方式，如 "convexHull"（prestartup 事件，要求 replicate_physics=False）。"""
    from pxr import Sdf, Usd, UsdPhysics

    with Sdf.ChangeBlock():
        for root in sim_utils.find_matching_prims(env.scene[object_cfg.name].cfg.prim_path):
            for prim in Usd.PrimRange(root):
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    prim.GetAttribute("physics:approximation").Set(approximation)
