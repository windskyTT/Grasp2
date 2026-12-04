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
    max_convex_hulls: list[int],
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """按物体设置碰撞凸块数（prestartup 事件，要求 replicate_physics=False，不改 USD 文件）。

    MultiUsdFileCfg(random_choice=False) 中环境 i 的物体为 usd_path[i % n]，其凸块数为 max_convex_hulls[i % n]：
    1 用单个凸包（convexHull）；> 1 用凸分解（convexDecomposition），最多 max_convex_hulls 块，
    每块 <= 32 个顶点（GPU 碰撞要求凸包面数 <= 64）。
    """
    import re

    from pxr import PhysxSchema, Sdf, Usd, UsdPhysics

    n = len(max_convex_hulls)
    with Sdf.ChangeBlock():
        for root in sim_utils.find_matching_prims(env.scene[object_cfg.name].cfg.prim_path):
            hulls = max_convex_hulls[int(re.search(r"/env_(\d+)/", str(root.GetPath())).group(1)) % n]
            for prim in Usd.PrimRange(root):
                if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    continue
                if hulls == 1:
                    prim.GetAttribute("physics:approximation").Set("convexHull")
                else:
                    prim.GetAttribute("physics:approximation").Set("convexDecomposition")
                    cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
                    cd.CreateMaxConvexHullsAttr().Set(hulls)
                    cd.CreateHullVertexLimitAttr().Set(32)
