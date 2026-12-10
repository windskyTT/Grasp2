# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""事件函数。"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

from .kinematics import SerialChain
from .observations import object_collision_bounds, object_surface_points, object_visible_center

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def set_object_rest_height(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """设置各环境物体的默认高度，使物体最低点贴在桌面上（startup 事件）。

    仿照 RobustDexGrasp 的最低点初始化（rsc/get_lowest_point.py：物体高度 = 桌面高度 - lowest_point），
    最低点 = 碰撞网格包围盒在物体坐标系中的最小 z（默认朝向为单位四元数，物体 USD 根 prim 都不带旋转；
    HOT3D 的 computer_mouse 原有的 rotateXYZ (90, 0, 0) 已烘焙进网格）。重置时只绕竖直轴随机转动，最低点不变。
    """
    object: RigidObject = env.scene[object_cfg.name]
    object.data.default_root_state[:, 2] = -object_collision_bounds(env, object_cfg)[:, 0, 2]


def cap_object_mass(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    max_mass: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """物体质量上限（startup 事件）：质量大于 max_mass (kg) 的物体设为 max_mass，惯量张量按同一比例缩放；更轻的物体不变。

    仿照 RobustDexGrasp：训练物体的 URDF 质量都 <= 0.25 kg（多数正好 0.25 kg）。USD 自带的质量有的超出灵巧手能力
    （如 HOT3D 的 dumbbell 2.27 kg）。
    """
    object: RigidObject = env.scene[object_cfg.name]
    masses = object.root_physx_view.get_masses()  # (num_envs, 1)，CPU
    ratio = (max_mass / masses).clamp(max=1.0)
    ids = torch.arange(masses.shape[0], device=masses.device)
    inertias = object.root_physx_view.get_inertias()  # (num_envs, 9)
    object.root_physx_view.set_masses(masses * ratio, ids)
    object.root_physx_view.set_inertias(inertias * ratio, ids)
    object.data.default_mass[:] = (masses * ratio).to(object.data.default_mass.device)
    object.data.default_inertia[:] = (inertias * ratio).to(object.data.default_inertia.device)


def reset_robot_to_pregrasp(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    grasp_center_offset: tuple[float, float, float],
    pinch_axis: tuple[float, float, float],
    distance: float = 0.25,
    approach_tilts_deg: tuple[float, ...] = (0.0,),
    num_rotations: int = 8,
    max_width: float = 0.08,
    urdf_path: str = "",
    ik_iters: int = 20,
    start_from_nominal: bool = False,
    num_points: int = 256,
    hand_body_name: str = "rh_hand_base",
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """重置时把机械臂放到预抓取位姿（仿照 RobustDexGrasp 教师 train.py 的初始位姿计算），须在物体重置事件之后执行。

    1. 候选朝向：接近方向 a（手掌朝向物体，a 为 rh_hand_base 的 +X）按 approach_tilts_deg 取，0° 为从正上方，
       其余为从物体指向机器人底座的水平方向抬高（90° - tilt）；每个接近方向绕 a 均匀取 num_rotations 个手指方向。
    2. 打分（不解 IK）：物体表面点（物体坐标系，num_points 个）沿对夹方向的宽度 × 5，宽度超过 max_width 加 10
       （手张开时拇指指腹到食指指腹约 10.4 cm）；再加 0.5 ×（1 - 手指方向与世界 +x 的夹角余弦），偏向初始位姿的朝向。
       对夹方向 = pinch_axis（手坐标系）去掉沿 a 的分量后归一化。
    3. 目标：抓握中心在物体可见点中心（observations.object_visible_center：从包围盒中心正上方 20 cm 处向 200 个表面点打射线，
       第一个交点的均值，同教师）沿 a 方向 distance 处；对全部候选同时做迭代 DLS IK（阻尼 0.05，最多 ik_iters 轮，20 轮与 50 轮选出的解相同；
       正运动学与雅可比由 urdf_path 中 panda_link0 → 手掌的关节链在张量上计算，不调用 PhysX），
       位置误差 < 1 cm 且姿态误差 < 3° 即收敛；在收敛的候选中取分数最低的，都不收敛时保持初始关节角。
    4. 结果写入 default_joint_pos（动作的重置目标、arm_posture 惩罚都以它为参考）；
       仿真中的关节角为预抓取关节角，start_from_nominal=True（play 插值靠近）时为初始关节角。
    初始关节角在第一次调用时保存为 env._nominal_joint_pos，每次 IK 都从它出发。
    """
    robot: Articulation = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    dev = env.device
    if not hasattr(env, "_nominal_joint_pos"):
        env._nominal_joint_pos = robot.data.default_joint_pos.clone()
        env._pregrasp_stats = {"resets": 0, "converged": 0}
    ids = torch.as_tensor(env_ids, device=dev, dtype=torch.long)
    m = len(ids)
    nominal = env._nominal_joint_pos[ids]

    # 物体中心与表面点（世界坐标，相对物体中心）；物体姿态直接从 PhysX 读（重置事件刚写入）。
    # 预抓取目标中心用从正上方看到的可见点中心（仿照教师），宽度仍用完整表面点（相对包围盒中心，宽度与中心无关）
    tf = object.root_physx_view.get_transforms()[ids]  # xyzw
    obj_pos, obj_quat = tf[:, :3], math_utils.convert_quat(tf[:, 3:7], to="wxyz")
    center_b = object_collision_bounds(env, object_cfg)[ids].mean(dim=1)
    center = obj_pos + math_utils.quat_apply(obj_quat, object_visible_center(env, object_cfg=object_cfg)[ids])
    pts = object_surface_points(env, num_points, object_cfg)[ids] - center_b[:, None]
    pts = math_utils.quat_apply(obj_quat[:, None].expand(-1, num_points, -1), pts)  # (m, P, 3)

    # 候选朝向 (m, K)
    z = torch.tensor([0.0, 0.0, 1.0], device=dev)
    to_base = robot.data.root_pos_w[ids] - center
    to_base[:, 2] = 0.0
    to_base = to_base / to_base.norm(dim=1, keepdim=True).clamp(min=1e-6)
    a_list = []
    for tilt in approach_tilts_deg:
        t = math.radians(tilt)
        a_list.append(math.cos(t) * z + math.sin(t) * to_base)
    a = torch.stack(a_list, 1)  # (m, A, 3)
    ref = torch.tensor([1.0, 0.0, 0.0], device=dev).expand_as(a)
    e1 = ref - (ref * a).sum(-1, keepdim=True) * a
    e1 = e1 / e1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    e2 = torch.cross(a, e1, dim=-1)
    theta = torch.arange(num_rotations, device=dev) * (2 * math.pi / num_rotations)
    f = torch.cos(theta)[None, None, :, None] * e1[:, :, None] + torch.sin(theta)[None, None, :, None] * e2[:, :, None]
    a = a[:, :, None].expand_as(f)
    rot = torch.stack([a, f, torch.cross(a, f, dim=-1)], dim=-1).reshape(m, -1, 3, 3)  # 列 = 手坐标系 x、y、z
    k = rot.shape[1]
    # 对夹方向（世界）与物体宽度
    axis = torch.tensor(pinch_axis, device=dev)
    axis[0] = 0.0
    axis = axis / axis.norm()
    pinch_w = rot @ axis  # (m, K, 3)
    proj = torch.einsum("mpc,mkc->mkp", pts, pinch_w)
    width = proj.amax(-1) - proj.amin(-1)
    score = 5.0 * width + 10.0 * (width > max_width).float() + 0.5 * (1.0 - rot[:, :, 0, 1])
    order = score.argsort(dim=1)

    # 迭代 DLS IK：用 URDF 关节链在张量上算正运动学与雅可比（kinematics.SerialChain），所有环境的全部候选一起解，
    # 不调用 PhysX（训练时回合起点错开，每个控制步都有少量环境重置；PhysX 每次运动学更新作用于全部环境，很慢）。
    if not hasattr(env, "_pregrasp_chain"):
        env._pregrasp_chain = SerialChain(urdf_path, "panda_link0", hand_body_name, dev)
    chain = env._pregrasp_chain
    arm_ids = robot.find_joints(chain.joint_names, preserve_order=True)[0]
    offset = torch.tensor(grasp_center_offset, device=dev)
    q_w = math_utils.quat_from_matrix(rot.reshape(-1, 3, 3))  # (m*K, 4) 目标手掌朝向（世界）
    a_w = rot.reshape(-1, 3, 3)[:, :, 0]
    hb_w = center.repeat_interleave(k, 0) + distance * a_w - math_utils.quat_apply(q_w, offset.expand(m * k, 3))
    root_p = robot.data.root_pos_w[ids].repeat_interleave(k, 0)
    root_q = robot.data.root_quat_w[ids].repeat_interleave(k, 0)
    p_t, q_t = math_utils.subtract_frame_transforms(root_p, root_q, hb_w, q_w)  # 机器人根坐标系
    lower = robot.data.soft_joint_pos_limits[ids][:, arm_ids, 0].repeat_interleave(k, 0)
    upper = robot.data.soft_joint_pos_limits[ids][:, arm_ids, 1].repeat_interleave(k, 0)
    q = nominal[:, arm_ids].repeat_interleave(k, 0)
    r_t = math_utils.matrix_from_quat(q_t)
    lam = 0.05**2 * torch.eye(6, device=dev)
    cos_tol = math.cos(math.radians(3.0))
    for it in range(ik_iters + 1):
        tf, jac = chain.forward(q)
        r = tf[:, :3, :3]
        pos_err = p_t - tf[:, :3, 3]
        # 姿态误差直接由旋转矩阵算：0.5 Σ_k r_k × r_t,k（≈ 转轴 × sin 转角）；收敛判据 转角 < 3°（trace 公式）
        rot_err = 0.5 * torch.cross(r, r_t, dim=1).sum(dim=2)
        cos_ang = ((r * r_t).sum(dim=(1, 2)) - 1.0) / 2.0
        ok = (pos_err.norm(dim=1) < 0.01) & (cos_ang > cos_tol)
        if it == ik_iters or (it % 5 == 0 and bool(ok.all())):  # 只检查收敛、不再更新：保存的解即为检查过的关节角
            break
        err = torch.cat([pos_err, rot_err], dim=1)[:, :, None]
        dq = (jac.transpose(1, 2) @ torch.linalg.solve_ex(jac @ jac.transpose(1, 2) + lam, err)[0])[..., 0]  # solve_ex 不做错误检查（不同步 GPU）
        dq[ok] = 0.0  # 已收敛的候选保持不动
        q = torch.clamp(q + dq.clamp(-0.3, 0.3), lower, upper)
    # 每个环境在收敛的候选中取分数最低的；都不收敛时保持初始关节角
    ok = ok.reshape(m, k)
    best = torch.where(ok, score, torch.full_like(score, float("inf"))).argmin(dim=1)
    done = ok.any(dim=1)
    solution = nominal.clone()
    q_best = q.reshape(m, k, -1)[torch.arange(m, device=dev), best]
    solution[done.nonzero(as_tuple=True)[0][:, None], torch.tensor(arm_ids, device=dev)[None]] = q_best[done]
    env._pregrasp_stats["resets"] += m
    env._pregrasp_stats["converged"] += int(done.sum())

    robot.data.default_joint_pos[ids] = solution
    start = nominal if start_from_nominal else solution
    robot.write_joint_state_to_sim(start, torch.zeros_like(start), env_ids=ids)
    robot.set_joint_position_target(start, env_ids=ids)
    env.sim.physics_sim_view.update_articulations_kinematic()  # 重置后第一次观测读到的连杆位姿与新关节角一致（每次调用 1 次）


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
