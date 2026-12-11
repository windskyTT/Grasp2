# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, FrameTransformer
from isaaclab.utils.math import combine_frame_transforms

from .observations import (
    finger_link_contact_forces,
    fingertip_object_surface_distance,
    object_center_pos_w,
    object_lift_height,
    object_lowest_point_lift,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_is_lifted(
    env: ManagerBasedRLEnv,
    min_lift: float,
    min_low_lift: float = 0.03,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体是否已抬起: (num_envs,) bool，中心升高 >= min_lift 且最低点升高 >= min_low_lift (m)。

    要求最低点也离桌：HANDAL 的长工具一头着地、另一头翘起约 46° 时，12 种中有 7 种中心升高超过 10 cm。
    """
    return (object_lift_height(env, object_cfg) >= min_lift) & (object_lowest_point_lift(env, object_cfg) >= min_low_lift)


def object_lift( #物体抬升奖励
    env: ManagerBasedRLEnv,
    min_lift: float,
    partial_ratio: float = 1.0 / 3.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体抬升奖励: (num_envs,)，范围 [0, 1]。h 为物体中心升高量，h_low 为物体最低点升高量 (m)。

    已抬起（object_is_lifted）：1（总奖励）；否则 partial_ratio * (clip(h / min_lift, 0, 1) + clip(h_low / min_lift, 0, 1)) / 2，连续引导往上抬。
    部分分中心、最低点各占一半：HANDAL 的长工具抬起时先翘起一头，只看最低点时这一步没有引导；
    只看中心时推翻、斜立物体就能拿到大部分部分分（2026-12-07_19-39-12）。
    """
    lift = object_lift_height(env, object_cfg)
    low = object_lowest_point_lift(env, object_cfg)
    partial = 0.5 * ((lift / min_lift).clamp(0.0, 1.0) + (low / min_lift).clamp(0.0, 1.0))
    return torch.where(object_is_lifted(env, min_lift, object_cfg=object_cfg), 1.0, partial_ratio * partial)


def object_goal_distance(  # 目标位置跟踪奖励
    env: ManagerBasedRLEnv,
    std: float,
    min_lift: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体中心到目标位置的距离 d 的 tanh 核奖励 1 - tanh(d / std): (num_envs,)，范围 [0, 1]。

    只在物体已抬起（object_is_lifted，与 object_lift 的满分条件一致）时给分。不加接触门控（与 object_lift 相同）：
    不握住物体时无法一直保持在 min_lift 以上；手掌不在接触传感器内，门控会让握稳时的得分随指尖接触力忽有忽无。
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    command = env.command_manager.get_command(command_name)
    # 目标位置由机器人根坐标系转换到世界坐标系
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3])
    distance = torch.norm(des_pos_w - object_center_pos_w(env, object_cfg), dim=1)
    return object_is_lifted(env, min_lift, object_cfg=object_cfg) * (1 - torch.tanh(distance / std))


def object_ee_distance( # Franka Panda 末端执行器距离方块有多远，并将距离转换为奖励
    env: ManagerBasedRLEnv,
    std: float, #距离奖励的尺度参数
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the agent for reaching the object using tanh-kernel.采用 tanh 核函数计算接近奖励"""
    # extract the used quantities (to enable type-hinting)
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    # 物体中心（碰撞网格包围盒中心）: (num_envs, 3)
    cube_pos_w = object_center_pos_w(env, object_cfg)
    # End-effector position: (num_envs, 3)
    ee_w = ee_frame.data.target_pos_w[..., 0, :] #（并行环境数，被FrameTransformer跟踪的目标坐标系数量，三维坐标）
    # Distance of the end-effector to the object: (num_envs,)
    object_ee_distance = torch.norm(cube_pos_w - ee_w, dim=1) #计算方块与末端执行器之间的欧几里得距离

    return 1 - torch.tanh(object_ee_distance / std) #将距离映射为 0～1 之间的连续奖励


##
# 灵巧手抓取奖励（Inspire RH56DFX）
##


def finger_link_contact_reward(  # 手指各指节接触物体的加权比例（RobustDexGrasp 的 affordance_contact_reward）
    env: ManagerBasedRLEnv,
    link_groups: list[list[str]],
    weights: list[float],
    threshold: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact"),
) -> torch.Tensor:
    """Σ_g weights[g] × [指节 g 接触物体] / Σ weights: (num_envs,)，范围 [0, 1]。

    link_groups[g] 为一个指节（刚体）及其固定子连杆（橡胶垫、指腹、指尖）的碰撞连杆名，须都在接触传感器的 filter_prim_paths_expr 中。
    指节 g 上各连杆对物体的接触力（法向 + 摩擦）矢量求和，模 > threshold (N) 即为接触
    （教师：同一刚体上各接触点冲量矢量求和，模 > 0.01 N·s，仿真步长 0.01 s，即 1 N）。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = finger_link_contact_forces(env, sensor_cfg)  # (num_envs, num_filters, 3)
    names = [expr.rsplit("/", 1)[-1] for expr in sensor.cfg.filter_prim_paths_expr]
    touch = torch.stack([force[:, [names.index(n) for n in g]].sum(dim=1).norm(dim=-1) > threshold for g in link_groups], dim=-1)
    w = torch.tensor(weights, device=env.device)
    return (touch.float() * w).sum(dim=-1) / w.sum()


def joint_vel_l2_clamped(  # 关节速度惩罚：先截断速度再平方
    env: ManagerBasedRLEnv, max_vel: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Σ clamp(v, -max_vel, max_vel)^2: (num_envs,)，上限为 关节数 × max_vel^2。

    仿真中关节速度偶尔出现数千 rad/s 的尖峰，原 joint_vel_l2 无上限，会产生极大的负奖励并导致 value loss 尖峰。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    vel = asset.data.joint_vel[:, asset_cfg.joint_ids].clamp(-max_vel, max_vel)
    return torch.sum(torch.square(vel), dim=1)


def action_rate_l2_clamped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """动作变化率 L2 惩罚，并截断到 [0, 1000]（仿照 Dexsuite），防止动作突变时惩罚爆炸。"""
    return torch.sum(torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1).clamp(0.0, 1000.0)


def hand_object_surface_distance(  # 手部各连杆到物体表面距离的加权和（RobustDexGrasp 的 affordance_reward）
    env: ManagerBasedRLEnv,
    weights: list[float],
    robot_cfg: SceneEntityCfg,
    num_points: int = 256,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Σ_i weights[i] × 各连杆到物体表面最近点的距离 (m): (num_envs,)，≥ 0，配合负的奖励权重使用；不门控、不经过核函数（同教师）。

    robot_cfg.body_names 与 weights 一一对应（必须在 params 中显式给出，并设 preserve_order=True）。
    物体表面用 num_points 个采样点近似（与观测 link_surface_vector 相同）。
    """
    d = fingertip_object_surface_distance(env, num_points, robot_cfg, object_cfg)  # (num_envs, 连杆数)
    return (d * torch.tensor(weights, device=env.device)).sum(dim=-1)


def object_motion_before_lift(  # 抬起前物体运动惩罚（仿照 RobustDexGrasp 的物体速度惩罚）
    env: ManagerBasedRLEnv,
    on_table_lift: float = 0.02,
    max_lin_vel: float = 0.5,
    max_ang_vel: float = 5.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体还在桌面上（升高 < on_table_lift）时的水平线速度和角速度: (num_envs,)，范围 [0, 2]（配合负权重）。

    clamp(|v_xy| / max_lin_vel, 0, 1) + clamp(|ω| / max_ang_vel, 0, 1)。抑制抓起前推、拍、碰倒物体；
    只看水平线速度，竖直向上抬起不扣分；物体抬起后不再惩罚。
    """
    object: RigidObject = env.scene[object_cfg.name]
    lin = (object.data.root_lin_vel_w[:, :2].norm(dim=-1) / max_lin_vel).clamp(max=1.0)
    ang = (object.data.root_ang_vel_w.norm(dim=-1) / max_ang_vel).clamp(max=1.0)
    on_table = object_lift_height(env, object_cfg) < on_table_lift
    return (lin + ang) * on_table


def finger_pair_opposition(  # 四指分别与拇指对向夹持的加权奖励
    env: ManagerBasedRLEnv,
    weights: tuple[float, float, float, float] = (0.4, 0.3, 0.2, 0.1),
    min_force: float = 0.3,
    full_force: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact"),
) -> torch.Tensor:
    """Σ_i weights[i] × S_i × C_i: (num_envs,)，范围 [0, Σ weights]，i = 食指、中指、无名指、小指。

    F_f 为手指 f 所有连杆（名称以 rh_<f>_ 开头）对物体接触力（法向 + 摩擦）的矢量和的世界水平分量（xy）。
    S_i = max(0, -cos(F_拇指, F_i))：夹角超过 90° 才算对向；C_i = min(G_拇指, G_i)，G = clip((|F| - min_force) / (full_force - min_force), 0, 1)：
    拇指与该手指都要有力，一根手指力大不能顶替另一根。只有拇指、只有四指、五指同向时为 0。
    阈值由已有策略的接触力测得：2026-12-07_19-39-12 成功抬起时五指水平力中位数 0.4~2.0 N，1 N / 3 N 时成功抬起（0.09）与失败回合（0.09）分不开，
    阈值越高越差（2 N / 5 N 时成功 0.03 < 失败 0.05）；0.3 N / 1.0 N 时成功抬起 0.31、失败 0.16、只用拇指戳物体的策略（2026-12-09_09-51-55）0.17。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = finger_link_contact_forces(env, sensor_cfg)  # (num_envs, num_filters, 3)
    names = [expr.rsplit("/", 1)[-1] for expr in sensor.cfg.filter_prim_paths_expr]
    f_xy = torch.stack(
        [force[:, [k for k, n in enumerate(names) if n.startswith(f"rh_{f}_")], :2].sum(dim=1)
         for f in ("thumb", "index", "middle", "ring", "little")],
        dim=1,
    )  # (num_envs, 5, 2)
    opposition = (-torch.cosine_similarity(f_xy[:, :1], f_xy[:, 1:], dim=-1, eps=1e-6)).clamp(0.0, 1.0)
    grip = ((f_xy.norm(dim=-1) - min_force) / (full_force - min_force)).clamp(0.0, 1.0)
    pair = torch.minimum(grip[:, :1], grip[:, 1:])
    return (opposition * pair * torch.tensor(weights, device=env.device)).sum(dim=-1)


def finger_press_object_on_table(  # 物体在桌面上时手指向下按压物体的惩罚
    env: ManagerBasedRLEnv,
    on_table_lift: float = 0.02,
    force_deadband: float = 1.0,
    max_force: float = 10.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact"),
) -> torch.Tensor:
    """物体升高 < on_table_lift 时，手指对物体的向下合力: (num_envs,)，范围 [0, 1]（配合负权重）。

    F_down = max(-ΣF_z, 0)（所有手指连杆对物体总接触力（法向 + 摩擦）之和的竖直分量）；clamp((F_down - force_deadband) / max_force, 0, 1)。
    """
    f_down = (-finger_link_contact_forces(env, sensor_cfg)[..., 2].sum(dim=-1)).clamp(min=0.0)  # 法向 + 摩擦
    press = ((f_down - force_deadband) / max_force).clamp(0.0, 1.0)
    return press * (object_lift_height(env, object_cfg) < on_table_lift)


def hand_table_proximity(  # 手离桌面太近的惩罚（仿照 RobustDexGrasp 的 table_reward）
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    min_height: float = 0.002,
    max_height: float = 0.01,
) -> torch.Tensor:
    """各连杆离桌面高度 h 的对数惩罚，取平均: (num_envs,)，范围 [0, log(max_height / min_height)]（配合负权重）。

    -log(clamp(h, min_height, max_height) / max_height)：h >= max_height 为 0，越贴近桌面越大。
    桌面高度为环境原点 z（物体初始中心高度 = 半高）。robot_cfg.body_names 需在 params 中显式给出。
    """
    robot: Articulation = env.scene[robot_cfg.name]
    h = robot.data.body_pos_w[:, robot_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]
    return -torch.log(h.clamp(min_height, max_height) / max_height).mean(dim=-1)


def lifted_arm_posture(  # 抬起后机械臂姿态保持奖励
    env: ManagerBasedRLEnv,
    min_lift: float,
    std: tuple[float, ...],
    asset_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体已抬起（object_is_lifted）时，机械臂各关节离本回合重置关节角（预抓取关节角 default_joint_pos）越近奖励越高: (num_envs,)，范围 [0, 1]。

    各关节 exp(-(Δq_j / std_j)²) 取平均；未抬起时为 0（正奖励，不会让抬起变得不划算）。
    std 按 asset_cfg.joint_ids 的顺序给出（joint_names=["panda_joint.*"] 时为关节 1~7）。
    包含手腕关节 5~7 时也间接约束手掌朝向：2026-12-07_09-50-30 抬起后手腕关节 5、7 平均转 2.47、2.10 rad，手心朝上。
    """
    robot: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    dq = robot.data.joint_pos[:, ids] - robot.data.default_joint_pos[:, ids]
    sigma = torch.tensor(std, device=dq.device)
    posture = torch.exp(-((dq / sigma) ** 2)).mean(dim=-1)
    return posture * object_is_lifted(env, min_lift, object_cfg=object_cfg)
