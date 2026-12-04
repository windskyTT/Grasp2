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
    finger_contact_state,
    finger_link_contact_forces,
    fingertip_object_surface_distance,
    object_lift_height,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_lift( #物体抬升奖励
    env: ManagerBasedRLEnv,
    min_lift: float,
    partial_ratio: float = 1.0 / 3.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体中心相对初始位置的升高量 h (m) 的奖励: (num_envs,)，范围 [0, 1]。

    0 < h < min_lift：partial_ratio * h / min_lift，连续引导往上抬；h >= min_lift：1（总奖励）。
    min_lift 应大于物体在桌面上翻倒、斜立时中心能升高的最大值（HOPE 物体为 3.3 cm，YCB + UniDex 物体约 3.6 cm，tank 竖起）。
    """
    lift = object_lift_height(env, object_cfg)
    return torch.where(lift >= min_lift, 1.0, partial_ratio * (lift / min_lift).clamp(0.0, 1.0))


def object_goal_distance(  # 目标位置跟踪奖励
    env: ManagerBasedRLEnv,
    std: float,
    min_lift: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """物体中心到目标位置的距离 d 的 tanh 核奖励 1 - tanh(d / std): (num_envs,)，范围 [0, 1]。

    只在物体中心相对初始升高 >= min_lift 时给分（与 object_lift 的满分条件一致）。不加接触门控（与 object_lift 相同）：
    不握住物体时无法一直保持在 min_lift 以上；手掌不在接触传感器内，门控会让握稳时的得分随指尖接触力忽有忽无。
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    # 目标位置由机器人根坐标系转换到世界坐标系
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3])
    distance = torch.norm(des_pos_w - object.data.root_pos_w, dim=1)
    return (object_lift_height(env, object_cfg) >= min_lift) * (1 - torch.tanh(distance / std))


def object_ee_distance( # Franka Panda 末端执行器距离方块有多远，并将距离转换为奖励
    env: ManagerBasedRLEnv,
    std: float, #距离奖励的尺度参数
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Reward the agent for reaching the object using tanh-kernel.采用 tanh 核函数计算接近奖励"""
    # extract the used quantities (to enable type-hinting)
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    # Target object position: (num_envs, 3) 目标物体张量形状
    cube_pos_w = object.data.root_pos_w
    # End-effector position: (num_envs, 3)
    ee_w = ee_frame.data.target_pos_w[..., 0, :] #（并行环境数，被FrameTransformer跟踪的目标坐标系数量，三维坐标）
    # Distance of the end-effector to the object: (num_envs,)
    object_ee_distance = torch.norm(cube_pos_w - ee_w, dim=1) #计算方块与末端执行器之间的欧几里得距离

    return 1 - torch.tanh(object_ee_distance / std) #将距离映射为 0～1 之间的连续奖励


##
# 灵巧手抓取奖励（Inspire RH56DFX）
##


def _ee_object_distance(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg, ee_frame_cfg: SceneEntityCfg) -> torch.Tensor:
    """抓握中心（ee_frame 的第一个目标坐标系）到物体中心的距离: (num_envs,)"""
    object: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    return torch.norm(object.data.root_pos_w - ee_frame.data.target_pos_w[..., 0, :], dim=1)


##
# 手指-物体接触奖励（仿照 Isaac-Dexsuite-Kuka-Allegro-Lift-v0 的 good_finger_contact）
##


def _finger_object_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float #接触力阈值
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 (拇指是否接触物体, 其余四指中接触物体的手指数)，形状均为 (num_envs,)。接触判定见 finger_contact_state。"""
    touch = finger_contact_state(env, threshold, sensor_cfg) > 0.5  # (num_envs, 5)：拇指、食指、中指、无名指、小指
    return touch[:, 0], touch[:, 1:].sum(dim=-1) #拇指是否与物体接触；其余四根手指中，有多少根与物体接触


def good_finger_contact(  # 有效抓握接触判定（接触门控）
    env: ManagerBasedRLEnv,
    threshold: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact"),
) -> torch.Tensor:
    """拇指与至少一根其他手指同时接触物体（接触力 > threshold N）时为 1，否则为 0: (num_envs,) float。

    用作 good_finger_contact 奖励（与 2026-11-23_11-06-47 相同）。
    """
    thumb, others = _finger_object_contact(env, sensor_cfg, threshold)
    return (thumb & (others > 0)).float()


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


def hand_object_surface_distance(  # 手部连杆接近物体表面奖励（仿照 RobustDexGrasp 的逐连杆加权距离）
    env: ManagerBasedRLEnv,
    std: float,
    weights: list[float],
    robot_cfg: SceneEntityCfg,
    num_points: int = 256,
    gate_distance: float | None = None,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """各连杆到物体表面最近点的距离，用 tanh 核映射到 (0, 1] 后按 weights 加权平均: (num_envs,)，范围 [0, 1]。

    robot_cfg.body_names 与 weights 一一对应（必须在 params 中显式给出，并设 preserve_order=True）。
    拇指权重加大，避免拇指转开、不与四指相对；用表面距离而不是到物体中心的距离，大小不同的物体都能贴上表面。
    gate_distance: 若给定，只有抓握中心到物体中心的距离小于该值时才给奖励。
    """
    d = fingertip_object_surface_distance(env, num_points, robot_cfg, object_cfg)  # (num_envs, 连杆数)
    w = torch.tensor(weights, device=env.device)
    reward = ((1.0 - torch.tanh(d / std)) * w).sum(dim=-1) / w.sum()
    if gate_distance is not None:
        reward = reward * (_ee_object_distance(env, object_cfg, ee_frame_cfg) < gate_distance)
    return reward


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


def finger_horizontal_force(  # 手指水平夹持力奖励（仿照 RobustDexGrasp 的 affordance_impulse_reward）
    env: ManagerBasedRLEnv,
    finger_max_force: float = 10.0,
    thumb_max_force: float = 20.0,
    contact_threshold: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact"),
) -> torch.Tensor:
    """各手指对物体总接触力（法向 + 摩擦）的水平分量，截断后加权求和，再乘以对向系数和有效接触: (num_envs,)，范围 [0, 1]。

    每根手指合力的水平分量 |F_xy| 除以上限（拇指 thumb_max_force，四指 finger_max_force）并截断到 1；
    拇指权重 1/2，四指各 1/8。竖直方向的力不计分，从上往下按物体得不到分。
    对向系数 (1 - cos(拇指水平合力, 四指水平合力)) / 2：同向推物体为 0，正对夹为 1。
    再乘以 good_finger_contact（拇指与另一根手指同时接触）：拇指不受力时对向系数退化为 0.5，用它压到 0。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = finger_link_contact_forces(env, sensor_cfg)  # (num_envs, 手指连杆数, 3)，法向 + 摩擦
    names = [expr.rsplit("/", 1)[-1] for expr in sensor.cfg.filter_prim_paths_expr]
    reward = torch.zeros(env.num_envs, device=env.device)
    f_thumb = f_others = 0.0
    for finger, max_force, weight in (
        ("thumb", thumb_max_force, 0.5),
        ("index", finger_max_force, 0.125),
        ("middle", finger_max_force, 0.125),
        ("ring", finger_max_force, 0.125),
        ("little", finger_max_force, 0.125),
    ):
        ids = [i for i, n in enumerate(names) if n.startswith(f"rh_{finger}_")]
        f_xy = force[:, ids].sum(dim=1)[:, :2]
        reward += weight * (f_xy.norm(dim=-1) / max_force).clamp(max=1.0)
        if finger == "thumb":
            f_thumb = f_xy
        else:
            f_others = f_others + f_xy
    opposition = 0.5 * (1.0 - torch.cosine_similarity(f_thumb, f_others, dim=-1))
    return reward * opposition * good_finger_contact(env, contact_threshold, sensor_cfg)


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
