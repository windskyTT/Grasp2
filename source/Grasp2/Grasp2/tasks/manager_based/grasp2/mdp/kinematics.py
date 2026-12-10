# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""串联链正运动学与几何雅可比（PyTorch 批量计算，按 URDF 的关节链），供预抓取 IK 使用。

预抓取 IK 若用 PhysX 求运动学，每轮迭代都要更新全部环境的运动学（训练时每个控制步都有环境重置），很慢；
这里直接在张量上算，可同时为每个环境的全部候选朝向求解。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import torch


def _rpy_to_matrix(rpy: list[float]) -> torch.Tensor:
    """URDF rpy（绕固定轴 X、Y、Z 依次转）→ 旋转矩阵 Rz(y) Ry(p) Rx(r)。"""
    r, p, y = (torch.tensor(v, dtype=torch.float64) for v in rpy)
    rx = torch.tensor([[1, 0, 0], [0, torch.cos(r), -torch.sin(r)], [0, torch.sin(r), torch.cos(r)]], dtype=torch.float64)
    ry = torch.tensor([[torch.cos(p), 0, torch.sin(p)], [0, 1, 0], [-torch.sin(p), 0, torch.cos(p)]], dtype=torch.float64)
    rz = torch.tensor([[torch.cos(y), -torch.sin(y), 0], [torch.sin(y), torch.cos(y), 0], [0, 0, 1]], dtype=torch.float64)
    return rz @ ry @ rx


class SerialChain:
    """URDF 中 base_link → tip_link 的串联链：转动关节按出现顺序对应 joint_names，固定关节并入相邻变换。"""

    def __init__(self, urdf_path: str, base_link: str, tip_link: str, device: str):
        root = ET.parse(urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], tip_link
        while link != base_link:
            joint = by_child[link]
            chain.append(joint)
            link = joint.find("parent").get("link")
        chain.reverse()
        # 每段：(原点 4x4，转动轴或 None)
        self.joint_names: list[str] = []
        segments = []
        for joint in chain:
            origin = joint.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0, 0.0, 0.0]
            tf = torch.eye(4, dtype=torch.float64)
            tf[:3, :3] = _rpy_to_matrix(rpy)
            tf[:3, 3] = torch.tensor(xyz, dtype=torch.float64)
            if joint.get("type") in ("revolute", "continuous"):
                axis = torch.tensor([float(v) for v in joint.find("axis").get("xyz").split()], dtype=torch.float64)
                segments.append((tf, axis / axis.norm()))
                self.joint_names.append(joint.get("name"))
            else:
                segments.append((tf, None))
        # 合并连续的固定变换：转动关节 i 之前的变换 pre[i]，以及最后一个转动关节之后到末端的变换 tail
        self._pre, self._axes = [], []
        acc = torch.eye(4, dtype=torch.float64)
        for tf, axis in segments:
            acc = acc @ tf
            if axis is not None:
                self._pre.append(acc.to(device, torch.float32))
                self._axes.append(axis.to(device, torch.float32))
                acc = torch.eye(4, dtype=torch.float64)
        self._tail = acc.to(device, torch.float32)
        # 转动轴都是 ±z（Franka）时走快速路径：7 个关节的旋转一次构造、与固定变换一次批量相乘，关节原点和轴直接取累积变换的第 4、3 列
        self._pre_stack = torch.stack(self._pre)  # (n, 4, 4)
        axes = torch.stack(self._axes)
        self._z_sign = axes[:, 2].clone()
        self._all_z = bool((axes[:, :2].abs() < 1e-6).all() and (axes[:, 2].abs() > 1 - 1e-6).all())

    def forward(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """q: (B, 关节数) → 末端在 base_link 坐标系的 4x4 变换 (B, 4, 4)，以及几何雅可比 (B, 6, 关节数)
        （前 3 行线速度、后 3 行角速度，base_link 坐标系，对应末端原点）。"""
        if self._all_z:
            return self._forward_z(q)
        b = q.shape[0]
        tf = torch.eye(4, device=q.device).expand(b, 4, 4).clone()
        origins, axes = [], []
        for i, (pre, axis) in enumerate(zip(self._pre, self._axes)):
            tf = tf @ pre
            origins.append(tf[:, :3, 3])
            axes.append(tf[:, :3, :3] @ axis)
            tf = tf @ _axis_angle_tf(axis, q[:, i])
        tf = tf @ self._tail
        p_end = tf[:, :3, 3]
        z = torch.stack(axes, dim=2)  # (B, 3, n)
        o = torch.stack(origins, dim=2)
        jv = torch.cross(z, p_end[:, :, None] - o, dim=1)
        return tf, torch.cat([jv, z], dim=1)

    def _forward_z(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """转动轴都是 ±z 时的 forward（结果相同，GPU 上算子数少很多）。"""
        a = q * self._z_sign
        c, s = torch.cos(a), torch.sin(a)
        o, one = torch.zeros_like(c), torch.ones_like(c)
        rz = torch.stack([c, -s, o, o, s, c, o, o, o, o, one, o, o, o, o, one], dim=-1).reshape(*q.shape, 4, 4)
        seg = self._pre_stack @ rz  # (B, n, 4, 4)：第 i 段 = 固定变换 × 绕 z 转 q_i
        frames = [seg[:, 0]]
        for i in range(1, seg.shape[1]):
            frames.append(frames[-1] @ seg[:, i])
        tf = frames[-1] @ self._tail
        frames = torch.stack(frames, dim=1)  # (B, n, 4, 4)：绕 z 转动不改变关节坐标系的原点和 z 轴
        z = frames[..., :3, 2] * self._z_sign[:, None]  # (B, n, 3)
        jv = torch.cross(z, tf[:, None, :3, 3] - frames[..., :3, 3], dim=-1)
        return tf, torch.cat([jv, z], dim=-1).transpose(1, 2)


def _axis_angle_tf(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """绕单位轴 axis 转 angle (B,) 的 4x4 变换 (B, 4, 4)（Rodrigues 公式）。"""
    b = angle.shape[0]
    k = torch.zeros(3, 3, device=angle.device)
    k[0, 1], k[0, 2], k[1, 0], k[1, 2], k[2, 0], k[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    tf = torch.eye(4, device=angle.device).expand(b, 4, 4).clone()
    tf[:, :3, :3] = torch.eye(3, device=angle.device) + s * k + (1 - c) * (k @ k)
    return tf
