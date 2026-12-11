# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""
Observation（观测）：策略从环境中获得什么信息。
Coordinate Frame（坐标系）：如何描述物体相对于机器人的位置。
Coordinate Transformation（坐标变换）：如何从世界坐标转换到机器人根坐标系。
Quaternion（四元数）：如何表示和处理机器人姿态。
PyTorch Tensor（张量）：如何同时处理几千个并行环境的数据。
MDP（马尔可夫决策过程）：观测函数如何参与 PPO 强化学习训练。
"""
#主要作用是：计算被抓取物体相对于机器人根坐标系的位置，并将结果作为强化学习策略的一项观测

from __future__ import annotations #类型注解（Type Annotation）

from typing import TYPE_CHECKING

import torch #PyTorch 是一个用于张量运算、自动微分和深度学习的 Python 框架

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg #Scene Entity Configuration（场景实体配置） 用于定位场景中的某个资产，以及需要时选择该资产中的特定关节、刚体等实体
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply, quat_apply_inverse, subtract_frame_transforms #坐标变换函数

if TYPE_CHECKING: #	判断当前代码是否处于静态类型检查语境
    from isaaclab.envs import ManagerBasedRLEnv


# friction_forces_w 的符号：与 force_matrix_w 相同，是作用在传感器刚体（物体）上的力，因此直接相加（+1）。
# 已用实验验证：手指握住物体静止时，手指与手掌的“法向 + 摩擦”竖直合力等于物体重量（2.23 N 对 2.23 N），
# 而“法向 - 摩擦”相差约 4 N。Isaac Lab 自带测试只检查了摩擦力方向的绝对值，没有确定符号。
FRICTION_SIGN = 1.0


def finger_link_contact_forces(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact")
) -> torch.Tensor:
    """各手指连杆对物体的总接触力 = 法向力 + 摩擦力（世界坐标系，作用在物体上）: (num_envs, 手指连杆数, 3)。

    传感器未开启 track_friction_forces 时只有法向力。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = sensor.data.force_matrix_w[:, 0]
    if sensor.data.friction_forces_w is not None:
        force = force + FRICTION_SIGN * sensor.data.friction_forces_w[:, 0]
    return force


def finger_contact_state( #手部接触状态：五根手指各自是否接触物体
    env: ManagerBasedRLEnv,
    threshold: float = 1.0,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact"),
) -> torch.Tensor:
    """五根手指是否接触物体，顺序为 拇指、食指、中指、无名指、小指: (num_envs, 5) float，接触为 1，否则为 0。

    接触传感器装在物体上（单个刚体），filter_prim_paths_expr 逐个列出手指连杆（每条只匹配一个连杆）。
    Isaac Lab 的过滤接触只支持“一个传感器刚体 对 多个过滤刚体”，所以传感器必须放在物体上，
    而不是放在多个手指连杆上（那样 force_matrix_w 恒为 0）。
    force_matrix_w: (num_envs, 1, num_filters, 3)，第 k 列对应 filter_prim_paths_expr[k] 的连杆。
    某根手指上任意一个连杆的接触力 > threshold (N) 即认为该手指接触了物体。手掌不在检测范围内。
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    touch = finger_link_contact_forces(env, sensor_cfg).norm(dim=-1) > threshold  # (num_envs, num_filters)，法向 + 摩擦
    names = [expr.rsplit("/", 1)[-1] for expr in sensor.cfg.filter_prim_paths_expr]
    return torch.stack(
        [
            touch[:, [i for i, n in enumerate(names) if n.startswith(f"rh_{finger}_")]].any(dim=-1)
            for finger in ("thumb", "index", "middle", "ring", "little")
        ],
        dim=-1,
    ).float()


def object_collision_bounds(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """各环境物体碰撞网格的包围盒，物体自身坐标系 (m): (num_envs, 2, 3)，[:, 0] 为最小角、[:, 1] 为最大角。

    由碰撞网格顶点求得，不要求物体原点在包围盒中心（HOT3D、VOMP 的原点在底面）。首次调用时从 USD 读取并缓存。
    """
    if not hasattr(env, "_object_collision_bounds"):
        import numpy as np
        from pxr import Usd, UsdGeom, UsdPhysics

        object: RigidObject = env.scene[object_cfg.name]
        cache = UsdGeom.XformCache()
        bounds = {}
        for root in sim_utils.find_matching_prims(object.cfg.prim_path):
            to_root = cache.GetLocalToWorldTransform(root).GetInverse()
            verts = []
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not (prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.MeshCollisionAPI)):
                    continue
                tf = np.array(cache.GetLocalToWorldTransform(prim) * to_root)  # 行向量约定
                verts.append(np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float) @ tf[:3, :3] + tf[3, :3])
            verts = np.concatenate(verts)
            bounds[str(root.GetPath())] = [verts.min(0), verts.max(0)]
        # 按物理视图中的环境顺序排列
        paths = object.root_physx_view.prim_paths
        env._object_collision_bounds = torch.tensor(np.array([bounds[p] for p in paths]), device=env.device, dtype=torch.float)
    return env._object_collision_bounds


def object_center_pos_w(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """物体中心（碰撞网格包围盒中心）的世界坐标 (m): (num_envs, 3)。原点在包围盒中心时与 root_pos_w 相同。"""
    object: RigidObject = env.scene[object_cfg.name]
    center_b = object_collision_bounds(env, object_cfg).mean(dim=1)  # 物体坐标系
    return object.data.root_pos_w + quat_apply(object.data.root_quat_w, center_b)


def object_lowest_point_z(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """物体最低点相对环境原点的高度 (m): (num_envs,)。取 256 个表面采样点（同 object_surface_points）中最低的一个。"""
    object: RigidObject = env.scene[object_cfg.name]
    points = object_surface_points(env, 256, object_cfg)  # (num_envs, 256, 3) 物体坐标系
    quat = object.data.root_quat_w[:, None].expand(-1, points.shape[1], -1)
    z_w = object.data.root_pos_w[:, None, 2] + quat_apply(quat, points)[..., 2]
    return z_w.min(dim=1).values - env.scene.env_origins[:, 2]


def object_rest_heights(
    env: ManagerBasedRLEnv, settle_steps: int = 10, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """物体在桌面上落稳后的中心高度、最低点高度（相对环境原点，m）: (num_envs, 2)，作为升高量的基准。

    重置后物体会下沉、歪倒再停稳（HANDAL 中心下降 0.2~2.2 cm，ladle 会转约 7°），每回合第 settle_steps 步记录一次
    （物体第 8 步前都已停稳，手最早约第 20 步才碰到物体）。同一环境的物体固定、重置时只绕竖直轴转，落稳高度每回合相同，
    记录前沿用上一回合的值；第一次记录前用重置时的高度（默认原点高 + 物体坐标系中的中心 z、最低采样点 z）。
    """
    object: RigidObject = env.scene[object_cfg.name]
    if not hasattr(env, "_object_rest_heights"):
        z0 = object.data.default_root_state[:, 2]
        center_b = object_collision_bounds(env, object_cfg).mean(dim=1)[:, 2]
        lowest_b = object_surface_points(env, 256, object_cfg)[..., 2].min(dim=1).values
        env._object_rest_heights = torch.stack([z0 + center_b, z0 + lowest_b], dim=-1)
    settled = env.episode_length_buf == settle_steps
    if settled.any():
        center = object_center_pos_w(env, object_cfg)[:, 2] - env.scene.env_origins[:, 2]
        now = torch.stack([center, object_lowest_point_z(env, object_cfg)], dim=-1)
        env._object_rest_heights = torch.where(settled[:, None], now, env._object_rest_heights)
    return env._object_rest_heights


def object_lift_height(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """物体中心相对落稳后（见 object_rest_heights）的升高量 (m): (num_envs,)。与 DemoGrasp、RobustDexGrasp 的举起判定相同。

    用中心而不用原点：原点在底面的高物体、宽口容器侧倒时原点会升高 14~22 cm，中心只升高约半个高度差。
    """
    center = object_center_pos_w(env, object_cfg)[:, 2] - env.scene.env_origins[:, 2]
    return center - object_rest_heights(env, object_cfg=object_cfg)[:, 0]


def _object_trimesh(root):
    """root 下所有网格合并成一个 trimesh 网格，root 坐标系。"""
    import numpy as np
    import trimesh
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    to_root = cache.GetLocalToWorldTransform(root).GetInverse()
    meshes = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        tf = np.array(cache.GetLocalToWorldTransform(prim) * to_root)  # 行向量约定
        verts = np.array(mesh.GetPointsAttr().Get(), dtype=float) @ tf[:3, :3] + tf[3, :3]
        idx, faces, k = np.array(mesh.GetFaceVertexIndicesAttr().Get()), [], 0
        for c in mesh.GetFaceVertexCountsAttr().Get():
            faces += [(idx[k], idx[k + j], idx[k + j + 1]) for j in range(1, c - 1)]
            k += c
        meshes.append(trimesh.Trimesh(verts, np.array(faces), process=False))
    return trimesh.util.concatenate(meshes)


def _sample_surface_points(mesh, num_points: int) -> torch.Tensor:
    """在网格 mesh（_object_trimesh 的结果）表面上取 num_points 个点，网格坐标系: (num_points, 3)。"""
    import numpy as np
    import trimesh

    dense, _ = trimesh.sample.sample_surface(mesh, 20000, seed=0)
    dense = np.asarray(dense)
    # 固定方向取点：单位球面上均匀分布的 num_points 个方向（斐波那契球），按包围盒归一化后取最接近该方向的表面点。
    # 不同物体的第 k 个点对应同一方位，形状相近的物体得到相近的观测。
    k = np.arange(num_points) + 0.5
    z, phi = 1 - 2 * k / num_points, np.pi * (1 + 5**0.5) * k
    dirs = np.stack([np.sqrt(1 - z**2) * np.cos(phi), np.sqrt(1 - z**2) * np.sin(phi), z], axis=1)
    center, half = (dense.max(0) + dense.min(0)) / 2, (dense.max(0) - dense.min(0)) / 2
    unit = (dense - center) / half
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    return torch.tensor(dense[(dirs @ unit.T).argmax(axis=1)], dtype=torch.float)


def object_surface_points(
    env: ManagerBasedRLEnv, num_points: int, object_cfg: SceneEntityCfg = SceneEntityCfg("object")
) -> torch.Tensor:
    """各环境物体的表面采样点，物体自身坐标系 (m): (num_envs, num_points, 3)。

    每种点数首次调用时采样并缓存（点云观测 64 个、指尖距离 256 个），同种物体只采一次。
    """
    if not hasattr(env, "_object_surface_points"):
        env._object_surface_points = {}
    if num_points not in env._object_surface_points:
        prims = {str(p.GetPath()): p for p in sim_utils.find_matching_prims(env.scene[object_cfg.name].cfg.prim_path)}
        clouds, out = {}, []
        for path in env.scene[object_cfg.name].root_physx_view.prim_paths:
            prim = prims[path]
            # 引用的 USD 文件相同即为同种物体
            key = tuple(spec.layer.identifier for spec in prim.GetPrimStack())
            if key not in clouds:
                clouds[key] = _sample_surface_points(_object_trimesh(prim), num_points)
            out.append(clouds[key])
        env._object_surface_points[num_points] = torch.stack(out).to(env.device)
    return env._object_surface_points[num_points]


def object_lowest_point_lift(env: ManagerBasedRLEnv, object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """物体最低点相对落稳后（见 object_rest_heights）的升高量 (m): (num_envs,)。

    物体被推翻、斜立时中心会升高（宽口碗侧立约 7.5 cm），最低点仍贴着桌面约为 0；只有整个物体离开桌面才大于 0。
    """
    return object_lowest_point_z(env, object_cfg) - object_rest_heights(env, object_cfg=object_cfg)[:, 1]


def object_visible_center(
    env: ManagerBasedRLEnv,
    num_points: int = 200,
    view_height: float = 0.20,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """从物体正上方看到的表面点的均值（可见点中心），物体自身坐标系 (m): (num_envs, 3)。

    仿照 RobustDexGrasp 教师（train.py：从相机位置向物体 200 个点打射线，取与网格的第一个交点为可见点，可见点均值作为物体中心）：
    视点在包围盒中心正上方 view_height（20 cm），向 num_points 个表面采样点（同 object_surface_points 的取点）
    打射线，取与网格的第一个交点；没有交点时用包围盒中心。
    物体默认朝向为单位四元数，重置时只绕竖直轴转，视点在物体坐标系中固定，每种物体只在首次调用时计算一次并缓存。
    """
    import numpy as np

    if not hasattr(env, "_object_visible_center"):
        env._object_visible_center = {}
    if (num_points, view_height) not in env._object_visible_center:
        object: RigidObject = env.scene[object_cfg.name]
        center_b = object_collision_bounds(env, object_cfg).mean(dim=1).cpu().numpy()
        prims = {str(p.GetPath()): p for p in sim_utils.find_matching_prims(object.cfg.prim_path)}
        centers, out = {}, []
        for i, path in enumerate(object.root_physx_view.prim_paths):
            prim = prims[path]
            key = tuple(spec.layer.identifier for spec in prim.GetPrimStack())  # 引用的 USD 文件相同即为同种物体
            if key not in centers:
                mesh = _object_trimesh(prim)
                points = _sample_surface_points(mesh, num_points).numpy()
                eye = center_b[i] + np.array([0.0, 0.0, view_height])
                dirs = points - eye
                dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                hits, _, _ = mesh.ray.intersects_location(np.repeat(eye[None], num_points, 0), dirs, multiple_hits=False)
                centers[key] = torch.tensor(hits.mean(0) if len(hits) > 0 else center_b[i], dtype=torch.float)
            out.append(centers[key])
        env._object_visible_center[(num_points, view_height)] = torch.stack(out).to(env.device)
    return env._object_visible_center[(num_points, view_height)]




def finger_contact_forces(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact")
) -> torch.Tensor:
    """五根手指对物体的总接触力（法向 + 摩擦，各连杆合力，世界坐标系），顺序为 拇指、食指、中指、无名指、小指: (num_envs, 5, 3)。"""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    force = finger_link_contact_forces(env, sensor_cfg)  # (num_envs, num_filters, 3)
    names = [expr.rsplit("/", 1)[-1] for expr in sensor.cfg.filter_prim_paths_expr]
    return torch.stack(
        [
            force[:, [i for i, n in enumerate(names) if n.startswith(f"rh_{finger}_")]].sum(dim=1)
            for finger in ("thumb", "index", "middle", "ring", "little")
        ],
        dim=1,
    )








def fingertip_object_surface_distance(  # 各指尖到物体表面的距离
    env: ManagerBasedRLEnv,
    num_points: int = 256,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["rh_thumb_tip", "rh_index_tip", "rh_middle_tip", "rh_ring_tip", "rh_little_tip"]),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """各指尖到物体表面的最近距离 (m): (num_envs, 指尖数)。

    用物体表面 num_points 个采样点近似：取指尖到这些点的最小距离（10 cm 左右的物体点间距约 1~2 cm，接触时也不为 0）。
    """
    robot: Articulation = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    points = object_surface_points(env, num_points, object_cfg)  # (num_envs, P, 3) 物体坐标系
    points_w = quat_apply(object.data.root_quat_w[:, None].expand(-1, num_points, -1), points) + object.data.root_pos_w[:, None]
    tips_w = robot.data.body_pos_w[:, robot_cfg.body_ids]  # (num_envs, T, 3)
    return torch.cdist(tips_w, points_w).amin(dim=-1)


def joint_target_error(  # 关节目标角与当前角之差（仿照 RobustDexGrasp 教师观测 target - q）
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """PD 目标角 - 当前关节角 (rad): (num_envs, 关节数)。

    累加式关节位置动作的目标角是内部状态，策略需要观测它；手指被物体挡住时该值不为 0，也反映握力大小。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_pos_target[:, asset_cfg.joint_ids] - asset.data.joint_pos[:, asset_cfg.joint_ids]


def joint_pos_rel_nominal(  # 关节角相对固定初始关节角（教师 gc_r）
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """关节角 - 固定初始关节角 (rad): (num_envs, 关节数)。

    预抓取重置（events.reset_robot_to_pregrasp）把每回合的预抓取关节角写进 default_joint_pos，
    Isaac Lab 的 joint_pos_rel 会变成相对预抓取的角度，看不到机械臂的绝对姿态；这里改为相对第一次重置前保存的
    初始关节角 env._nominal_joint_pos（未使用预抓取重置时与 joint_pos_rel 相同）。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    nominal = getattr(env, "_nominal_joint_pos", asset.data.default_joint_pos)
    return asset.data.joint_pos[:, asset_cfg.joint_ids] - nominal[:, asset_cfg.joint_ids]


##
# 仿照 RobustDexGrasp 教师的观测（actor、critic 输入相同，特权信息对称）
##


def link_height_above_table(  # 连杆离桌面高度（教师的 joint_height_w、arm_height_w）
    env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """所选连杆原点离桌面的高度 (m): (num_envs, 连杆数)。桌面在环境原点高度（与 hand_table_proximity 相同）。"""
    robot: Articulation = env.scene[robot_cfg.name]
    return robot.data.body_pos_w[:, robot_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]


def link_object_surface_vector(  # 连杆到物体表面最近点的向量（教师的 af_vec）
    env: ManagerBasedRLEnv,
    num_points: int = 256,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    palm_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="rh_hand_base"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """各连杆原点指向物体表面最近采样点的向量，手掌坐标系 (m)，展平: (num_envs, 连杆数 * 3)。

    教师用物体完整点云求最近点（特权信息）；这里用 num_points 个表面采样点近似。palm_cfg 需给出唯一的 body_names。
    """
    robot: Articulation = env.scene[robot_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]
    points = object_surface_points(env, num_points, object_cfg)  # (num_envs, P, 3) 物体坐标系
    points_w = quat_apply(object.data.root_quat_w[:, None].expand(-1, num_points, -1), points) + object.data.root_pos_w[:, None]
    links_w = robot.data.body_pos_w[:, robot_cfg.body_ids]  # (num_envs, L, 3)
    idx = torch.cdist(links_w, points_w).argmin(dim=-1)  # (num_envs, L)
    nearest = torch.gather(points_w, 1, idx[..., None].expand(-1, -1, 3))
    quat = robot.data.body_quat_w[:, palm_cfg.body_ids[0]]
    vec = quat_apply_inverse(quat[:, None].expand(-1, links_w.shape[1], -1), nearest - links_w)
    return vec.flatten(1)


def finger_contact_force_norm(  # 五指接触力大小（教师的 impulses_r_af）
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg = SceneEntityCfg("finger_object_contact")
) -> torch.Tensor:
    """五根手指对物体的总接触力大小（法向 + 摩擦）(N)，顺序为 拇指、食指、中指、无名指、小指: (num_envs, 5)。"""
    return finger_contact_forces(env, sensor_cfg).norm(dim=-1)


def grasp_center_position(  # 抓握中心位置（教师的 hand_center_w）
    env: ManagerBasedRLEnv, ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")
) -> torch.Tensor:
    """抓握中心相对环境原点的位置 (m): (num_envs, 3)。"""
    ee_frame = env.scene[ee_frame_cfg.name]
    return ee_frame.data.target_pos_w[:, 0] - env.scene.env_origins


def hand_orientation_6d(  # 手掌朝向（替代教师的两组手腕欧拉角）
    env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="rh_hand_base")
) -> torch.Tensor:
    """手掌在机器人根坐标系中的旋转矩阵前两列 (num_envs, 6)。欧拉角在 ±π 处跳变，6D 表示连续。robot_cfg 需给出唯一的 body_names。"""
    robot: Articulation = env.scene[robot_cfg.name]
    _, quat = subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w,
        robot.data.body_pos_w[:, robot_cfg.body_ids[0]], robot.data.body_quat_w[:, robot_cfg.body_ids[0]],
    )
    ex = torch.zeros_like(quat[:, :3]); ex[:, 0] = 1.0
    ey = torch.zeros_like(quat[:, :3]); ey[:, 1] = 1.0
    return torch.cat([quat_apply(quat, ex), quat_apply(quat, ey)], dim=-1)


def object_goal_relative_position(  # 目标位置相对物体的位置差
    env: ManagerBasedRLEnv,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """目标位置 - 物体中心位置，机器人根坐标系 (m): (num_envs, 3)。

    直接给出“还差多少、往哪个方向”。2026-12-02_10-04-44 只给目标绝对位置时，x（0.6~0.8）、z（0.25~0.5）均值大、变化小，
    网络第一层对 x/z 输入的权重一直停在初始值附近，策略只跟随目标 y。
    """
    robot: Articulation = env.scene[robot_cfg.name]
    object_pos_b, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, object_center_pos_w(env, object_cfg))
    return env.command_manager.get_command(command_name)[:, :3] - object_pos_b
