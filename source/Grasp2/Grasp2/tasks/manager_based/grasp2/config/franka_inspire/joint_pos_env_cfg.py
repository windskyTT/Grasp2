# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Franka + Inspire RH56DFX 灵巧手 的 Grasp2 抓取环境配置（关节位置控制）
# 在通用 LiftEnvCfg 的基础上：
#   - 机器人换成 FRANKA_INSPIRE_HIGH_PD_CFG，USD 换成 DemoGrasp 式安装（L 形转接件）
#   - 机械臂 7 个关节 + 灵巧手 6 个主动关节，全部使用累加式关节位置控制
#   - 末端坐标系 ee_frame 放在拇指与食指的对夹点（抓握中心）
#   - 每回合重置时机械臂直接放到预抓取位姿（仿照 RobustDexGrasp 教师，见 mdp/events.py 的 reset_robot_to_pregrasp）；
#     play 时从初始位姿插值靠近预抓取位姿后再交给策略

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.wrappers import MultiUsdFileCfg
from isaaclab.utils import configclass

from ... import mdp
from ...lift_env_cfg import LiftEnvCfg
from .object_datasets import object_max_convex_hulls, object_usd_paths

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from Grasp2.robots.frank_inspire import (  # isort: skip
    FRANKA_INSPIRE_HIGH_PD_CFG,
    FRANKA_INSPIRE_USD_PATH,
    INSPIRE_ACTIVE_JOINTS,
)

# 机器人 USD：DemoGrasp 式安装（panda_link8 -> L 形转接件 dg_L_flange -> 手），
# 由 assets/robots/build_franka_inspire_urdf.py --mount demograsp 生成。
FRANKA_INSPIRE_DG_USD_PATH = FRANKA_INSPIRE_USD_PATH.replace("franka_inspire/franka_inspire.usd", "franka_inspire_dg/franka_inspire_dg.usd")

# 抓取物体数据集（见 object_datasets.py：hope、ycb_unidex、hot3d、handal、vomp）
OBJECT_DATASET = "handal"

# 机械臂初始关节角（按 docs/L形_insprie.png；预抓取 IK 的起点、play 插值靠近的起点，观测 joint_pos 的参考）：肩后仰、肘在底座后上方、前臂向前伸展；
# j3=j5=0 且 j6=j2-j4，panda_link8 的 z 轴竖直向下——手掌朝下、手指水平朝前，抓握中心（拇指与食指对夹点）约在 (0.61, 0.05, 0.43) m。
# 肘关节 j4 离下限 0.77 rad（原位姿压在下限附近）。
ARM_INIT_JOINT_POS = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.55,
    "panda_joint3": 0.0,
    "panda_joint4": -2.30,
    "panda_joint5": 0.0,
    "panda_joint6": 1.75,
    "panda_joint7": -0.087,
}
# 灵巧手初始状态：参考抓取的预抓取手型——拇指侧摆 0.596 rad 转到四指对面并伸直，四指完全张开（关节下限 0）。
HAND_INIT_JOINT_POS = {
    "rh_thumb_1_joint": 0.596,
    "rh_thumb_2_joint": 0.0,
    "rh_thumb_3_joint": 0.0,
    "rh_thumb_4_joint": 0.0,
    "rh_(index|middle|ring|little)_1_joint": 0.0,
    "rh_(index|middle|ring|little)_2_joint": 0.0,
}
# 五根手指上所有带碰撞体的连杆（不含手掌），用于手指-物体接触检测
INSPIRE_FINGER_COLLISION_LINKS = [
    "rh_thumb_1", "rh_thumb_2", "rh_thumb_rubber_1", "rh_thumb_3", "rh_thumb_rubber_2",
    "rh_thumb_4", "rh_thumb_rubber_3", "rh_thumb_pad", "rh_thumb_tip",
] + [
    f"rh_{finger}_{part}"
    for finger in ("index", "middle", "ring", "little")
    for part in ("1", "rubber_1", "2", "rubber_2", "pad", "tip")
]

# 执行器刚度 (N·m/rad) 与阻尼 (N·m·s/rad)：恢复成 2026-11-23_11-06-47 的值（当时 frank_inspire.py 中的高 PD 增益）
ARM_STIFFNESS, ARM_DAMPING = 400.0, 80.0
HAND_STIFFNESS, HAND_DAMPING = 20.0, 1.0
# 灵巧手执行器力矩上限 (N·m)：frank_inspire.py 中为 5（注释“抓不住再加大”），改为 URDF 标称值 10。
# 2026-12-05_09-04-29 中 1~2.27 kg 的物体握住后提不起来（握持时手指总接触力 13~35 N）
HAND_EFFORT_LIMIT = 10.0

# 抓握中心在 rh_hand_base 坐标系下的位置（rh_hand_base 的 -X 方向为手掌法向，手指沿 +Y）：拇指与食指的对夹点。
# 手在空中各手指同时闭合时，拇指尖与食指尖最近相距 2.9 cm，取此时两者的中点。
# 原为手掌中心正下方 2.7 cm 的 (-0.054, 0.07, 0.014)：2026-12-05_21-41-48 的策略把物体放在对夹点附近（沿手指方向 +5~8 cm），
# 而 reaching_object、hand_surface_reaching 的门控以原抓握中心计算，两者相差约 7 cm
GRASP_CENTER_OFFSET = (-0.051, 0.140, 0.042)

# 预抓取（reset_robot_to_pregrasp）：抓握中心在物体可见点中心（从正上方 20 cm 向 200 个表面点打射线的交点均值）沿接近方向 25 cm 处（同 RobustDexGrasp 教师的 0.25 m）。
# 接近方向只从正上方；每个方向绕接近轴取 8 个手指方向，全部解 IK，在收敛的朝向中按物体沿对夹方向的宽度挑选。
PREGRASP_DISTANCE = 0.25
# 对夹方向（rh_hand_base 坐标系）：手张开时拇指指腹 → 食指指腹的单位向量，两者相距 10.4 cm（指尖相距 11.6 cm）
PINCH_AXIS = (0.518, 0.736, -0.437)
# 物体沿对夹方向的宽度上限：超过时该朝向加 10 分（都超过时取宽度最小的朝向）；教师 Allegro 为 0.18 m
PREGRASP_MAX_WIDTH = 0.08
# play 插值靠近步数（80 步，1.6 s）：前 60 步机械臂由初始关节角线性插值到预抓取关节角，后 20 步保持，期间忽略策略动作、手保持张开。
# 40 步（0.8 s）时关节最大要转 1.7 rad，实际角落后目标 0.1~0.4 rad
PLAY_APPROACH_STEPS = 80
# 物体质量上限 (kg)：仿照 RobustDexGrasp（训练物体 URDF 质量都 <= 0.25 kg，多数正好 0.25 kg）；更轻的物体用 USD 自带的值。
# HOT3D 中 frozen_vegetable_block、foam_roller 1.0 kg，birdhouse、megaphone 1.5 kg，dumbbell 2.27 kg，握力不够提起
OBJECT_MAX_MASS = 0.25


@configclass
class FrankaInspireCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # 机器人：Franka + Inspire 右手，覆盖初始关节角（每回合动作的目标角从这里开始累加）
        # 打开接触力上报（在 spawn 的副本上设置，不改 frank_inspire.py），供 arm_contact 传感器使用
        self.scene.robot = FRANKA_INSPIRE_HIGH_PD_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=FRANKA_INSPIRE_HIGH_PD_CFG.spawn.replace(
                usd_path=FRANKA_INSPIRE_DG_USD_PATH,
                activate_contact_sensors=True,
            ),
        )
        self.scene.robot.init_state.joint_pos = {**ARM_INIT_JOINT_POS, **HAND_INIT_JOINT_POS}
        # 目标位姿命令的参考刚体（只用于调试显示当前手掌位姿；目标位置在机器人根坐标系中采样）
        self.commands.object_pose.body_name = "rh_hand_base"
        # 执行器刚度 / 阻尼、灵巧手力矩上限：只在本任务的副本上覆盖，不影响 frank_inspire.py；机械臂力矩上限不变
        act = self.scene.robot.actuators
        self.scene.robot.actuators = {
            "panda_shoulder": act["panda_shoulder"].replace(stiffness=ARM_STIFFNESS, damping=ARM_DAMPING),
            "panda_forearm": act["panda_forearm"].replace(stiffness=ARM_STIFFNESS, damping=ARM_DAMPING),
            "inspire_hand": act["inspire_hand"].replace(
                stiffness=HAND_STIFFNESS, damping=HAND_DAMPING, effort_limit_sim=HAND_EFFORT_LIMIT
            ),
        }

        # 机械臂连杆接触传感器：只覆盖 panda_link*（不含灵巧手），用于惩罚手以外的部位碰桌子/方块。
        # 不使用 filter_prim_paths_expr：Isaac Lab 的过滤接触只支持“一个传感器刚体 对 多个过滤刚体”，
        # 这里传感器覆盖多个连杆，过滤会恒为 0。因此直接用连杆受到的总接触力。
        self.scene.arm_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_link.*",
            history_length=3,
        )

        # 累加式关节位置控制（仿照 RobustDexGrasp 教师策略，见 mdp/actions.py）：
        # 目标角 = clamp(上一步目标角 + clip(scale * action, ±scale), 关节软限位)，每回合重置为初始关节角。
        # 机械臂 7 个关节：每个控制步最多 0.02 rad（50 Hz 下约 1 rad/s）
        # 7 个关节都只受软限位约束（不再限制相对预抓取关节角的偏离：2026-12-07_09-50-30 中握持时关节 1~3 常贴 ±0.8 / ±1.0 边界，
        # birdhouse、wooden_bowl 等 0% 成功率的物体最严重；防止“倒下”靠 arm_posture 惩罚与抬起后的 lifted_arm_posture 奖励，见 lift_env_cfg.py）。
        self.actions.arm_action = mdp.AccumulatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            scale=0.02,
            clip={".*": (-0.02, 0.02)},
        )
        # 灵巧手 6 个主动关节：每个控制步最多 0.05 rad（约 2.5 rad/s；mimic 关节由 PhysX 自动跟随）。
        # 手指被物体挡住后目标角仍可继续往里收，握力随之增大
        self.actions.gripper_action = mdp.AccumulatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=INSPIRE_ACTIVE_JOINTS,
            scale=0.05,
            clip={".*": (-0.05, 0.05)},
        )

        # 物体：数据集 OBJECT_DATASET 中的 n 个物体，按环境序号轮流分配（环境 i 为第 i % n 个），每个环境固定一个。
        # 默认朝向为单位四元数（物体 USD 根 prim 都不带旋转），高度（最低点贴桌面）由 startup 事件 set_object_rest_height 设置；摩擦用 USD 自带的值；质量用 USD 自带的值，超过 OBJECT_MAX_MASS 的由 startup 事件 cap_object_mass 降到上限。
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0, 0.1], rot=[1, 0, 0, 0]),
            spawn=MultiUsdFileCfg(
                usd_path=object_usd_paths(OBJECT_DATASET),
                random_choice=False,
                activate_contact_sensors=True,  # 供 finger_object_contact 传感器使用
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
            ),
        )
        self.scene.replicate_physics = False  # 各环境物体不同，不能复制物理场景
        # USD 中的碰撞为凸分解，最多 32 块（部分物体为 256 块），GPU 接触缓冲区会溢出且很慢；
        # 启动前按 object_datasets.py 中各物体的凸块数修改（不改 USD 文件）
        self.events.set_object_collision = EventTerm(
            func=mdp.set_object_collision_approximation,
            mode="prestartup",
            params={"max_convex_hulls": object_max_convex_hulls(OBJECT_DATASET)},
        )
        self.events.set_object_rest_height = EventTerm(func=mdp.set_object_rest_height, mode="startup")
        self.events.cap_object_mass = EventTerm(func=mdp.cap_object_mass, mode="startup", params={"max_mass": OBJECT_MAX_MASS})
        # 预抓取重置：在 reset_object_position（物体放好）之后执行，按物体点云选手的朝向，迭代 IK（张量正运动学）求预抓取关节角
        self.events.reset_robot_to_pregrasp = EventTerm(
            func=mdp.reset_robot_to_pregrasp,
            mode="reset",
            params={
                "grasp_center_offset": GRASP_CENTER_OFFSET,
                "pinch_axis": PINCH_AXIS,
                "distance": PREGRASP_DISTANCE,
                "max_width": PREGRASP_MAX_WIDTH,
                # IK 用的关节链（与 USD 由同一 URDF 生成；正运动学与 PhysX 相差 < 0.01 mm）
                "urdf_path": FRANKA_INSPIRE_DG_USD_PATH.replace(".usd", ".urdf"),
            },
        )

        # 手指-物体接触传感器：传感器装在物体上（单个刚体），逐个过滤 33 个手指连杆。
        # force_matrix_w[:, 0, k] = 物体与 INSPIRE_FINGER_COLLISION_LINKS[k] 之间的法向接触力；
        # friction_forces_w[:, 0, k] = 两者之间的摩擦力。两者相加为总接触力（见 mdp/observations.py 的 finger_link_contact_forces），
        # 对应 RobustDexGrasp 的接触冲量（RaiSim 的冲量包含法向和摩擦，除以时间步即为力）。
        # 供接触判定、接触/抓握奖励和观测 finger_contact、finger_contact_force 使用。
        self.scene.finger_object_contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{link}" for link in INSPIRE_FINGER_COLLISION_LINKS],
            history_length=3,
            track_friction_forces=True,
            # 每个环境最多记录的接触点数（传感器只有物体 1 个刚体，默认 4 个点不够五指抓握，超出的点会丢失）
            max_contact_data_count_per_prim=64,
        )

        # 末端坐标系传感器：拇指与食指对夹点处的抓握中心
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/rh_hand_base",
                    name="end_effector",
                    offset=OffsetCfg(pos=GRASP_CENTER_OFFSET),
                ),
            ],
        )


@configclass
class FrankaInspireCubeLiftEnvCfg_PLAY(FrankaInspireCubeLiftEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # play 时不显示末端坐标系
        self.scene.ee_frame.debug_vis = False
        # 插值靠近：重置时机械臂在初始位姿，前 PLAY_APPROACH_STEPS 步走到预抓取位姿（忽略策略动作），之后交给策略；回合相应延长
        self.events.reset_robot_to_pregrasp.params["start_from_nominal"] = True
        self.actions.arm_action.approach_steps = PLAY_APPROACH_STEPS
        self.actions.gripper_action.approach_steps = PLAY_APPROACH_STEPS
        self.episode_length_s += PLAY_APPROACH_STEPS * self.sim.dt * self.decimation
