# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Franka + Inspire RH56DFX 灵巧手 的 Grasp2 抓取环境配置（关节位置控制）
# 在通用 LiftEnvCfg 的基础上：
#   - 机器人换成 FRANKA_INSPIRE_HIGH_PD_CFG，USD 换成 DemoGrasp 式安装（L 形转接件）
#   - 机械臂 7 个关节 + 灵巧手 6 个主动关节，全部使用累加式关节位置控制
#   - 末端坐标系 ee_frame 放在手掌正下方（抓握中心）

from pathlib import Path

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
from isaaclab.sim.spawners.wrappers import MultiUsdFileCfg
from isaaclab.utils import configclass

from ... import mdp
from ...lift_env_cfg import LiftEnvCfg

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

# 抓取物体：assets/objects/ycb_unidex 下的 12 个物体（assets 目录位于 USD 路径的上三级），<物体>/<物体>.usd。
# 顺序按 docs/数据集.png 中 YCB + UniDex 一栏从左到右、从上到下。
# 值为碰撞凸块数（按形状定，1~8）：1 = 单个凸包；> 1 = 凸分解最多这么多块。括号内为 网格体积 / 凸包体积。
YCB_UNIDEX_DIR = str(Path(FRANKA_INSPIRE_USD_PATH).parents[2] / "objects/ycb_unidex")
YCB_UNIDEX_OBJECTS = {
    "soft_scrub": 3,   # 瓶子 10×7×25 cm（0.91）：瓶身、瓶肩、细瓶颈
    "030_fork": 4,     # 叉子 20×2.7×1.6 cm（0.46）：细长柄、叉齿
    "015_peach": 1,    # 桃子 6 cm（0.99）：近似球
    "065-a_cups": 8,   # 杯子 5.7×5.7×6.2 cm（0.19）：空心，杯壁分块，否则变成实心圆柱
    "014_lemon": 1,    # 柠檬 6×6×5 cm（0.99）：近似椭球
    "coffee_can": 1,   # 咖啡罐 10×10×14 cm（0.92）：圆柱
    "tank": 4,         # 坦克 7×14×7 cm（0.58）：车身、履带、炮塔、炮管
    "pillow": 2,       # 枕头 11×4×5 cm（0.90）：鼓起，边角内凹
    "teddy_bear": 6,   # 玩具熊 10×9×13 cm（0.53）：身体、头、四肢
    "cuboid": 1,       # 长方体 5×5×14 cm（1.00）
    "package_box": 1,  # 书本形盒子 10×4×12 cm（0.91）
    "human": 6,        # T 字人偶 20×4×20 cm（0.25）：躯干、头、双臂、双腿
}

# 机械臂初始关节角（按 docs/L形_insprie.png）：肩后仰、肘在底座后上方、前臂向前伸展；
# j3=j5=0 且 j6=j2-j4，panda_link8 的 z 轴竖直向下——手掌朝下、手指水平朝前，抓握中心约在 (0.55, 0, 0.43) m。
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

# 抓握中心在 rh_hand_base 坐标系下的位置：手掌中心正下方 2.7 cm（rh_hand_base 的 -X 方向为手掌法向，手指沿 +Y）
GRASP_CENTER_OFFSET = (-0.054, 0.07, 0.014)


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
        # 执行器刚度 / 阻尼：只在本任务的副本上覆盖，不影响 frank_inspire.py；力矩上限不变
        act = self.scene.robot.actuators
        self.scene.robot.actuators = {
            "panda_shoulder": act["panda_shoulder"].replace(stiffness=ARM_STIFFNESS, damping=ARM_DAMPING),
            "panda_forearm": act["panda_forearm"].replace(stiffness=ARM_STIFFNESS, damping=ARM_DAMPING),
            "inspire_hand": act["inspire_hand"].replace(stiffness=HAND_STIFFNESS, damping=HAND_DAMPING),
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
        # 关节 1~4 的目标角限制在初始角附近（仿照教师：机械臂只在初始位姿附近修正），防止肩、肘前倾“倒下”。
        # 关节 2、4 负责把手降到桌面（策略抓取时平均 +0.5 / -0.4 rad），放宽到 ±0.8；关节 1、3 ±0.6
        # （y ±0.25 的物体只需关节 1 转约 0.3 rad）；手腕关节 5~7 只受软限位约束（对准物体朝向）。
        self.actions.arm_action = mdp.AccumulatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            scale=0.02,
            clip={".*": (-0.02, 0.02)},
            max_deviation={"panda_joint[13]": 0.6, "panda_joint[24]": 0.8},
        )
        # 灵巧手 6 个主动关节：每个控制步最多 0.05 rad（约 2.5 rad/s；mimic 关节由 PhysX 自动跟随）。
        # 手指被物体挡住后目标角仍可继续往里收，握力随之增大
        self.actions.gripper_action = mdp.AccumulatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=INSPIRE_ACTIVE_JOINTS,
            scale=0.05,
            clip={".*": (-0.05, 0.05)},
        )

        # 物体：YCB + UniDex 的 12 个物体，按环境序号轮流分配（环境 i 为第 i % 12 个），每个环境固定一个。
        # 高度由 startup 事件 set_object_rest_height 按各物体半高设置；质量和摩擦用 USD 自带的值。
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0, 0.1], rot=[1, 0, 0, 0]),
            spawn=MultiUsdFileCfg(
                usd_path=[f"{YCB_UNIDEX_DIR}/{name}/{name}.usd" for name in YCB_UNIDEX_OBJECTS],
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
        # USD 中的碰撞为凸分解，最多 32 块（RoboLab 的 coffee_can、soft_scrub 为 256 块），GPU 接触缓冲区会溢出且很慢；
        # 启动前按 YCB_UNIDEX_OBJECTS 改为 1~8 块（不改 USD 文件）
        self.events.set_object_collision = EventTerm(
            func=mdp.set_object_collision_approximation,
            mode="prestartup",
            params={"max_convex_hulls": list(YCB_UNIDEX_OBJECTS.values())},
        )
        self.events.set_object_rest_height = EventTerm(func=mdp.set_object_rest_height, mode="startup")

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

        # 末端坐标系传感器：手掌正下方的抓握中心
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
