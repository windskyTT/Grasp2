# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Lift强化学习环境配置文件
import math
from dataclasses import MISSING # 数据类（data class），missing是特殊的标记对象，用于表示某项配置尚未提供有效值

import isaaclab.sim as sim_utils # 导入仿真相关配置模块，使用 sim_utils 别名
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, DeformableObjectCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm # 课程学习项配置
from isaaclab.managers import EventTermCfg as EventTerm #事件项配置
from isaaclab.managers import ObservationGroupCfg as ObsGroup # 观测组配置
from isaaclab.managers import ObservationTermCfg as ObsTerm # 单个观测项配置
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg # 交互式仿真场景的基础配置类
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg # 坐标系转换传感器配置
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg, UsdFileCfg
from isaaclab.utils import configclass # lab配置类装饰器
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR # sim资产目录常量

from . import mdp

##
# Scene definition
##


@configclass # 装饰器用于为类或函数增加特定行为
class ObjectTableSceneCfg(InteractiveSceneCfg):
    """Configuration for the lift scene with a robot and a object.
    This is the abstract base implementation, the exact scene is defined in the derived classes
    which need to set the target object, robot and end-effector frames
    """

    # robots: will be populated by agent env cfg 机器人将在具体环境配置中填入
    robot: ArticulationCfg = MISSING
    # end-effector sensor: will be populated by agent env cfg 末端坐标传感器
    ee_frame: FrameTransformerCfg = MISSING
    # target object: will be populated by agent env cfg 刚体或可变性物体
    object: RigidObjectCfg | DeformableObjectCfg = MISSING 

    # Table
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0.5, 0, 0], rot=[0.707, 0, 0, 0.707]),
        spawn=UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
    )

    # plane
    # 地面是使用绝对 USD 路径定义的共享场景元素
    # 而桌子使用环境命名空间进行配置
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(pos=[0, 0, -1.05]),
        spawn=GroundPlaneCfg(),
    )

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


##
# MDP settings
##


@configclass
class CommandsCfg: # 目标命令配置
    """Command terms for the MDP."""

    # 物体目标位置（机器人根坐标系），每回合采样一次；姿态不随机。
    # 范围在物体重置区域（x 0.4~0.6、y ±0.25）正上方；按 HOPE 物体（中心高 0.074 m）定，即抬高约 18~33 cm
    # （YCB + UniDex 物体中心离桌面 0.8~12.5 cm，抬高量随物体变化）：
    # 原范围 x 0.6~0.8、z 0.25~0.5 离初始抓握中心 (0.545, 0.016, 0.425) 最多前移 25 cm、下降 17 cm，
    # IK 到达需关节 2 / 4 平均转 0.65 / 0.58 rad（最大 1.1 / 1.5 rad），机械臂前倾“倒下”；新范围内各关节 ≤ 约 0.6 rad。
    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,  # 在 franka_inspire/joint_pos_env_cfg.py 中设置
        resampling_time_range=(5.0, 5.0), # 与回合时长相同，每回合一个目标
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.45, 0.65), pos_y=(-0.2, 0.2), pos_z=(0.25, 0.4), roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # will be set by agent env cfg
    # 	声明机械臂动作接口，允许使用关节位置控制或者微分逆运动学控制
    arm_action: mdp.JointPositionActionCfg | mdp.AccumulatedJointPositionActionCfg | mdp.DifferentialInverseKinematicsActionCfg = MISSING
    # 末端执行器动作接口：二指夹爪用二值关节位置动作；Inspire 灵巧手用连续关节位置动作（6 个主动关节）
    gripper_action: mdp.BinaryJointPositionActionCfg | mdp.JointPositionActionCfg | mdp.AccumulatedJointPositionActionCfg = MISSING


# 观测中使用的连杆（仿照 RobustDexGrasp 教师：手部各连杆、机械臂连杆）
HAND_OBS_LINKS = ["rh_hand_base", "rh_thumb_2", "rh_thumb_3", "rh_thumb_4", "rh_thumb_pad", "rh_thumb_tip"] + [
    f"rh_{finger}_{part}" for finger in ("index", "middle", "ring", "little") for part in ("1", "2", "tip")
]
ARM_OBS_LINKS = ["panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_link7", "dg_L_flange"]


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup): # 定义策略观测组，继承ObserationGroupCfg
        """仿照 RobustDexGrasp 教师：actor 与 critic 输入同一组观测（特权信息对称，132 维）。

        与教师相同，不观测关节速度、上一步动作和物体位姿；物体信息只来自各连杆到物体表面最近点的向量。
        """

        # 观测裁剪（先裁剪再缩放）：仿真偶发的尖峰会让观测达到上千，导致价值估计失真
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, clip=(-5.0, 5.0)) # 关节角（相对初始角，19 维；教师 gc_r）
        # 关节目标角 - 当前角（13 个受控关节；教师 target - q）
        joint_target_error = ObsTerm(
            func=mdp.joint_target_error,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*", "rh_thumb_[12]_joint", "rh_(index|middle|ring|little)_1_joint"])},
            clip=(-2.0, 2.0),
        )
        # 五指是否接触物体（> 1 N 为 1，5 维；教师 contacts_r_af）
        finger_contact = ObsTerm(
            func=mdp.finger_contact_state,
            params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("finger_object_contact")},
        )
        # 五指对物体的接触力大小（法向 + 摩擦，5 维，截断到 30 N 后缩放 0.1；教师 impulses_r_af）
        finger_contact_force = ObsTerm(
            func=mdp.finger_contact_force_norm,
            params={"sensor_cfg": SceneEntityCfg("finger_object_contact")},
            clip=(0.0, 30.0),
            scale=0.1,
        )
        # 手部 18 个连杆离桌面高度（缩放 5；教师 joint_height_w）
        hand_link_height = ObsTerm(
            func=mdp.link_height_above_table,
            params={"robot_cfg": SceneEntityCfg("robot", body_names=HAND_OBS_LINKS, preserve_order=True)},
            clip=(-0.1, 1.0),
            scale=5.0,
        )
        # 机械臂 6 个连杆离桌面高度（缩放 2；教师 arm_height_w）
        arm_link_height = ObsTerm(
            func=mdp.link_height_above_table,
            params={"robot_cfg": SceneEntityCfg("robot", body_names=ARM_OBS_LINKS, preserve_order=True)},
            clip=(-0.1, 1.5),
            scale=2.0,
        )
        # 抓握中心相对环境原点的位置（3 维；教师 hand_center_w）
        grasp_center_position = ObsTerm(func=mdp.grasp_center_position, clip=(-2.0, 2.0))
        # 手掌朝向，机器人根坐标系旋转矩阵前两列（6 维；替代教师的两组手腕欧拉角）
        hand_orientation = ObsTerm(
            func=mdp.hand_orientation_6d, params={"robot_cfg": SceneEntityCfg("robot", body_names="rh_hand_base")}
        )
        # 手部 18 个连杆指向物体表面最近点的向量（手掌坐标系，54 维，缩放 5；教师 af_vec，用物体完整点云，属特权信息）
        link_surface_vector = ObsTerm(
            func=mdp.link_object_surface_vector,
            params={
                "num_points": 256,
                "robot_cfg": SceneEntityCfg("robot", body_names=HAND_OBS_LINKS, preserve_order=True),
                "palm_cfg": SceneEntityCfg("robot", body_names="rh_hand_base"),
            },
            clip=(-1.0, 1.0),
            scale=5.0,
        )
        # 目标位置 - 物体中心位置（机器人根坐标系，3 维，截断 ±1 m 后缩放 5）。替代目标绝对位姿（7 维）：
        # 绝对位置 x、z 均值大、变化小，2026-12-02_10-04-44 中策略学不会用；目标姿态固定不随机，四元数不提供信息。
        target_object_relative = ObsTerm(
            func=mdp.object_goal_relative_position,
            params={"command_name": "object_pose"},
            clip=(-1.0, 1.0),
            scale=5.0,
        )

        def __post_init__(self): #定义观测组配置初始化完成后的处理函数
            self.enable_corruption = True # 启用观测扰动处理机制（各项未设置噪声，实际不加噪声）
            self.concatenate_terms = True # 将多个观测项拼接成一个观测张量

    # observation groups
    policy: PolicyCfg = PolicyCfg() # actor 与 critic 共用（rsl_rl_ppo_cfg.py 中 obs_groups 都指向 policy）


@configclass
class EventCfg: #定义事件配置类
    """Configuration for events."""

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset") #创建名为 reset_all 的重置事件，调用 reset_scene_to_default

    reset_object_position = EventTerm( # 创建一个用于随机重置物体状态的事件
        func=mdp.reset_root_state_uniform, # 均匀随机重置物体根状态的函数
        mode="reset",
        params={
            # 位置在默认位置附近均匀随机；绕竖直轴的朝向 yaw 在 [-π, π] 内均匀随机（物体仍立在桌面上，高度不变）
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.25, 0.25), "z": (0.0, 0.0), "yaw": (-math.pi, math.pi)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object", body_names="Object"), #指定操作对象是场景中名称为 object 的资产
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    reaching_object = RewTerm(func=mdp.object_ee_distance, params={"std": 0.1}, weight=1.0) #接近物体奖励

    # 物体抬升奖励（抓起并保持）：中心相对初始升高 0~10 cm 连续给 0~3 分，达到 10 cm 后给满分 1 分（乘以权重），再往上不加分。
    # 两阶段训练：权重初始为 0（只学抓取），由课程 lifting_object 在第 8000~9000 轮线性升到 15（见 CurriculumCfg）。
    # 成功标准仿照 RobustDexGrasp：升高超过 10 cm 并保持到回合结束
    lifting_object = RewTerm(
        func=mdp.object_lift,
        params={"min_lift": 0.10, "partial_ratio": 1.0 / 5.0},
        weight=0.0,
    )

    # 目标位置跟踪：物体升高 >= 10 cm 时，按物体到目标的距离给 1 - tanh(d / std)；与 lifting_object 一样不加接触门控。
    # 粗跟踪 std 0.3 m、精细跟踪 std 0.05 m；权重初始为 0，与抬起奖励一起由课程在第 8000~9000 轮升到 16、5
    object_goal_tracking = RewTerm(
        func=mdp.object_goal_distance,
        params={"std": 0.3, "min_lift": 0.10, "command_name": "object_pose"},
        weight=0.0,
    )
    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.object_goal_distance,
        params={"std": 0.05, "min_lift": 0.10, "command_name": "object_pose"},
        weight=0.0,
    )

    # action penalty 动作惩罚：动作变化率，截断到 [0, 1000]
    action_rate = RewTerm(func=mdp.action_rate_l2_clamped, weight=-1e-4)

    joint_vel = RewTerm( #定义关节速度惩罚：速度先截断到 ±3 rad/s 再平方求和（上限 7×9=63）
        func=mdp.joint_vel_l2_clamped,
        weight=-1e-4,
        params={"max_vel": 3.0, "asset_cfg": SceneEntityCfg("robot",joint_names=["panda_joint.*"])},
    )

    # 机械臂姿态惩罚：7 个关节相对初始角的偏离（L1）。原来只惩罚关节 1、3、5、7，关节 2、4 不受约束，
    # 2026-12-03_09-13-04 中关节 2 / 4 漂移到 +1.7 / +1.0 rad（肩、肘前倾“倒下”）。硬限幅见 joint_pos_env_cfg.py 的 max_deviation
    # 权重不能太大：-0.3 时策略学成机械臂不动，始终够不到物体
    arm_posture=RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_joint.*"])},
    )

    # ---------------- 灵巧手抓取奖励（Inspire RH56DFX） ----------------
    # 手部接近物体表面（仿照 RobustDexGrasp，替代原来“指尖到物体中心距离”的 fingertip_reaching）：
    # 5 个指尖和拇指指腹到物体表面最近点的距离，tanh 核后加权平均；拇指（指尖、指腹）权重 2，四指指尖各 1。
    # 抓握中心距物体中心 < 8 cm 时才生效
    hand_surface_reaching = RewTerm(
        func=mdp.hand_object_surface_distance,
        weight=2.0,
        params={
            "std": 0.03,
            "weights": [2.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            "gate_distance": 0.08,
            "robot_cfg": SceneEntityCfg(
                "robot",
                body_names=["rh_thumb_tip", "rh_thumb_pad", "rh_index_tip", "rh_middle_tip", "rh_ring_tip", "rh_little_tip"],
                preserve_order=True,
            ),
        },
    )

    # 有效抓握接触（与 2026-11-23_11-06-47 相同）：拇指与至少一根其他手指同时接触物体（> 1 N）时为 1
    good_finger_contact = RewTerm(
        func=mdp.good_finger_contact,
        weight=2.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("finger_object_contact")},
    )

    # 手指水平夹持力（仿照 RobustDexGrasp 的 affordance_impulse_reward）：各手指接触力的水平分量（拇指上限 20 N、四指 10 N），
    # 拇指权重 1/2、四指各 1/8，乘以拇指与四指水平合力的对向系数，并要求拇指与另一根手指同时接触。从上往下按不计分
    finger_horizontal_force = RewTerm(
        func=mdp.finger_horizontal_force,
        weight=2.0,
        params={"finger_max_force": 10.0, "thumb_max_force": 20.0, "sensor_cfg": SceneEntityCfg("finger_object_contact")},
    )

    # 按压惩罚：物体升高 < 2 cm 时，手指对物体的向下合力超过 1 N 的部分（10 N 封顶，每步 0~1）。
    # 2026-11-30_16-35-11 的策略从上方以 37~68 N 按住物体不抬起
    finger_press_penalty = RewTerm(
        func=mdp.finger_press_object_on_table,
        weight=-2.0,
        params={"on_table_lift": 0.02, "force_deadband": 1.0, "max_force": 10.0, "sensor_cfg": SceneEntityCfg("finger_object_contact")},
    )

    # 手离桌面太近（仿照 RobustDexGrasp 的 table_reward）：5 个指尖离桌面 < 1 cm 时按 -log(h / 1 cm) 惩罚（h 截断到 ≥ 2 mm），取平均
    hand_table_proximity = RewTerm(
        func=mdp.hand_table_proximity,
        weight=-0.2,
        params={
            "min_height": 0.002,
            "max_height": 0.01,
            "robot_cfg": SceneEntityCfg(
                "robot", body_names=["rh_thumb_tip", "rh_index_tip", "rh_middle_tip", "rh_ring_tip", "rh_little_tip"]
            ),
        },
    )

    # 抬起前物体运动惩罚（仿照 RobustDexGrasp）：物体升高 < 2 cm 时，水平线速度（0.5 m/s 封顶）与角速度（5 rad/s 封顶）
    # 归一化后求和（每步 0~2），抑制抓起前推、拍、碰倒物体
    object_motion = RewTerm(
        func=mdp.object_motion_before_lift,
        weight=-1.0,
        params={"on_table_lift": 0.02, "max_lin_vel": 0.5, "max_ang_vel": 5.0},
    )

    # 机械臂接触惩罚：只允许灵巧手接触桌面/物体。
    # 统计 panda_link1~7 中接触力 > 1 N 的连杆个数（每步 0~7），乘以权重。
    # 需要场景中有名为 arm_contact 的接触传感器（在 franka_inspire/joint_pos_env_cfg.py 中定义）。
    # panda_link0 是固定在桌上的底座，不计入。
    arm_contact_penalty = RewTerm(
        func=mdp.undesired_contacts,
        weight=-2.0,
        params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("arm_contact", body_names="panda_link[1-7]")},
    )

    # 手指关节速度惩罚（与机械臂 joint_vel 相同量级），减少手指抖动；速度先截断到 ±10 rad/s 再平方（上限 6×100=600）
    hand_joint_vel = RewTerm(
        func=mdp.joint_vel_l2_clamped,
        weight=-1e-4,
        params={"max_vel": 10.0, "asset_cfg": SceneEntityCfg("robot", joint_names=["rh_thumb_[12]_joint", "rh_(index|middle|ring|little)_1_joint"])},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True) # 创建超时终止项，标记为时间限制类型

    object_dropping = DoneTerm( # 物体掉落终止项
        func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")}
    ) # 当物体根节点高度低于 -0.05 m 时触发相应终止条件

    # 物体飞出：物体中心离环境原点 > 2 m 时终止（被弹飞的物体会让观测异常）
    object_out_of_bounds = DoneTerm(func=mdp.object_out_of_bounds, params={"max_distance": 2.0})


@configclass
class CurriculumCfg: #课程学习配置类 Curriculum Learning（课程学习） 是一种通过调整训练任务、训练数据或优化条件，让智能体逐步学习的机制
    """Curriculum terms for the MDP."""

    # 权重线性过渡：48000 步（约第 2000 轮）前为 -1e-4，到 96000 步（约第 4000 轮）线性变为 -0.01，之后保持
    # （原为 20000~40000 步、终值 -0.1：策略学会抬起前惩罚就压过全部正奖励，训练崩溃）
    action_rate = CurrTerm( # 定义动作变化惩罚权重调整项
        func=mdp.linear_reward_weight,
        params={"term_name": "action_rate", "start_weight": -1e-4, "end_weight": -1e-2, "start_step": 48000, "end_step": 96000},
    )

    # 两阶段训练：前 8000 轮（192000 步）抬升奖励权重为 0，只学抓取；第 8000~9000 轮（192000~216000 步）线性升到 15。
    # 注意：步数是本次运行的 common_step_counter，--resume 继续训练时从 0 重新计数
    lifting_object = CurrTerm(
        func=mdp.linear_reward_weight,
        params={"term_name": "lifting_object", "start_weight": 0.0, "end_weight": 15.0, "start_step": 192000, "end_step": 216000},
    )
    # 目标跟踪与抬起奖励同步打开：第 8000~9000 轮分别线性升到 16、5
    object_goal_tracking = CurrTerm(
        func=mdp.linear_reward_weight,
        params={"term_name": "object_goal_tracking", "start_weight": 0.0, "end_weight": 16.0, "start_step": 192000, "end_step": 216000},
    )
    object_goal_tracking_fine_grained = CurrTerm(
        func=mdp.linear_reward_weight,
        params={"term_name": "object_goal_tracking_fine_grained", "start_weight": 0.0, "end_weight": 5.0, "start_step": 192000, "end_step": 216000},
    )

    joint_vel = CurrTerm( # 定义关节速度惩罚权重调整项
        func=mdp.linear_reward_weight,
        params={"term_name": "joint_vel", "start_weight": -1e-4, "end_weight": -1e-2, "start_step": 48000, "end_step": 96000},
    )


##
# Environment configuration
##


@configclass
class LiftEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the lifting environment."""

    # Scene settings
    scene: ObjectTableSceneCfg = ObjectTableSceneCfg(num_envs=4096, env_spacing=2.5) #环境间距2.5M
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 2 # 每个强化学习环境控制步执行 2 次物理仿真步
        self.episode_length_s = 5.0 # 设置每回合最大仿真时长为 5 秒
        # simulation settings
        self.sim.dt = 0.01  # 100Hz 设置物理仿真时间步为 0.01 秒，即 100 Hz
        self.sim.render_interval = self.decimation # 将渲染间隔设置为 2 个物理仿真步

        #Bounce Threshold Velocity（反弹速度阈值）是PhysX接触求解中的一个参数。影响碰撞接触在什么相对速度条件下考虑反弹响应
        self.sim.physx.bounce_threshold_velocity = 0.2 # 暂时将 PhysX 的碰撞反弹速度阈值配置为 0.2 m/s
        self.sim.physx.bounce_threshold_velocity = 0.01 # 再次赋值为 0.01 m/s，覆盖上一行
        # GPU碰撞资源容量
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4 # 设置 GPU 碰撞相关的 found/lost aggregate pairs 容量为 4,194,304
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024 # 设置 GPU aggregate pairs 总容量为 16,384
        self.sim.physx.friction_correlation_distance = 0.00625 # 设置摩擦接触关联距离参数为 0.00625 m
