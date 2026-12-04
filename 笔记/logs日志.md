# logs 训练日志

说明：每个标题是该次训练的 checkpoint 目录。“问题”是上一次训练暴露出的问题，即本次修改的动机；没有明确问题的条目省略该节。“修改内容”是相对日志中上一个条目的最终改动。只保留仍有 checkpoint 的 franka_inspire 训练，中间试训已删除。
路径约定：任务代码目录 `source/Grasp2/Grasp2/tasks/manager_based/grasp2/`，下文简称 grasp2；`joint_pos_env_cfg.py` 指 `grasp2/config/franka_inspire/joint_pos_env_cfg.py`。

## logs/rsl_rl/franka_lift/2026-11-02_09-24-45
### 修改内容
- 无修改，Isaac Lab 原始 Franka Lift 任务，关节位置控制（joint position control）。

## logs/rsl_rl/franka_lift/2026-11-13_12-17-39
### 修改内容
- 无修改，Isaac Lab 原始 Franka Lift 任务，绝对位姿 IK 控制（IK Abs）。

## logs/rsl_rl/franka_lift/2026-11-14_19-38-59
### 修改内容
- 机器人配置改为 `FRANKA_PANDA_HIGH_PD_CFG`。
- 缩小 `arm_action` 的 scale。
- 新增关节偏离默认位置的惩罚项。

## logs/rsl_rl/franka_inspire/2026-11-18_18-21-48
### 修改内容
将 Franka 夹爪替换为 Inspire RH56DFX 右手，新建 grasp2 任务（lift 任务保持不变）。
- `mdp/rewards.py`
  - 新增函数：`_ee_object_distance`、`fingertips_object_distance`、`hand_closure_near_object`（未启用）、`_finger_object_contact`、`_good_finger_contact`、`good_finger_contact`、`action_rate_l2_clamped`。
  - 修改函数：`object_goal_distance`（增加接触门控参数）。
- 机器人与动作
  - 配置目录 `franka` 改为 `franka_inspire`；环境类改为 `FrankaInspireCubeLiftEnvCfg` / `FrankaInspireCubeLiftEnvCfg_PLAY`；机器人配置改为 `FRANKA_INSPIRE_HIGH_PD_CFG`。
  - 新增 `ARM_INIT_JOINT_POS`、`HAND_INIT_JOINT_POS`，覆盖机械臂与手指初始关节角。
  - `gripper_action` 由 `BinaryJointPositionActionCfg` 改为 `JointPositionActionCfg`，控制 `INSPIRE_ACTIVE_JOINTS` 的 6 个主动关节（scale=0.5，use_default_offset=True）。
- 末端坐标系
  - `object_pose.body_name` 与 `ee_frame` 目标刚体由 `panda_hand` 改为 `rh_hand_base`；末端偏移由 (0, 0, 0.1034) 改为 `GRASP_CENTER_OFFSET` = (-0.054, 0.07, 0.014)。
- 接触传感器
  - 机器人与方块启用 `activate_contact_sensors`。
  - 新增 `arm_contact`、`finger_object_contact` 两个 `ContactSensorCfg`（history_length=3）；新增 `INSPIRE_FINGER_COLLISION_LINKS`，方块上的传感器过滤 33 个手指碰撞连杆。
- 奖励（`lift_env_cfg.py`）
  - 新增 `fingertip_reaching`（权重 2，std=0.05，gate_distance=0.08）、`good_finger_contact`（权重 2，阈值 1 N）、`arm_contact_penalty`（权重 -2，阈值 1 N，panda_link1~7）、`hand_joint_vel`（权重 -1e-4，手指主动关节）、`undesired_contacts`。
  - 两个 `object_goal_tracking` 项增加接触门控：拇指与至少一根其他手指的接触力均 > 1 N 才给分。
  - `action_rate` 改用 `action_rate_l2_clamped`，截断到 [0, 1000]。
- 任务注册与训练配置
  - 任务 ID：`Isaac-Grasp2-Cube-Franka-Inspire-v0` / `Isaac-Grasp2-Cube-Franka-Inspire-Play-v0`，只注册关节位置控制和 RSL-RL（不含 lift 中的 IK、Teddy Bear 及 rl_games/skrl/sb3/robomimic 配置）。
  - PPO `experiment_name` 由 `franka_lift` 改为 `franka_inspire`。
- 方块初始高度 z 为 0.024 m（边长 4.8 cm，贴合桌面；替换前为 0.055 m）。

## logs/rsl_rl/franka_inspire/2026-11-23_11-06-47
### 修改内容
相对 2026-11-18_18-21-48（奖励、动作、观测、课程、终止条件、PPO 超参数均不变）：
- 机器人模型：改为 DemoGrasp 式安装（panda_link8 → L 形转接件 `dg_L_flange` → 手），USD 由 `assets/robots/franka_inspire/franka_inspire.usd` 改为 `assets/robots/franka_inspire_dg/franka_inspire_dg.usd`（`joint_pos_env_cfg.py` 新增 `FRANKA_INSPIRE_DG_USD_PATH`）。
- `ARM_INIT_JOINT_POS`（j1~j7，rad）：(0.378, 0.078, 0.201, -2.087, -1.232, 1.092, -0.104) → (-0.066, -0.166, -0.061, -2.408, -0.017, 1.734, -0.087)，即 DemoGrasp 示范 t=0 的手腕位姿。
- `HAND_INIT_JOINT_POS` 改为预抓取手型：`rh_thumb_1_joint` 0 → 0.596 rad（拇指侧摆到四指对面），四指第 1 关节 0.14 → 0（关节下限，完全张开）；拇指其余关节与四指第 2 关节仍为 0。
- 迭代轮数 1500 → 3001（命令行设置），从头训练。

## logs/rsl_rl/franka_inspire/2026-11-23_13-54-08
### 问题
2026-11-23_11-06-47（model_3000，64 个环境评估一个完整回合）：能稳定抓起方块，但抓取方式与目标位置跟踪存在问题。
- 抬起：64/64 个环境将方块抬离桌面（最低角点 > 1.5 cm），首次离桌中位数第 34 步；第 150 步后 94% 的时间保持离桌，最低角点平均高度约 27 cm。训练曲线 `lifting_object` 11.4/15，`good_finger_contact` 1.58/2，动作噪声 0.76（未收敛）。
- 抓取方式：手抓住方块后手腕翻转为掌心朝上，用手掌托住方块，四指包裹（视频 `videos/play/model_3000.mp4`）。离桌期间手指合力竖直分量为 -3 ~ -9 N（向下），说明方块主要由手掌（不在接触传感器过滤范围内）支撑，而非拇指与四指对向夹持。离桌期间接触最多的连杆为 rh_little_1（96%）、rh_thumb_3（87%）、rh_thumb_rubber_3（68%）；中指仅 11% 的环境参与。抓取过程中方块在手中翻转。
- 抓取前：方块在桌面上且手指向下压 > 2 N 的步数占 10.9%；部分环境在抓起前将方块沿桌面推动。
- 目标跟踪：第 200 步方块到目标距离平均 13.3 cm。方块位置与目标在 y 方向相关系数 0.85，在 x、z 方向仅 0.06、0.02，即只跟随左右方向的目标，前后与高度基本固定（方块平均高度 32 cm，目标平均 39 cm）。训练曲线 `object_goal_tracking_fine_grained` 0.18/5。
- 机械臂姿态：持握时 panda_joint4（肘）均值 -3.07 rad，压在下限 -3.07；panda_joint6（腕俯仰）均值 3.74 rad，压在上限 3.75。手腕翻转到掌心朝上依赖这两个关节折到极限，视频中手臂各关节挤成一团。其余关节离极限均 > 1.5 rad。
### 修改内容
- `mdp/rewards.py`：新增 `joint_limit_margin`，各关节 clamp((margin - 离最近极限的距离) / margin, 0, 1) 之和；离极限 ≥ margin 时为 0，压在极限上时每个关节为 1。
- `lift_env_cfg.py`：新增奖励项 `arm_joint_limit`（`joint_limit_margin`，权重 -2，margin=0.3 rad，关节 `panda_joint.*`）。按 2026-11-23_11-06-47 的持握姿态（两个关节压在极限上）约 -4/步，抬起奖励为 15/步。
- 从 2026-11-23_11-06-47 的 model_3000 继续训练：`--resume --load_run 2026-11-23_11-06-47 --checkpoint model_3000.pt`。

## logs/rsl_rl/franka_inspire/2026-12-02_10-04-44
### 问题
2026-11-23_13-54-08（model_6000，从 11-06-47 的 model_3000 继续训练 3000 轮，64 个环境评估一个完整回合）：能抓起方块，但抓法是掌心朝上托住，机械臂压在关节极限上；只有一种方块，目标跟踪也不准。
- 抬起：64/64 个环境将方块抬离桌面；第 150 步后 97% 的时间保持离桌，最低角点最大高度平均 41 cm。训练曲线 `lifting_object` 12.3/15，`object_dropping` 终止 1.7%，动作噪声 0.74。
- 抓取方式：仍为掌心朝上托住方块（视频 `videos/play/model_6000.mp4`）。离桌期间手指合力竖直分量均值 -3.9 N（向下）；接触最多的连杆为 rh_little_1（91%）、rh_thumb_3（74%）、rh_thumb_2（58%）；中指仅 28% 的环境参与。
- 抓取前：方块在桌面上且手指向下压 > 2 N 的步数占 8.5%。
- 目标跟踪：第 200 步方块到目标距离平均 11.7 cm。y 方向相关系数 0.98，x、z 方向 -0.14、0.17，只跟随左右方向的目标。
- 机械臂姿态：持握时 panda_joint4 均值 -3.05 rad（下限 -3.07），panda_joint6 均值 3.75 rad（上限 3.75），两个关节仍压在极限上；`arm_joint_limit` 全程约 -2.7~-2.8，惩罚不足以让策略改变抓法。
### 修改内容
相对 2026-11-23_13-54-08，只写当前代码的最终状态。仿照 RobustDexGrasp 教师策略，不做预抓取初始化；一次训练中前 8000 轮只学抓取，第 8000~9000 轮打开抬起和目标跟踪奖励，最终 checkpoint 自己完成抓取、抬起并把物体移到目标位置，play 不需要额外的抬升代码。
- 抓取物体：DexCube 换为 `assets/objects/hope` 的 12 个物体（bbq、ketchup、macaroni、peaches、mushrooms、mustard、cream_cheese、mayo、butter、ranch、raisin、tuna），`MultiUsdFileCfg` 按环境序号轮流分配，`scene.replicate_physics = False`；质量和摩擦用 USD 自带值。
  - 添加 YCB+UniDex HOPE HOT3D HANDAL VOMP数据集，原静摩擦和动摩擦为2或0.2,恢复系数0～0.3
  - 新文件 `mdp/events.py`：prestartup 事件 `set_object_collision_approximation` 把物体碰撞改为单个凸包（原凸分解在 2048 个环境下 PhysX 接触缓冲区溢出）；startup 事件 `set_object_rest_height` 按各物体半高设置初始高度。
  - 重置时位置 x ±0.1、y ±0.25 m 随机，yaw ∈ [-π, π] 随机（物体仍立在桌面上）。
- 机械臂初始关节角按 `docs/L形_insprie.png` 改为 (0, -0.55, 0, -2.30, 0, 1.75, -0.087)：手掌朝下、手指水平朝前，j4 离下限 0.77 rad。灵巧手初始手型不变。
- 执行器刚度 / 阻尼：`frank_inspire.py` 中为机械臂 16000 / 600、灵巧手 600 / 20，任务配置 `joint_pos_env_cfg.py` 中覆盖为 400 / 80、20 / 1。
- 目标位姿：命令 `object_pose`，目标位置在机器人根坐标系中均匀采样，x 0.6~0.8 m（原 0.4~0.6）、y ±0.25 m、z 0.25~0.5 m，姿态不随机，每回合采样一次（5 s）；`joint_pos_env_cfg.py` 中 `body_name` 设为 `rh_hand_base`。目标高度是离桌面的绝对高度，12 种物体在桌上时中心高 1.3~8.0 cm，对应升高 17~49 cm，始终满足 10 cm 的抬起条件，与 `lifting_object` 不冲突。
- 动作：累加式关节位置控制（新文件 `mdp/actions.py`，`AccumulatedJointPositionAction`）。目标角 = clamp(上一步目标角 + clip(scale × action, ±scale), 关节软限位)，每回合重置为初始关节角；机械臂每步最多 0.02 rad，灵巧手 6 个主动关节每步最多 0.05 rad。手指被物体挡住后目标角仍能继续往里收，握力随之增大。
- 接触传感器 `finger_object_contact`：开启 `track_friction_forces`，`max_contact_data_count_per_prim` 64。接触力统一用“法向力 + 摩擦力”（`finger_link_contact_forces`，摩擦力符号已用实验验证）；开启后速度约慢 2%。
- 观测仿照 RobustDexGrasp 教师（`allegro_teacher/Environment.hpp` 的 obDouble_r_ 加 `observe_vision_new` 的 af_vec）：actor 与 critic 输入同一组 136 维观测，特权信息对称（`rsl_rl_ppo_cfg.py` 中 `obs_groups` 的 critic 为 `["policy"]`，无 critic 观测组）。旧 checkpoint 不能加载。
  - `joint_pos`（19 维，教师 gc_r）、`joint_target_error`（13 维，教师 target - q）。
  - `finger_contact`（五指是否接触，5 维，教师 contacts_r_af）、`finger_contact_force`（五指接触力大小，法向 + 摩擦，截断 30 N、缩放 0.1，5 维，教师 impulses_r_af）。
  - `hand_link_height`（手部 18 个连杆离桌面高度，缩放 5，教师 joint_height_w）、`arm_link_height`（panda_link3~7 与 dg_L_flange 离桌面高度，缩放 2，教师 arm_height_w）。
  - `grasp_center_position`（抓握中心相对环境原点，3 维，教师 hand_center_w）、`hand_orientation`（手掌在机器人根坐标系中的旋转矩阵前两列，6 维，替代教师的两组手腕欧拉角，避免 ±π 跳变）。
  - `link_surface_vector`（手部 18 个连杆指向物体表面最近点的向量，256 个表面采样点近似，手掌坐标系，缩放 5，54 维，教师 af_vec）。18 个连杆：rh_hand_base、拇指 2/3/4/指腹/指尖、四指 1/2/指尖。
  - `target_object_position`（目标位姿 7 维）。
  - 与教师相同，不含关节速度、物体位置 / 点云、上一步动作。
- `mdp/observations.py` 新增 `object_half_size`、`object_lift_height`、`finger_link_contact_forces`、`link_height_above_table`、`link_object_surface_vector`、`finger_contact_force_norm`、`grasp_center_position`、`hand_orientation_6d` 等。
- 奖励（权重）：
  - `reaching_object` 1（抓握中心到物体中心，std 0.1）。
  - `lifting_object`（`object_lift`）：升高 0~10 cm 给 0~1/5，≥ 10 cm 给 1，再往上不加分；初始权重 0，由课程升到 15。
  - `hand_surface_reaching` 2：拇指指尖、拇指指腹、四指指尖到物体表面最近点的距离，tanh 核（std 3 cm）加权平均（拇指两项权重 2，四指各 1）；抓握中心距物体 < 8 cm 时生效。
  - `good_finger_contact` 2：拇指与另一根手指同时接触（> 1 N）时为 1。
  - `finger_horizontal_force` 2：各手指接触力水平分量（拇指上限 20 N、四指 10 N；拇指权重 1/2、四指各 1/8），乘以拇指与四指水平合力的对向系数，并要求拇指与另一根手指同时接触。
  - `finger_press_penalty` -2：物体升高 < 2 cm 时，手指对物体的向下合力超过 1 N 的部分，10 N 封顶。
  - `hand_table_proximity` -0.2：5 个指尖离桌面 < 1 cm 时按 -log(h / 1 cm) 惩罚（h 截断到 ≥ 2 mm），取平均。
  - `object_motion` -1：物体升高 < 2 cm 时，水平线速度（0.5 m/s 封顶）与角速度（5 rad/s 封顶）归一化后求和。
  - `arm_contact_penalty` -2、`arm_posture` -0.1、`action_rate`（`action_rate_l2_clamped`）-1e-4、`joint_vel`（截断到 ±3 rad/s）-1e-4、`hand_joint_vel`（截断到 ±10 rad/s）-1e-4。
  - `object_goal_tracking` 与 `object_goal_tracking_fine_grained`（`object_goal_distance`，1 - tanh(物体到目标距离 / std)，std 0.3 / 0.05）：物体中心相对初始升高 ≥ 10 cm 时才给分（原为中心高度 > 4 cm），去掉接触门控（与 `lifting_object` 相同：不握住物体无法一直保持在 10 cm 以上，而手掌不在接触传感器内，门控会让握稳时的得分随指尖接触力忽有忽无）；初始权重 0，由课程升到 16、5。
  - 删除 `arm_joint_limit`、`fingertip_reaching`。
- 终止：新增 `object_out_of_bounds`（物体离环境原点 > 2 m）。
- 课程（新文件 `mdp/curriculums.py`，`linear_reward_weight` 线性过渡）：`action_rate`、`joint_vel` 在第 48000~96000 步从 -1e-4 变为 -1e-2；`lifting_object`、`object_goal_tracking`、`object_goal_tracking_fine_grained` 在第 192000~216000 步（第 8000~9000 轮）从 0 变为 15、16、5。步数按本次运行计数，`--resume` 会从 0 重新计数。
- PPO（`agents/rsl_rl_ppo_cfg.py`）：策略改为 `MinStdActorCritic`（新文件 `agents/min_std_actor_critic.py`，动作分布标准差截断到 [0.2, 1.0]），初始噪声 1.0 → 0.5，熵系数 0.006 → 0；隐藏层 [256, 128, 64] → [512, 256, 128]；`clip_actions = None`；默认迭代轮数 1500 → 12000。
- 迭代轮数 12001（命令行设置），从头训练；最后保存 model_12000。

## logs/rsl_rl/franka_inspire/2026-12-03_21-59-12
### 问题
2026-12-02_10-04-44（model_12000，48 个环境评估一个完整回合；视频 `videos/play/model_12000.mp4`、近景 `videos/play/model_12000_closeup_mustard.mp4`）：加回目标跟踪后，机械臂漂移明显减小、抬起后能保持住；但目标只在左右方向（y）被跟随，前后（x）和高度（z）基本不跟；mustard 在抓取时被碰倒。
- 训练曲线：第 8000 轮前 `good_finger_contact` 1.63/2，`finger_horizontal_force` 0.76，`finger_press_penalty` -0.16（12-01_17-59-34，已删除：-0.2~-0.3）。第 12000 轮 `lifting_object` 8.47/15（12-01_17-59-34，已删除：6.67），`object_goal_tracking` 6.07/16，`object_goal_tracking_fine_grained` 0.29/5；抬起阶段 `good_finger_contact` 降到 1.44、`hand_surface_reaching` 1.45 → 1.17。`object_dropping` 终止 0.5%（12-01_17-59-34，已删除：3.8%），value loss 1.45，`mean_noise_std` 一直在下限 0.2。
- 评估：最大升高 > 10 cm 的环境 77%（12-01_17-59-34，已删除：83%），回合结束时仍 > 10 cm 的 73%（12-01_17-59-34，已删除：77%），> 2 cm 的 88%。
  - 回合末平均升高：mushrooms 35 cm、tuna 35 cm、peaches 32 cm、bbq 31 cm、butter 26 cm、ranch 24 cm、raisin 24 cm、mayo 23 cm、cream_cheese 18 cm、macaroni 18 cm、ketchup 13 cm、mustard -0.7 cm。
  - 仍有滑落：ketchup（最大 22 cm → 回合末 13 cm）、ranch（32 → 24 cm）。
- mustard：4 个环境中 3 个抬不起来（最大升高 0、0、2 cm，回合末 -5 cm 即瓶子倒在桌上），1 个抬到 21 cm 后滑到 13 cm。近景视频：手从侧上方去抓竖立的瓶子，第 45~60 帧瓶子被推倒，之后手一直在抓躺在桌上的瓶子。
- 目标跟踪：回合末物体到目标距离平均 18.9 cm、中位数 12.9 cm；< 5 cm 的环境 4%，< 10 cm 的 25%。抬起成功的环境中，物体位置与目标的相关系数 y 0.98、x -0.17、z 0.22，平均绝对误差 y 2.8 cm、x 7.3 cm、z 8.4 cm；物体平均比目标靠后 3.5 cm、低 2.2 cm。与 2026-11-23_13-54-08 的情况相同：只跟随左右方向的目标。
- 机械臂：第 100~225 步关节 2 比初始角大 0.57 → 0.98 rad、关节 4 大 0.11 → 0.60 rad、关节 7 大 0.38 → 0.56 rad，仍在缓慢变化，但比 12-01_17-59-34（1~1.7 rad）小；物体高度第 100 步后稳定在约 22~24 cm。机械臂 10.5% 的步数有关节离限位 < 0.05 rad。
- 抓取方式：拇指与另一根手指同时接触 48~84%（mustard、macaroni、cream_cheese 最低）；手指对物体竖直合力 -0.5~+5.5 N。
### 修改内容
相对 2026-12-02_10-04-44：
- 排查目标 x/z 不跟随的原因（model_12000）：
  - 把目标固定在 (x 0.6/0.8) × (z 0.25/0.5) 四个角时，物体最后都停在 x 0.65~0.72 m、z 0.30~0.39 m，即目标范围中心，策略不看目标的 x/z。
  - 不是够不着：IK 把抓握中心移到目标范围的 27 个点（含边界），保持手掌朝下时误差 < 0.5 cm，各关节离限位 ≥ 0.4 rad。
  - 不是奖励太小：只跟 y 时目标跟踪奖励约 12.2/步，三个方向都跟上为 21/步。
  - 不是握不住：抬起后用 IK 接管机械臂（手姿态不变、手指仍由策略控制）把物体朝 ±x、±y、±z 移 10 cm，仍握住 89~100%，各方向没有差别；机械臂不动时 100%。之前抬起后的滑落来自策略自身的手臂甩动和手腕转动。
  - 是网络没用上 x/z 输入：actor 第一层对目标 x、y、z 输入的权重列范数由初始 1.12、1.07、1.13 变为 1.19、4.45、1.50，抓握中心 x、y、z 为 1.28、3.03、1.18，只有 y 被学会。y 相关系数第 9000~10000 轮由 0.68 升到 0.97，x/z 在 3000 轮内一直在 -0.17~0.22。推断原因：目标 x（0.6~0.8，标准差 0.058）、z（0.25~0.5，标准差 0.072）均值大、变化小，而 y（±0.25，标准差 0.144）均值为 0。
- 观测归一化保持关闭：曾打开 RSL-RL 观测经验归一化训练一次（已删除），训练初期手不接触物体，接触观测标准差缩到 0.003~0.008，一接触归一化输入约为 70，接触学习推迟到约第 3000 轮，最终只学会贴着物体不握紧（IK 抬手 15 cm 时 24 个环境 0 个带起物体），所以改用相对目标观测。
- `mdp/observations.py`：新增 `object_goal_relative_position`，目标位置 - 物体中心位置，机器人根坐标系，3 维。
- `lift_env_cfg.py`：观测项 `target_object_position`（`generated_commands`，目标绝对位置 3 维 + 四元数 4 维）替换为 `target_object_relative`（`object_goal_relative_position`，截断 ±1 m、缩放 5），观测维度 136 → 132；旧 checkpoint 不能加载。目标姿态固定不随机，四元数不提供信息，一并去掉。
- 用上面的相对目标观测训练过一次（2026-12-03_09-13-04，已删除；12001 轮从头训练，评估 model_12000）：抬起 > 10 cm 71%、回合末 62.5%，到目标 < 10 cm 37.5%，相关系数 x +0.26、y +0.92、z +0.01；但抬起时机械臂关节 2、4 相对初始角漂移到 +1.7、+1.0 rad，肩、肘前倾“倒下”。原因与依据：
  - `arm_posture` 只惩罚关节 1、3、5、7，关节 2、4、6 不受约束；累加式动作也没有偏离上限。
  - 目标范围 x 0.6~0.8、z 0.25~0.5 离初始抓握中心 (0.545, 0.016, 0.425) 最多前移 25 cm、下降 17 cm。IK（手掌朝下，零空间拉回初始角）到达 27 个目标点需关节 2 平均 0.65 rad（最大 1.12）、关节 4 平均 0.58 rad（最大 1.54）。物体正上方 x 0.4~0.6、y ±0.25、z 0.2~0.4 内各关节约 ≤ 0.6 rad。
  - model_7950（只学抓取）抓取时（拇指 + 另一指接触、物体升高 < 3 cm）关节偏离 90 分位：关节 1~7 为 1.17、0.75、0.81、0.65、0.89、1.29、1.01 rad；关节 1 与 3、5 反向转动（零空间漂移）。关节 2、4 平均 +0.5、-0.4 rad（把手降到桌面）。
  - 与教师对比（抓取阶段未仿照的部分）：教师每回合用 IK 把手腕放到物体可见表面中心 0.25 m 处（预抓取初始化）；机械臂目标为 重置关节角 + 动作 × 0.005（绝对目标，只在初始位姿附近修正），手指为 × 0.015；控制频率 5 Hz，50% 概率延迟一个子步；有机械臂关节速度 -1.0、手腕速度、物体速度 -15、物体位移 -5 等惩罚；训练中没有抬起阶段，评测时用脚本把机械臂插值到固定高位关节角。
- `mdp/actions.py`：`AccumulatedJointPositionActionCfg` 新增 `max_deviation`（{关节名正则: rad}），目标角限制在 初始角 ± max_deviation 内（与软限位取交集）；默认 None 不限制（手指动作不变）。
- `config/franka_inspire/joint_pos_env_cfg.py`：机械臂动作 `max_deviation={"panda_joint[13]": 0.6, "panda_joint[24]": 0.8}`，关节 4 下限受软限位约束为 -0.772；手腕关节 5~7 只受软限位约束。仿照教师“机械臂只在初始位姿附近修正”。
- `lift_env_cfg.py`：
  - `arm_posture` 改为惩罚全部 7 个关节（原 `panda_joint[1357]`），权重保持 -0.1。试过 -0.3（2026-12-03_18-11-20，已删除）：第 100 轮姿态惩罚到 -0.62 后策略学成机械臂不动，到第 4800 轮 `reaching_object` 仍约 0.001、`good_finger_contact` 为 0。
  - 目标命令 `object_pose` 范围 x 0.6~0.8 → 0.45~0.65、y ±0.25 → ±0.2、z 0.25~0.5 → 0.25~0.40（物体重置区域正上方，抬高约 18~33 cm）。重置时相对目标观测 x -0.09~0.21 m、y -0.37~0.42 m、z 0.17~0.37 m，不会被截断。
- 其余奖励、课程、观测与 2026-12-02_10-04-44 相同；观测维度 136 → 132，旧 checkpoint 不能加载。
- 迭代轮数 12001（命令行设置），从头训练；最后保存 model_12000。

## （下一次训练，run 名称待填）
### 问题
2026-12-03_21-59-12（model_12000，48 个环境评估一个完整回合；视频 `videos/play/model_12000.mp4`）：目标跟踪明显变好，机械臂关节 1~4 不再“倒下”；抬起成功率略降，z 方向仍跟踪差，手腕关节 6、7 漂移大。
- 训练曲线：抓取阶段第 7900 轮 `good_finger_contact` 1.68、`reaching_object` 0.47（2026-12-03_09-13-04，已删除，下同：1.61、0.47）。第 9000 轮 `lifting_object` 5.62（09-13-04：3.93），学得更快，没有出现 09-13-04 第 9000 轮 10.6% 的 `object_dropping` 高峰（本次全程 ≤ 0.5%）。第 12000 轮 `lifting_object` 6.68/15（6.85），`object_goal_tracking` 5.70/16（4.71），`object_goal_tracking_fine_grained` 0.66/5（0.23），仍在上升。抬起后 `good_finger_contact` 1.68 → 1.39、`hand_surface_reaching` 1.47 → 1.15。value loss 约 2.0，`mean_noise_std` 第 2400 轮后一直在下限 0.2。
- 评估：最大升高 > 10 cm 的环境 62.5%，回合结束时仍 > 10 cm 的 54%（09-13-04：71%、62.5%）。最差：mustard 最大升高 7.0 cm、回合末 2.4 cm；cream_cheese 9.0 / 8.2 cm；raisin 12.2 / 4.8 cm；ketchup 抬到 18.4 cm 后掉落（回合末 0.9 cm）。平均接触力拇指 11.1 N、小指 8.8 N、无名指 2.3 N、中指 1.4 N、食指 0.8 N，主要靠拇指和小指夹持。
- 目标跟踪：回合末到目标 < 5 cm 的环境 40%、< 10 cm 的 54%（09-13-04：8%、37.5%），平均 18.5 cm。抬起成功的环境中平均误差 / 相关系数 x 2.1 cm / +0.84、y 2.6 cm / +0.96、z 5.7 cm / +0.20（09-13-04：x +0.26、y +0.92、z +0.01）。z 方向物体平均高 28.2 cm，目标平均 32.1 cm，偏低约 4 cm；物体高度标准差 10.5 cm，大于目标的 4.7 cm。
- 机械臂（相对初始角，物体升高 > 10 cm 的步）：关节 1~7 的 50 分位 0.32、0.21、0.59、0.24、0.21、0.28、0.40 rad，90 分位 0.56、0.52、0.60、0.53、0.60、0.55、1.52 rad。关节 1~4 都在 max_deviation 内，关节 2 平均只偏 +0.06 rad（09-13-04 为 +1.7）。但关节 3 一半时间压在 +0.6 rad 上限，关节 1 平均 -0.31 rad，两者反向转动（零空间漂移仍在）。手腕不限幅：关节 6 最大 1.73 rad，关节 7 最大 1.89 rad、90 分位 1.52 rad。机械臂关节离软限位 < 0.05 rad 的步数 3.3%。
- 成功率测试（240 个环境 × 3 回合，seed 1、2 各一次，共 1440 次，每种物体 120 次；成功 = 回合结束时物体中心比初始高 > 10 cm，仿照教师评测）：总成功率 62.4%（95% 置信区间 59.8~64.8%；seed 1 为 62.5%、seed 2 为 62.2%），回合中最大升高 > 10 cm 70.5%，回合末到目标 < 5 cm 46.0%、< 10 cm 60.5%，掉落 / 出界提前终止 0.9%。
  - 按物体成功率（括号内为最大升高 > 10 cm）：tuna 89.2%（90.0%）、ranch 88.3%（95.8%）、bbq 86.7%（99.2%）、peaches 85.8%（96.7%）、mushrooms 75.0%（83.3%）、ketchup 74.2%（89.2%）、raisin 59.2%（64.2%）、mayo 52.5%（70.8%）、macaroni 50.9%（55.0%）、cream_cheese 41.6%（45.0%）、butter 33.4%（39.1%）、mustard 11.7%（17.5%）。
  - 竖高瓶子 mustard 和扁盒子 butter、cream_cheese、macaroni 最差，主要是没抓起来而不是抬起后掉落；mayo、ketchup、bbq 抬起后掉落最多（两项相差 12~18 个百分点）。
### 修改内容
相对 2026-12-03_21-59-12：
- 更换数据集：HOPE 的 12 个物体 → YCB + UniDex 的 12 个物体（`assets/objects/ycb_unidex/<物体>/<物体>.usd`），环境 i 为第 i % 12 个，顺序按 `docs/数据集.png` 中 YCB + UniDex 一栏从左到右、从上到下。
- 碰撞凸块数按形状定为 1~8（1 = 单个凸包，> 1 = 凸分解最多这么多块，每块 ≤ 32 个顶点）；括号内为尺寸、网格体积 / 凸包体积：
  - soft_scrub 3（10×7×25 cm，0.91，瓶身、瓶肩、瓶颈）、030_fork 4（20×2.7×1.6 cm，0.46）、015_peach 1（6 cm，0.99）、065-a_cups 8（5.7×5.7×6.2 cm，0.19，空心杯壁分块）；
  - 014_lemon 1（6×6×5 cm，0.99）、coffee_can 1（10×10×14 cm，0.92）、tank 4（7×14×7 cm，0.58）、pillow 2（11×4×5 cm，0.90）；
  - teddy_bear 6（10×9×13 cm，0.53）、cuboid 1（5×5×14 cm，1.00）、package_box 1（10×4×12 cm，0.91）、human 6（20×4×20 cm，0.25，T 字姿势）。
  - 原来所有 HOPE 物体统一改为单个凸包；USD 中为凸分解最多 32 块（coffee_can、soft_scrub 来自 RoboLab，为 256 块），均不改 USD 文件。
- `mdp/events.py`：`set_object_collision_approximation` 的参数 `approximation`（统一近似方式）改为 `max_convex_hulls`（按物体的凸块数列表，由 prim 路径中的环境序号取第 i % n 个）。
- `config/franka_inspire/joint_pos_env_cfg.py`：`HOPE_DIR` / `HOPE_OBJECTS` 替换为 `YCB_UNIDEX_DIR` / `YCB_UNIDEX_OBJECTS`（{物体名: 凸块数}），物体 `usd_path` 和碰撞事件参数随之修改。
- `lift_env_cfg.py`、`mdp/rewards.py`：只改注释（目标范围按 HOPE 物体高度定；YCB + UniDex 翻倒时中心最多升高约 3.6 cm，`min_lift` 0.10 仍够）。
- 物体质量和摩擦用 USD 自带的值：多数 0.013~0.12 kg，coffee_can 0.297 kg；soft_scrub 的 USD 质量为 0，由 PhysX 按碰撞体积算出 1.5 kg。物体中心离桌面 0.8~12.5 cm（原 HOPE 中心高 0.074 m）。
- 冒烟测试（24 个环境）：各环境物体与凸块数正确，观测 132 维不变；零动作 100 步后物体静止（最大速度 0.009 m/s），中心比设定高度低 0.3~0.6 cm（pillow 1.25 cm）；训练 2 轮正常。
