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

## logs/rsl_rl/franka_inspire/2026-12-03_21-59-12
### 问题
2026-11-23_13-54-08（model_6000，从 11-06-47 的 model_3000 继续训练 3000 轮，64 个环境评估一个完整回合）：能抓起方块，但抓法是掌心朝上托住，机械臂压在关节极限上；只有一种方块，目标跟踪也不准。
- 抬起：64/64 个环境将方块抬离桌面；第 150 步后 97% 的时间保持离桌，最低角点最大高度平均 41 cm。训练曲线 `lifting_object` 12.3/15，`object_dropping` 终止 1.7%，动作噪声 0.74。
- 抓取方式：仍为掌心朝上托住方块（视频 `videos/play/model_6000.mp4`）。离桌期间手指合力竖直分量均值 -3.9 N（向下）；接触最多的连杆为 rh_little_1（91%）、rh_thumb_3（74%）、rh_thumb_2（58%）；中指仅 28% 的环境参与。
- 抓取前：方块在桌面上且手指向下压 > 2 N 的步数占 8.5%。
- 目标跟踪：第 200 步方块到目标距离平均 11.7 cm。y 方向相关系数 0.98，x、z 方向 -0.14、0.17，只跟随左右方向的目标。
- 机械臂姿态：持握时 panda_joint4 均值 -3.05 rad（下限 -3.07），panda_joint6 均值 3.75 rad（上限 3.75），两个关节仍压在极限上；`arm_joint_limit` 全程约 -2.7~-2.8，惩罚不足以让策略改变抓法。

中间训练 2026-12-02_10-04-44（已删除；HOPE 物体、绝对目标观测、目标 x 0.6~0.8 / y ±0.25 / z 0.25~0.5、`arm_posture` 只罚关节 1、3、5、7；model_12000，48 个环境评估一个完整回合）：加回目标跟踪后机械臂漂移明显减小、抬起后能保持住；但目标只在左右方向（y）被跟随，前后（x）和高度（z）基本不跟；mustard 在抓取时被碰倒。
- 训练曲线：第 8000 轮前 `good_finger_contact` 1.63/2，`finger_horizontal_force` 0.76，`finger_press_penalty` -0.16。第 12000 轮 `lifting_object` 8.47/15，`object_goal_tracking` 6.07/16，`object_goal_tracking_fine_grained` 0.29/5；抬起阶段 `good_finger_contact` 降到 1.44、`hand_surface_reaching` 1.45 → 1.17。`object_dropping` 终止 0.5%，value loss 1.45，`mean_noise_std` 一直在下限 0.2。
- 评估：最大升高 > 10 cm 的环境 77%，回合结束时仍 > 10 cm 的 73%，> 2 cm 的 88%。回合末平均升高 mushrooms、tuna 35 cm ~ ketchup 13 cm，mustard -0.7 cm；ketchup（22 → 13 cm）、ranch（32 → 24 cm）有滑落。
- mustard：4 个环境中 3 个抬不起来，手从侧上方去抓竖立的瓶子，第 45~60 帧瓶子被推倒。
- 目标跟踪：回合末物体到目标距离平均 18.9 cm、中位数 12.9 cm；< 5 cm 4%，< 10 cm 25%。抬起成功的环境中相关系数 y 0.98、x -0.17、z 0.22，平均绝对误差 y 2.8 cm、x 7.3 cm、z 8.4 cm。
- 机械臂：第 100~225 步关节 2 比初始角大 0.57 → 0.98 rad、关节 4 大 0.11 → 0.60 rad、关节 7 大 0.38 → 0.56 rad，仍在缓慢变化；10.5% 的步数有关节离限位 < 0.05 rad。
- 抓取方式：拇指与另一根手指同时接触 48~84%（mustard、macaroni、cream_cheese 最低）；手指对物体竖直合力 -0.5~+5.5 N。

### 修改内容
相对 2026-11-23_13-54-08，只写当前代码的最终状态（含已删除的 2026-12-02_10-04-44 的改动）。仿照 RobustDexGrasp 教师策略，不做预抓取初始化；一次训练中前 8000 轮只学抓取，第 8000~9000 轮打开抬起和目标跟踪奖励，最终 checkpoint 自己完成抓取、抬起并把物体移到目标位置，play 不需要额外的抬升代码。
- 抓取物体：DexCube 换为 `assets/objects/hope` 的 12 个物体（bbq、ketchup、macaroni、peaches、mushrooms、mustard、cream_cheese、mayo、butter、ranch、raisin、tuna），`MultiUsdFileCfg` 按环境序号轮流分配，`scene.replicate_physics = False`；质量和摩擦用 USD 自带值。
  - 添加 YCB+UniDex HOPE HOT3D HANDAL VOMP数据集，原静摩擦和动摩擦为2或0.2,恢复系数0～0.3
  - 新文件 `mdp/events.py`：prestartup 事件 `set_object_collision_approximation` 把物体碰撞改为单个凸包（原凸分解在 2048 个环境下 PhysX 接触缓冲区溢出）；startup 事件 `set_object_rest_height` 按各物体半高设置初始高度。
  - 重置时位置 x ±0.1、y ±0.25 m 随机，yaw ∈ [-π, π] 随机（物体仍立在桌面上）。
- 机械臂初始关节角按 `docs/L形_insprie.png` 改为 (0, -0.55, 0, -2.30, 0, 1.75, -0.087)：手掌朝下、手指水平朝前，j4 离下限 0.77 rad。灵巧手初始手型不变。
- 执行器刚度 / 阻尼：`frank_inspire.py` 中为机械臂 16000 / 600、灵巧手 600 / 20，任务配置 `joint_pos_env_cfg.py` 中覆盖为 400 / 80、20 / 1。
- 目标位姿：命令 `object_pose`，目标位置在机器人根坐标系中均匀采样，x 0.45~0.65 m、y ±0.2 m、z 0.25~0.40 m（物体重置区域正上方，抬高约 18~33 cm），姿态不随机，每回合采样一次（5 s）；`joint_pos_env_cfg.py` 中 `body_name` 设为 `rh_hand_base`。目标高度始终满足 10 cm 的抬起条件，与 `lifting_object` 不冲突。12-02_10-04-44 用的是 x 0.6~0.8、y ±0.25、z 0.25~0.5，离初始抓握中心最多前移 25 cm、下降 17 cm，IK 到达需关节 2 平均 0.65 rad（最大 1.12）、关节 4 平均 0.58 rad（最大 1.54），机械臂会前倾“倒下”。
- 动作：累加式关节位置控制（新文件 `mdp/actions.py`，`AccumulatedJointPositionAction`）。目标角 = clamp(上一步目标角 + clip(scale × action, ±scale), 上下限)，每回合重置为初始关节角；机械臂每步最多 0.02 rad，灵巧手 6 个主动关节每步最多 0.05 rad。手指被物体挡住后目标角仍能继续往里收，握力随之增大。
  - `max_deviation`（{关节名正则: rad}）：目标角限制在 初始角 ± max_deviation 内（与软限位取交集），默认 None 不限制；机械臂设为 `{"panda_joint[13]": 0.6, "panda_joint[24]": 0.8}`，关节 4 下限受软限位约束为 -0.772，手腕关节 5~7 只受软限位约束。仿照教师“机械臂只在初始位姿附近修正”。12-02_10-04-44 没有该限幅，加上相对目标观测试训的 2026-12-03_09-13-04（已删除）抬起时关节 2、4 漂移到 +1.7、+1.0 rad。
- 接触传感器 `finger_object_contact`：开启 `track_friction_forces`，`max_contact_data_count_per_prim` 64。接触力统一用“法向力 + 摩擦力”（`finger_link_contact_forces`，摩擦力符号已用实验验证）；开启后速度约慢 2%。
- 观测仿照 RobustDexGrasp 教师（`allegro_teacher/Environment.hpp` 的 obDouble_r_ 加 `observe_vision_new` 的 af_vec）：actor 与 critic 输入同一组 132 维观测，特权信息对称（`rsl_rl_ppo_cfg.py` 中 `obs_groups` 的 critic 为 `["policy"]`，无 critic 观测组）。旧 checkpoint 不能加载。
  - `joint_pos`（19 维，教师 gc_r）、`joint_target_error`（13 维，教师 target - q）。
  - `finger_contact`（五指是否接触，5 维，教师 contacts_r_af）、`finger_contact_force`（五指接触力大小，法向 + 摩擦，截断 30 N、缩放 0.1，5 维，教师 impulses_r_af）。
  - `hand_link_height`（手部 18 个连杆离桌面高度，缩放 5，教师 joint_height_w）、`arm_link_height`（panda_link3~7 与 dg_L_flange 离桌面高度，缩放 2，教师 arm_height_w）。
  - `grasp_center_position`（抓握中心相对环境原点，3 维，教师 hand_center_w）、`hand_orientation`（手掌在机器人根坐标系中的旋转矩阵前两列，6 维，替代教师的两组手腕欧拉角，避免 ±π 跳变）。
  - `link_surface_vector`（手部 18 个连杆指向物体表面最近点的向量，256 个表面采样点近似，手掌坐标系，缩放 5，54 维，教师 af_vec）。18 个连杆：rh_hand_base、拇指 2/3/4/指腹/指尖、四指 1/2/指尖。
  - `target_object_relative`（`object_goal_relative_position`，目标位置 - 物体中心位置，机器人根坐标系，截断 ±1 m、缩放 5，3 维）。12-02_10-04-44 用目标绝对位姿 `target_object_position`（7 维，共 136 维），策略只学会跟随 y：actor 第一层对目标 x、y、z 输入的权重列范数由初始 1.12、1.07、1.13 变为 1.19、4.45、1.50；目标 x、z 均值大、变化小（标准差 0.058、0.072），y 均值为 0（标准差 0.144）。排除了够不着（IK 到 27 个目标点误差 < 0.5 cm）、奖励太小（三向都跟上 21/步 vs 只跟 y 12.2/步）、握不住（IK 移动 ±10 cm 仍握住 89~100%）。目标姿态固定不随机，四元数不提供信息，一并去掉。
  - 观测归一化保持关闭：曾打开 RSL-RL 观测经验归一化训练一次（已删除），接触观测标准差缩到 0.003~0.008，一接触归一化输入约为 70，最终只学会贴着物体不握紧。
  - 与教师相同，不含关节速度、物体位置 / 点云、上一步动作。
- `mdp/observations.py` 新增 `object_half_size`、`object_lift_height`、`finger_link_contact_forces`、`link_height_above_table`、`link_object_surface_vector`、`finger_contact_force_norm`、`grasp_center_position`、`hand_orientation_6d`、`object_goal_relative_position` 等。
- 奖励（权重）：
  - `reaching_object` 1（抓握中心到物体中心，std 0.1）。
  - `lifting_object`（`object_lift`）：升高 0~10 cm 给 0~1/5，≥ 10 cm 给 1，再往上不加分；初始权重 0，由课程升到 15。
  - `hand_surface_reaching` 2：拇指指尖、拇指指腹、四指指尖到物体表面最近点的距离，tanh 核（std 3 cm）加权平均（拇指两项权重 2，四指各 1）；抓握中心距物体 < 8 cm 时生效。
  - `good_finger_contact` 2：拇指与另一根手指同时接触（> 1 N）时为 1。
  - `finger_horizontal_force` 2：各手指接触力水平分量（拇指上限 20 N、四指 10 N；拇指权重 1/2、四指各 1/8），乘以拇指与四指水平合力的对向系数，并要求拇指与另一根手指同时接触。
  - `finger_press_penalty` -2：物体升高 < 2 cm 时，手指对物体的向下合力超过 1 N 的部分，10 N 封顶。
  - `hand_table_proximity` -0.2：5 个指尖离桌面 < 1 cm 时按 -log(h / 1 cm) 惩罚（h 截断到 ≥ 2 mm），取平均。
  - `object_motion` -1：物体升高 < 2 cm 时，水平线速度（0.5 m/s 封顶）与角速度（5 rad/s 封顶）归一化后求和。
  - `arm_posture` -0.1：惩罚全部 7 个关节偏离初始角（12-02_10-04-44 只罚关节 1、3、5、7）。试过 -0.3（2026-12-03_18-11-20，已删除）：策略学成机械臂不动，到第 4800 轮 `good_finger_contact` 为 0。
  - `arm_contact_penalty` -2、`action_rate`（`action_rate_l2_clamped`）-1e-4、`joint_vel`（截断到 ±3 rad/s）-1e-4、`hand_joint_vel`（截断到 ±10 rad/s）-1e-4。
  - `object_goal_tracking` 与 `object_goal_tracking_fine_grained`（`object_goal_distance`，1 - tanh(物体到目标距离 / std)，std 0.3 / 0.05）：物体中心相对初始升高 ≥ 10 cm 时才给分（原为中心高度 > 4 cm），去掉接触门控（与 `lifting_object` 相同：不握住物体无法一直保持在 10 cm 以上，而手掌不在接触传感器内，门控会让握稳时的得分随指尖接触力忽有忽无）；初始权重 0，由课程升到 16、5。
  - 删除 `arm_joint_limit`、`fingertip_reaching`。
- 终止：新增 `object_out_of_bounds`（物体离环境原点 > 2 m）。
- 课程（新文件 `mdp/curriculums.py`，`linear_reward_weight` 线性过渡）：`action_rate`、`joint_vel` 在第 48000~96000 步从 -1e-4 变为 -1e-2；`lifting_object`、`object_goal_tracking`、`object_goal_tracking_fine_grained` 在第 192000~216000 步（第 8000~9000 轮）从 0 变为 15、16、5。步数按本次运行计数，`--resume` 会从 0 重新计数。
- PPO（`agents/rsl_rl_ppo_cfg.py`）：策略改为 `MinStdActorCritic`（新文件 `agents/min_std_actor_critic.py`，动作分布标准差截断到 [0.2, 1.0]），初始噪声 1.0 → 0.5，熵系数 0.006 → 0；隐藏层 [256, 128, 64] → [512, 256, 128]；`clip_actions = None`；默认迭代轮数 1500 → 12000。
- 与教师对比（抓取阶段未仿照的部分）：教师每回合用 IK 把手腕放到物体可见表面中心 0.25 m 处（预抓取初始化）；机械臂目标为 重置关节角 + 动作 × 0.005（绝对目标，只在初始位姿附近修正），手指为 × 0.015；控制频率 5 Hz，50% 概率延迟一个子步；有机械臂关节速度 -1.0、手腕速度、物体速度 -15、物体位移 -5 等惩罚；训练中没有抬起阶段，评测时用脚本把机械臂插值到固定高位关节角。
- 迭代轮数 12001（命令行设置），从头训练；最后保存 model_12000。

## logs/rsl_rl/franka_inspire/2026-12-04_10-10-28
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
- 物体质量和摩擦用 USD 自带的值：多数 0.013~0.12 kg，coffee_can 0.297 kg；soft_scrub 的 USD 质量为 1.5 kg。物体中心离桌面 0.8~12.5 cm（原 HOPE 中心高 0.074 m）。
- 冒烟测试（24 个环境）：各环境物体与凸块数正确，观测 132 维不变；零动作 100 步后物体静止（最大速度 0.009 m/s），中心比设定高度低 0.3~0.6 cm（pillow 1.25 cm）；训练 2 轮正常。
- 迭代轮数 12001（命令行设置），从头训练；最后保存 model_12000。

## logs/rsl_rl/franka_inspire/2026-12-06_19-36-53
### 问题
2026-12-04_10-10-28（model_12000；视频 `videos/play/model_12000.mp4`）：YCB + UniDex 总体能抓起，目标跟踪比 HOPE 时好，但 soft_scrub、coffee_can 抓不起来，手腕关节 5 转动大。
- 训练曲线：第 9000 轮后 `lifting_object` 6.09 → 6.72/15、`object_goal_tracking` 4.83 → 6.40/16、`object_goal_tracking_fine_grained` 0.36 → 1.35/5，仍在上升；`mean_reward` 87；`object_dropping` 0.8%。
- 评估（48 个环境一个回合）：最大升高 > 10 cm 的环境 72.9%，回合末 > 10 cm 64.6%；回合末到目标 < 5 cm 64.6%（21-59-12：40%）；z 方向平均误差 / 相关系数 3.6 cm / +0.47（21-59-12：5.7 cm / +0.20）。
- 机械臂：关节 1~4 在 max_deviation 内，无关节靠近限位；手腕关节 5 偏离初始角 50 分位 0.73 rad、最大 2.68 rad，抬起后 50 分位 0.85 rad。
- 成功率测试（240 个环境 × 3 回合，seed 1、2 各一次，共 1440 次；见 `笔记/成功率测试.md`）：总成功率 61.1%（95% 置信区间 58.6~63.6%），最大升高 > 10 cm 66.7%，回合末到目标 < 5 cm 59.7%。
  - 按物体：015_peach、065-a_cups 100%，014_lemon 97.5%，cuboid 89.2%，teddy_bear 86.7%，pillow 79.2%，tank 70.8%，package_box 61.7%，030_fork 25.8%，human 21.7%，coffee_can 0.8%，soft_scrub 0%。
  - soft_scrub（1.5 kg）被推倒；coffee_can 只有 14.2% 中途抬起过 > 10 cm，之后掉落，手指竖直合力 -6.6 N（向下压）；human 多被碰倒。

中间训练（均已删除，改动已并入下面的修改内容）：
- 2026-12-05_09-04-29（换为 HOT3D、最低点初始化、物体中心；USD 质量，手部力矩上限 5 N·m）：成功率 14.2%（seed 1、2 共 1440 次），12 个物体中 6 个为 0%。
  - 逐物体：glasses 60.8%、ceramic_mug 40.0%、wooden_spoons 36.7%、wooden_bowl 27.5%、computer_mouse 3.3%、lizard_figurine 1.7%；dumbbell、birdhouse、megaphone、frozen_vegetable_block、foam_roller、frozen_waffles 0%。离目标 < 5 cm 0.1%。
  - 握住了但抬不起来：失败物体 78~83% 的步数拇指 + 另一指同时接触，但最大升高约 0；握持时手指总接触力 13~35 N。
  - computer_mouse 一开始就倒：USD 根 prim 上的 `xformOp:rotateXYZ (90, 0, 0)` 被 Isaac Lab 用 `init_state.rot` 覆盖，鼠标长轴朝上立在桌面上。
  - 成功的抬起多是铲、推起来的：wooden_bowl 平均被推动 31 cm、倾斜 80°。
  - 机械臂：关节 1、2 一直压在 max_deviation 上；手腕关节 5、7 的 50 分位 1.27、1.6 rad。
  - 摩擦：HOT3D 物体静 / 动摩擦 2.0、恢复系数 0.1，手指和桌面用默认材料 0.5，组合方式 average，有效摩擦 1.25。
- 2026-12-05_21-41-48（手部力矩上限 10 N·m、鼠标默认朝向、世界竖直轴随机 yaw；抬起课程提前到第 5000 轮）：成功率 8.5%。抓取学得慢，`good_finger_contact` 第 4000 轮 0.36、第 6000 轮 1.4，第 5000 轮打开抬起奖励时抓取还没学好。力矩上限加到 10 后握力没有变大（12~27 N）：只有中指力矩顶在 10 N·m，其余手指目标角在闭合限位上、力矩约 1 N·m，手握成拳。物体中心在抓握中心沿手指方向 +5~8 cm 处，`GRASP_CENTER_OFFSET`（手掌中心正下方）不是拇指与四指的对夹点，相差约 7 cm。
- 2026-12-06_10-10-22（抓握中心移到对夹点；课程改回第 8000 轮）：成功率 8.0%。
  - 逐物体：glasses 53.3%、wooden_bowl 35.0%、computer_mouse 4.2%、lizard_figurine 1.7%、wooden_spoons 0.8%；ceramic_mug 0%；其余 0%。
  - 抓取学得快：`good_finger_contact` 第 1000 轮 1.43；握持时物体中心离抓握中心 1.4~3.5 cm。
  - 握住不抬：握持开始后抓握中心最多只升高 0.1~0.7 cm，是手没有往上抬；`lifting_object` 第 12000 轮 0.64；动作噪声 std 第 2000 轮起压在下限 0.2。
  - 握力：五指总接触力 8~19 N，≤ 0.5 kg 的物体握力是需要值的 3~10 倍，≥ 1 kg 的物体不够或勉强。

### 修改内容（相对 2026-12-04_10-10-28）
数据集与物体放置：
- 新文件 `config/franka_inspire/object_datasets.py`：集中放 5 个数据集（`OBJECT_DATASETS` = {数据集名: {物体名: 凸块数}}），顺序按 `docs/数据集.png` 各栏从左到右、从上到下；`object_usd_paths(数据集)` 返回 USD 路径（自动区分 `<物体>/<物体>.usd` 和 `<物体>.usd`），`object_max_convex_hulls(数据集)` 返回凸块数列表。
  - hope：12 个物体，全部 1；ycb_unidex：12 个物体，1~8，与 2026-12-04_10-10-28 相同。
  - hot3d：12 个物体，1~16：glasses 16、computer_mouse 1、dumbbell 3、frozen_vegetable_block 1、ceramic_mug 12、birdhouse 6、wooden_spoons 4、megaphone 4、foam_roller 1、frozen_waffles 1、wooden_bowl 16、lizard_figurine 10。
  - handal：12 个工具，2~16；vomp：13 个物体，1~16。凸块数按形状定：近似凸的 1~2；有柄的工具 2~4；空心容器 10~16；薄框、多肢体的 10~16。
- 更换数据集：YCB + UniDex → HOT3D 的 12 个物体（`assets/objects/hot3d/<物体>.usd`），环境 i 为第 i % 12 个。`joint_pos_env_cfg.py`：删除 `YCB_UNIDEX_DIR` / `YCB_UNIDEX_OBJECTS`，改为 `OBJECT_DATASET = "hot3d"`。
  - 物体质量用 USD 设定的值：glasses、computer_mouse 0.1 kg，frozen_waffles 0.25 kg，ceramic_mug、wooden_bowl、lizard_figurine 0.5 kg，wooden_spoons 0.2 kg，frozen_vegetable_block、foam_roller 1.0 kg，birdhouse、megaphone 1.5 kg，dumbbell 2.27 kg。
  - 物体中心离桌面 0.9~15.1 cm；`lift_env_cfg.py` 目标范围注释补充 HOT3D 的中心高度。
- 物体初始位姿（仿照 RobustDexGrasp `rsc/get_lowest_point.py` 的最低点初始化）：
  - `mdp/observations.py`：新函数 `object_collision_bounds`（物体坐标系中碰撞网格顶点的最小 / 最大角，首次调用时从 USD 读取并缓存）；删除 `object_half_size`。
  - `mdp/events.py`：startup 事件 `set_object_rest_height` 改为 `set_object_rest_pose`：默认朝向取物体 USD 根 prim 上的 `xformOp:rotateXYZ`（computer_mouse 为 (90, 0, 0)，其余为单位四元数），默认高度 = -（包围盒 8 个角按默认朝向旋转后的最小 z）。
  - `mdp/events.py`：新增 `reset_root_state_uniform_world_yaw`，同 Isaac Lab 的 `reset_root_state_uniform`，但随机旋转左乘默认朝向（绕世界竖直轴转），不会把放平的鼠标翻到侧面；`lift_env_cfg.py` 的 `reset_object_position` 改用它，参数不变。
- 物体位置改用物体中心（碰撞网格包围盒中心）而不是原点：原点在底面的高物体、宽口容器侧倒时原点会升高 14~22 cm（推倒就能拿抬升奖励），接近奖励会把手拉向物体底面。
  - `mdp/observations.py`：新函数 `object_center_pos_w` = 原点 + 旋转后的中心偏移；`object_lift_height` 改为“当前中心高 - 初始中心高”（初始中心高 = 默认原点高 + 中心偏移按默认朝向旋转后的 z），用于 `object_lift`、目标奖励门控、`object_motion_before_lift`、`finger_press_object_on_table`；观测 `object_goal_relative_position` 改为 目标 - 物体中心。
  - `mdp/rewards.py`：`object_goal_distance`、`object_ee_distance`（`reaching_object`）、`_ee_object_distance`（`hand_surface_reaching` 的距离门控）改用物体中心；`object_lift` 注释补充 HOT3D、VOMP 宽口碗侧立时中心约升高 7.5 cm，`min_lift` 0.10 仍够。

手与抓握中心：
- `joint_pos_env_cfg.py`：新增 `HAND_EFFORT_LIMIT = 10.0`，灵巧手执行器 `effort_limit_sim` 由 5 改为 URDF 标称的 10 N·m（只在本任务的副本上 `replace`，不改 frank_inspire.py）。
- `joint_pos_env_cfg.py`：抓握中心 `GRASP_CENTER_OFFSET`（rh_hand_base 坐标系）由手掌中心正下方的 (-0.054, 0.07, 0.014) 改为拇指与食指的对夹点 (-0.051, 0.140, 0.042)：手在空中各手指同时闭合时拇指尖与食指尖最近相距 2.9 cm，取此时两者中点。影响观测 `grasp_center_position`、奖励 `reaching_object`、`hand_surface_reaching` 的 8 cm 门控。

课程：抬起与目标跟踪仍在第 8000~9000 轮打开（2026-12-05_21-41-48 试过第 5000 轮，抓取还没学好，改回）。

预抓取重置（仿照 RobustDexGrasp 教师 train.py）：每回合重置时机械臂直接放到预抓取位姿，play 时从初始位姿插值靠近。
- `mdp/events.py`：新增 `reset_robot_to_pregrasp`（reset 事件，在 `reset_object_position` 之后）：
  - 候选朝向：接近方向从正上方、或从物体指向机器人底座一侧斜上方 45°（手掌法向 -X 指向物体），每个方向绕接近轴取 8 个手指方向，共 16 个。
  - 打分：物体表面 256 点沿对夹方向（`PINCH_AXIS` 去掉沿接近轴的分量）的宽度 × 5，宽度 > 8 cm 加 10；再加 0.5 ×（1 - 手指方向与世界 +x 的余弦）。
  - 目标：抓握中心在物体中心沿接近方向 25 cm 处；16 个候选同时做迭代 DLS IK（阻尼 0.05，20 轮），位置 < 1 cm、姿态 < 3° 为收敛，在收敛的候选中取分数最低的，都不收敛时保持初始关节角。
  - IK 的正运动学与雅可比由新文件 `mdp/kinematics.py`（`SerialChain`）按 `franka_inspire_dg.urdf` 中 panda_link0 → rh_hand_base 的关节链在张量上计算，不调用 PhysX；转动轴都是 z 时走快速路径。与 PhysX 对比：位置差 0.002 mm、姿态差 0.0001°；线速度雅可比与数值微分相差 1e-4。
  - 最初版本用 PhysX 求运动学（每轮写关节角、`sim.forward()`、读 PhysX 雅可比，前 3 个候选依次解，每个 30 轮）：训练时 `init_at_random_ep_len=True` 使回合起点错开，4096 个环境每个控制步约 16 个重置，每次调用要做 31~93 次全场景运动学更新，1024 个环境时每次调用 70 ms（一个控制步 31 ms），采样时间明显变长（训练 2026-12-06_19-13-57 时发现）。改为张量运动学后每次调用约 10~20 ms（与训练共用 GPU 时测得）；20 轮与 50 轮选出的解相同（256 个环境中关节角差 > 0.05 rad 的为 0）。
  - 结果写入 `default_joint_pos`（动作重置目标、`max_deviation` 限幅、`arm_posture` 惩罚都以它为参考）；初始关节角保存为 `env._nominal_joint_pos`。
- `mdp/actions.py`：`AccumulatedJointPositionAction` 的 `max_deviation` 上下限改为每次重置时按本回合 `default_joint_pos`（预抓取关节角）重新计算；新增 `approach_steps`（只用于 play）：回合前 N 步忽略策略动作，前 3/4 步目标角由重置时的关节角线性插值到 `default_joint_pos`，后 1/4 步保持。
- `mdp/observations.py`：新增 `joint_pos_rel_nominal`（关节角 - 固定初始关节角）。
- `lift_env_cfg.py`：观测 `joint_pos` 由 `joint_pos_rel` 改为 `joint_pos_rel_nominal`（预抓取重置后 `joint_pos_rel` 会变成相对预抓取的角度）。
- `config/franka_inspire/joint_pos_env_cfg.py`：新增 `PREGRASP_DISTANCE = 0.25`、`PINCH_AXIS = (0.518, 0.736, -0.437)`（手张开时拇指指腹 → 食指指腹，相距 10.4 cm）、`PREGRASP_MAX_WIDTH = 0.08`、`PLAY_APPROACH_STEPS = 80`；注册预抓取事件；Play 配置中事件 `start_from_nominal=True`、两组动作 `approach_steps=80`、回合延长 1.6 s。
- 验证（hot3d，48 个环境）：
  - 重置事件顺序 reset_all → reset_object_position → reset_robot_to_pregrasp；IK 收敛 96/96；48 个环境重置耗时 0.36 s。
  - 重置后抓握中心到物体中心 24.8~25.2 cm，手掌法向对准物体（cos 1.000）；glasses、mug、birdhouse、megaphone、wooden_bowl、lizard 选正上方，其余物体正上方与斜上方混合；预抓取关节角离初始角最大 0.45~1.83 rad。
  - 零动作 100 步后机械臂保持预抓取关节角，物体升高 -0.3~-0.5 cm（落定，与改动前相同）；部分环境重置时其余环境关节角不变；观测 132 维；训练 2 轮正常。
  - Play：插值 80 步后关节角离预抓取 0.01~0.04 rad，抓握中心离物体中心 25.3~26.5 cm，手掌对准（cos ≥ 0.999），途中不碰物体。
- 迭代轮数 15001（命令行设置），从头训练；最后保存 model_15000。

## logs/rsl_rl/franka_inspire/2026-12-07_09-50-30
### 问题
2026-12-06_19-36-53（model_15000；视频 `videos/play/model_15000.mp4`）：HOT3D 成功率 10.6%（240 个环境 × 3 回合，seed 1，Play 插值靠近）；直接从预抓取位姿开始（与训练相同）11.8%；model_12000 为 11.0%，第 12000~15000 轮成功率不再提高。
- 逐物体成功率：ceramic_mug 75%、glasses 45%、wooden_spoons 6.7%；其余 9 个物体 0%（wooden_bowl 由 2026-12-06_10-10-22（已删除）的 35% 降到 0%）。
- 轻物体握住但不抬：computer_mouse（0.1 kg，握持指力 10 N）、frozen_waffles、wooden_bowl、lizard_figurine 握持后抓握中心最大只升高 0.3~3.7 cm，握力足够，是策略不抬臂。
- 重物体握力不够：dumbbell（2.27 kg）需约 18 N、实际 14.6 N；megaphone（1.5 kg）需约 12 N、实际 7.2 N。
- 抬起奖励在第 8000 轮才打开，动作噪声标准差第 2000 轮已降到下限 0.2；`good_finger_contact` 第 2000 轮已到 1.27，抓取学得早，抬起只学会了碰巧能抬的 glasses、mug。
- 握持时关节 2 常贴 max_deviation 上界（预抓取解 + 0.8，mouse 61%、frozen_vegetable_block 81%、foam_roller 61%），关节 3 贴 -0.6 下界；关节 4 的预抓取解离软限位下限只有 0.2~0.5 rad。
- 每轮耗时约 2.36 s（采集 2.23 s + 学习 0.13 s）。

### 修改内容（相对 2026-12-06_19-36-53）
- `lift_env_cfg.py`：
  - 抬起奖励 `lifting_object` 与目标跟踪 `object_goal_tracking`、`object_goal_tracking_fine_grained` 的课程由第 8000~9000 轮（192000~216000 步）提前到第 6000~7000 轮（144000~168000 步），终值不变（15、16、5）。
  - `lifting_object` 的 `partial_ratio` 由 1/5 改为 0.4：升高 0~10 cm 时给 0~0.4 分，10 cm 及以上给 1 分。
- 物体质量上限 0.25 kg（仿照 RobustDexGrasp：训练物体 URDF 质量都 <= 0.25 kg，35 个中 29 个正好 0.25 kg；DemoGrasp 未设质量，按 1000 kg/m³ 估算中位数约 0.27 kg）：
  - `mdp/events.py` 新增 startup 事件 `cap_object_mass`：质量大于 max_mass 的物体设为 max_mass，惯量张量按同一比例缩放，同步 `default_mass`、`default_inertia`；更轻的物体不变。
  - `joint_pos_env_cfg.py` 新增常量 `OBJECT_MAX_MASS = 0.25` 并注册该事件。
  - HOT3D 质量变化：dumbbell 2.27 → 0.25，birdhouse、megaphone 1.5 → 0.25，frozen_vegetable_block、foam_roller 1.0 → 0.25，ceramic_mug、wooden_bowl、lizard_figurine 0.5 → 0.25；glasses、computer_mouse 0.1，wooden_spoons 0.2，frozen_waffles 0.25 不变。
  - 验证（24 个环境）：惯量比例与质量比例一致（dumbbell 0.110、mug 0.500）；零动作 50 步后物体升高 -0.3~-0.5 cm（glasses -1.5 cm），都在桌面上。
- `joint_pos_env_cfg.py`：机械臂动作 `max_deviation` 由 `{"panda_joint[13]": 0.6, "panda_joint[24]": 0.8}` 放宽为 `{"panda_joint[13]": 0.8, "panda_joint[24]": 1.0}`（以本回合预抓取关节角为中心；19-36-53 握持时关节 2 常贴 +0.8 上界、关节 3 贴 -0.6 下界），注释同步修改。
- `agents/rsl_rl_ppo_cfg.py`：只改 max_iterations 的注释。
- 迭代轮数 12001（命令行设置），从头训练；最后保存 model_12000。

## logs/rsl_rl/franka_inspire/2026-12-07_19-39-12
### 问题
2026-12-07_09-50-30（model_12000；视频 `videos/play/model_12000.mp4`）：HOT3D 成功率 29.7%（240 个环境 × 3 回合，seed 1，Play 插值靠近；19-36-53 为 10.6%）；直接从预抓取位姿开始（与训练相同）31.2%。
- 训练曲线：`lifting_object` 第 6000~7000 轮打开后持续上升，第 12000 轮 3.0/15、`object_goal_tracking` 1.87/16、`object_goal_tracking_fine_grained` 0.11/5，仍在上升；`mean_noise_std` 第 2000 轮起在下限 0.2；每轮约 2.43 s。
- 逐物体成功率：glasses 82%、ceramic_mug 80%、computer_mouse 70%、lizard_figurine 50%、dumbbell 45%（质量上限后由 0% 提高）、wooden_spoons 13%、foam_roller 8%、frozen_vegetable_block 5%、frozen_waffles 3%；birdhouse、megaphone、wooden_bowl 0%。成功物体回合末离目标 < 5 cm 只有 13~32%。
- 0% 物体握住后抓握中心最多升高 0.5~2.9 cm；握持时关节贴 max_deviation 边界：birdhouse 关节 3 贴 -0.8 下界 56%、关节 1 贴上界 41%，wooden_bowl 关节 2 贴 +1.0 上界 44%、关节 3 贴下界 35%，megaphone 关节 3 贴下界 34%；frozen_vegetable_block 关节 2 贴上界 57%、wooden_spoons 关节 3 贴下界 62%、foam_roller 关节 2 贴上界 50%。wooden_bowl 关节 4 有 52% 贴软限位下限（预抓取解离软限位约 0.35 rad），关节 7 目标与实际角平均差 0.83 rad。
- 扁物体（frozen_vegetable_block、frozen_waffles 高约 2 cm，wooden_spoons 1.8 cm）：抬起前 52~68% 的步数最低指尖离桌面 < 3 mm，桌面惩罚每步只有 -0.07~-0.10（`good_finger_contact` +0.86~1.06），不是桌面惩罚阻止了抓取；frozen_waffles 按压惩罚每步 -0.53。
- 抬起后手心朝上：手掌法向竖直分量在握持、升高 10 cm 时为 -0.9 左右（朝下），回合末为 -0.29~+0.77，抬起 > 10 cm 的环境中 30% 手心朝上；回合末手腕关节 5、7 相对预抓取角平均偏离 2.47、2.10 rad，手指对物体的力只有 0.3~5 N，物体靠手掌托住；暂不处理。

### 修改内容（相对 2026-12-07_09-50-30）
- 删除机械臂动作的 `max_deviation`（原关节 1、3 ±0.8，关节 2、4 ±1.0，以本回合预抓取关节角为中心），7 个关节都只受关节软限位约束；防止机械臂“倒下”只靠 `arm_posture`（权重 -0.1，相对预抓取关节角的 L1）。
  - `mdp/actions.py`：`AccumulatedJointPositionAction` 删除 `max_deviation` 参数、`_max_dev` 与每次重置重算上下限的 `_update_bounds`，上下限固定为软限位；删除不再使用的 `string_utils` 导入。
  - `config/franka_inspire/joint_pos_env_cfg.py`：机械臂动作去掉 `max_deviation`，注释改写。
  - `lift_env_cfg.py`（`arm_posture` 注释）、`mdp/events.py`（预抓取事件说明）：只改注释。
- 新增抬起后姿态保持奖励 `lifted_arm_posture`（替代 max_deviation 防止“倒下”，并间接约束抬起后手心朝上）：
  - `mdp/rewards.py` 新函数 `lifted_arm_posture`：物体升高 >= `min_lift` 时，机械臂各关节 exp(-(Δq_j / std_j)²) 取平均（Δq 为相对本回合预抓取关节角 `default_joint_pos`），范围 0~1；未抬起时为 0（正奖励，不会让抬起变得不划算）。
  - `lift_env_cfg.py`：奖励项 `lifted_arm_posture`，`min_lift` 0.02，关节 1~7，std 关节 1~4 为 0.5 rad、手腕 5~7 为 0.8 rad；权重初始 0，课程 `lifted_arm_posture` 在第 6000~7000 轮（144000~168000 步）与抬起奖励同步线性升到 3（小于 `lifting_object` 的 15）。
  - `arm_posture` 注释、`joint_pos_env_cfg.py` 机械臂动作注释同步说明。
  - 验证（Play，24 个环境）：未抬起时为 0；物体抬高 5 cm、关节在预抓取附近时 0.998~1.000；再把关节 5 偏 +2.0 rad 为 0.857（理论值 (6 + exp(-(2/0.8)²)) / 7 = 0.857）；训练 2 轮正常，奖励表中有该项，初始权重 0。
- computer_mouse 的坐标系改在模型文件中：
  - `assets/objects/hot3d/computer_mouse.usd` 重新生成：根 prim 上的 `xformOp:rotateXYZ (90, 0, 0)` 烘焙进网格（顶点、法线乘以该旋转，重新计算 extent），根 prim 旋转改为 (0, 0, 0)，材质、物理属性、纹理路径不变；新旧文件世界包围盒一致（7.0 × 11.0 × 4.2 cm，长轴水平放平）。原文件已移到回收站。五个数据集中只有该物体的根 prim 带旋转。
  - 删除转换朝向的代码：`mdp/events.py` 的 `set_object_rest_pose` 改为 `set_object_rest_height`（只按碰撞包围盒最小 z 设默认高度，不再读取 rotateXYZ、不再设默认朝向），删除 `reset_root_state_uniform_world_yaw`；`lift_env_cfg.py` 的 `reset_object_position` 改回 Isaac Lab 的 `mdp.reset_root_state_uniform`（参数不变，默认朝向为单位四元数时随机 yaw 即绕世界竖直轴转）；`mdp/observations.py` 的 `object_lift_height` 初始中心高改为 默认原点高 + 中心偏移的 z；`joint_pos_env_cfg.py` 事件注册与注释同步修改。
  - 验证（训练配置，48 个环境，零动作）：默认朝向全为单位四元数；computer_mouse 物体坐标系尺寸 7.0 × 11.0 × 4.2 cm、默认高 2.09 cm，100 步后倾角 0.6°、升高 -0.37 cm；各物体两次重置 yaw 不同、重置后倾角 0°，100 步后升高 -0.31~-0.54 cm（glasses -1.46 cm，与改动前相同）；预抓取 IK 收敛 96/96，computer_mouse 抓握中心到物体中心 25.2 cm、手掌对准 cos 1.000；训练 2 轮正常。
- 验证（删除 max_deviation）：训练 2 轮正常（48 个环境）；Play（24 个环境）机械臂上下限等于软限位，插值靠近后关节角离预抓取 ≤ 0.045 rad；对关节 2 持续给 +1、关节 3 给 -1 动作 100 步，目标角偏离预抓取解达到 ±2.0 rad（原上限 ±1.0 / ±0.8），2/24 个环境关节 2 停在软限位上限。
- 迭代轮数 12001（命令行设置），从头训练；最后保存 model_12000。

## logs/rsl_rl/franka_inspire/2026-12-09_14-54-30
### 问题
2026-12-07_19-39-12（model_12000；视频 `videos/play/model_12000.mp4`）：HOT3D 成功率 33.3%（Play 插值靠近，240 个环境 × 3 回合，seed 1、2 共 1440 次，95% 置信区间 30.9~35.7%；2026-12-07_09-50-30 为 29.7%），训练配置直接从预抓取位姿开始（seed 1）36.1%；逐物体见 `笔记/成功率测试.md`。
- 训练曲线：第 12000 轮 `lifting_object` 3.6/15、`object_goal_tracking` 2.65/16，均为三次 HOT3D 训练中最高。
- 逐物体成功率：ceramic_mug 93%、glasses 83%、computer_mouse 73%、lizard_figurine 69%、dumbbell 62%；wooden_spoons 9%、wooden_bowl 6%、frozen_vegetable_block 3%、foam_roller、frozen_waffles 1%；birdhouse、megaphone 0%。
- 抬起 > 10 cm 的环境回合末手掌法向竖直分量均 < 0（手心不朝上，`lifted_arm_posture` 有效），手指对物体的力只有 0.4~2.8 N。
- 预抓取目标中心用碰撞包围盒中心；教师用从视点向物体打射线得到的 200 个可见点的均值。改为从物体正上方 20 cm 向 200 个表面点打射线的可见点中心。
- 预抓取接近方向有正上方 0° 和从机器人一侧斜上方 45° 两种（`reset_robot_to_pregrasp` 默认 `approach_tilts_deg=(0, 45)`），改为只从正上方接近。
- 抓取奖励有距离门控和接触门控，且经过核函数，与教师不同：`hand_surface_reaching` 为 6 个指尖 / 拇指指腹到物体表面距离经 tanh(d / 0.03) 后加权平均，抓握中心离物体中心 < 8 cm 才给分（权重 2）；`good_finger_contact` 为拇指与另一根手指同时接触时为 1 的二值门控（权重 2）；`finger_horizontal_force` 按手指汇总、乘对向系数并乘 `good_finger_contact`（权重 2）。教师 affordance_reward、affordance_contact_reward、affordance_impulse_reward 都是逐连杆线性加权、不门控。改为与教师一致。
- 抬起奖励第 6000 轮才打开时太晚：按教师形式改完接近、接触奖励后的中间试训，噪声第 2000 轮已锁在下限 0.2，策略只用拇指加一根手指碰物体（第 5250 轮同时接触平均 1.81 根，小指、中指基本张开），之后难以再改抓法。改为抬起奖励与抓取奖励从第 1 轮同时开始。
- 线性接触奖励鼓励只用拇指戳物体：拇指远节权重占 12/32，多接触一根四指只加 1/32~3/32；该奖励（未乘权重）在戳物体的中间试训中为 0.43，在 2026-12-07_19-39-12 成功抬起时只有 0.35。改为以逐指对向夹持为主。
- 推翻、斜立刷部分抬起分（`test_tip_lift.py`，2026-12-07_19-39-12 model_12000，96 个环境，seed 1、2）：中心升高 > 5 mm 而最低点 ≤ 5 mm 的斜立步占 21~25%，每步得部分抬起分 0.14~0.15（未乘权重 15）；失败回合每回合抬起分 17~19，约 2/3 来自斜立；wooden_bowl 91% 的步斜立（回合末中心升高 6.5 cm、最低点 0），frozen_waffles、frozen_vegetable_block、foam_roller、megaphone、wooden_spoons 的抬起分 45~98% 来自斜立。比较：物体离桌后才给抬起分（方案 1）与部分分改用最低点升高（方案 2）都使失败回合降到 5~7、成功回合不变（169→169），两者差别很小，方案 2 连续、不需要离桌阈值；有效抓取门控：逐指对向 > 0.05 在成功抬起步打开 98~99%、斜立步 69%，拇指 + 另一根手指 > 1 N 在成功抬起步 84~85%（computer_mouse 50~62%）、斜立步 83~84%，方案 2 之后不再需要。

### 修改内容（相对 2026-12-07_19-39-12）
- 预抓取目标中心改为可见点中心：
  - `mdp/observations.py`：新增 `object_visible_center`（视点在包围盒中心正上方 `view_height` = 0.20 m，向 `num_points` = 200 个表面采样点打射线，取与网格的第一个交点，交点均值为可见点中心，物体坐标系；没有交点时用包围盒中心；每种物体只算一次并缓存）；网格合并拆成 `_object_trimesh`，`_sample_surface_points` 改为接收网格。
  - `mdp/events.py`：`reset_robot_to_pregrasp` 的目标中心由包围盒中心改为 `object_visible_center`；宽度打分仍用完整表面点。`config/franka_inspire/joint_pos_env_cfg.py` 只改注释。
  - 可见点中心相对包围盒中心（物体坐标系 z）：扁物体 +0.4~1.0 cm，ceramic_mug +0.9、dumbbell +1.9、lizard_figurine +3.3、birdhouse +9.1、megaphone +13.8 cm（高物体的目标中心移到顶部附近）；水平偏移 ≤ 0.8 cm。
- 接近方向：`mdp/events.py` 的 `approach_tilts_deg` 默认值由 `(0.0, 45.0)` 改为 `(0.0,)`，只从正上方接近。
- 删除接近、接触奖励的距离门控和接触门控，改为与教师相同的线性形式：
  - `mdp/rewards.py`：`hand_object_surface_distance` 改为 Σ weights × 各连杆到物体表面最近点距离（不经 tanh、不门控，配合负权重）；新增 `finger_link_contact_reward`（Σ w_g × [指节 g 接触力矢量和 > 1 N] / Σ w）；删除 `good_finger_contact`、`_finger_object_contact`、`_ee_object_distance`（距离门控）及不再使用的 `finger_contact_state` 导入。
  - `lift_env_cfg.py`：新增常量 `HAND_LINK_WEIGHTS`（手部 18 个连杆，手掌 0、指尖 ×4、拇指指尖再 ×2，归一化后 ×17）、`FINGER_LINK_GROUPS`（11 个指节：刚体 + 固定的橡胶垫、指腹、指尖）、`FINGER_LINK_WEIGHTS`（拇指 2、2、12，四指近节 1、远节 3）；`hand_surface_reaching` 权重 2.0 → -0.5（18 个连杆，`HAND_LINK_WEIGHTS`）；`good_finger_contact` 改用 `finger_link_contact_reward`，权重 2.0 → 0.5（只作早期接近的辅助）。
  - `reaching_object`（tanh 核，不门控）、`hand_table_proximity`、`object_motion`、`arm_contact_penalty` 等其余奖励不变。
- 对向夹持改为逐指：`finger_horizontal_force`（权重 2.0，按手指汇总、乘接触门控）替换为 `finger_opposition`（`finger_pair_opposition`，权重 3.0）。
  - `mdp/rewards.py`：新增 `finger_pair_opposition`（Σ w_i × max(0, -cos(拇指水平力, 手指 i 水平力)) × min(G_拇指, G_i)，G = clip((|F_xy| - 0.3 N) / 0.7 N, 0, 1)；手指 f 的力为名称以 rh_<f>_ 开头的所有连杆接触力（法向 + 摩擦）之和；默认 `weights=(0.4, 0.3, 0.2, 0.1)`、`min_force=0.3`、`full_force=1.0`）；删除 `finger_horizontal_force`。
  - 力阈值取 0.3 / 1.0 N 的依据（2026-12-07_19-39-12 model_12000，成功抬起步 / 失败回合后半段得分）：0.3/1.0 N 为 0.31 / 0.16，1/3 N 为 0.09 / 0.09，更高时成功反而低于失败。成功抬起时拇指与食指、中指、无名指都 > 1 N 时 99% 夹角 > 90°，对向方向判断有效。
- 抬起奖励从第 1 轮生效（`lift_env_cfg.py`）：`lifting_object`、`object_goal_tracking`、`object_goal_tracking_fine_grained`、`lifted_arm_posture` 的权重由 0 直接改为 15、16、5、3；删除 `CurriculumCfg` 中这 4 项课程（原第 6000~7000 轮由 0 线性升到上述值），课程只剩 `action_rate`、`joint_vel`（第 2000~4000 轮）。
- 抬起部分分改用最低点升高（推翻、斜立不再得分）：
  - `mdp/observations.py`：新增 `object_lowest_point_lift`（256 个表面采样点中最低点相对初始最低点的升高量；初始最低点 = 默认原点高 + 采样点在物体坐标系中的最小 z）。
  - `mdp/rewards.py`：`object_lift` 中心升高 ≥ `min_lift` 仍给 1；否则由 `partial_ratio` × clip(中心升高 / `min_lift`) 改为 `partial_ratio` × clip(最低点升高 / `min_lift`)。`lift_env_cfg.py` 只改注释，参数不变（`min_lift` 0.10、`partial_ratio` 0.4）。
  - 验证（`check_lowest_lift.py`，2026-12-07_19-39-12 model_12000，96 个环境）：静止时 12 种物体最低点升高均为 -2.9 mm（与中心升高相同，接触下沉，截断为 0）；斜立步部分分 0.141 → 0.001；每回合抬起分成功回合 166.7 → 165.9、失败回合 17.0 → 5.1；奖励管理器中权重 15；训练 2 轮正常。
- 验证：预抓取 IK 收敛 96/96，手掌接近方向全部竖直；零动作 60 步 `hand_surface_reaching` 每步 -2.18、无接触时接触奖励为 0；建环境后 4 项抬起权重为 15、16、5、3；`finger_pair_opposition` 与测试公式逐步一致（最大差 0）；训练 2 轮正常。

## logs/rsl_rl/franka_inspire/2026-12-10_23-28-51
### 问题
2026-12-09_14-54-30（model_12000；视频 `videos/play/model_12000.mp4`）：HOT3D 成功率 31.1%（Play，240 个环境 × 3 回合，seed 1、2 共 1440 次，95% 置信区间 28.8~33.5%），与 2026-12-07_19-39-12 的 33.3% 没有明显差别；中途升高 > 10 cm 38.1%。
- 逐物体：wooden_bowl 85.0%、glasses 70.0%、ceramic_mug 68.3%、dumbbell 67.5%、computer_mouse 65.8%、lizard_figurine 15.0%、foam_roller 1.7%，其余 5 种 0%。
- 扁物体只悬停不碰：后半回合有接触的步 wooden_spoons 6%、frozen_vegetable_block 14%、frozen_waffles 20%；悬停可得 `reaching_object` 大部分分数（frozen_vegetable_block 0.86/1）。
- `lifted_arm_posture` 仍按中心升高 ≥ 2 cm 给分，24% 来自斜立的步（birdhouse 每步 1.40）。
- `finger_opposition` 训练末期约为满分的 10%；glasses 离桌后 58% 的步为 0。动作噪声第 1000 轮左右降到下限 0.2。

### 修改内容（相对 2026-12-09_14-54-30）
- 数据集由 HOT3D 换成 HANDAL（12 个工具）：`config/franka_inspire/joint_pos_env_cfg.py` 的 `OBJECT_DATASET` 由 `"hot3d"` 改为 `"handal"`。
  - 验证（96 个环境）：12 种物体均正常加载，质量 50~250 g，厚 1.1~6.2 cm；预抓取到位 95/96；零动作 100 步物体稳定（水平位移 ≤ 3 mm），ladle 落稳时转 7.4°、中心下降 2.2 cm。
- 扁物体只悬停不碰：`good_finger_contact` 权重 0.5 → 1.5，`FINGER_LINK_WEIGHTS` 拇指远节 12 → 3（`lift_env_cfg.py`）。
- 其他奖励权重（`lift_env_cfg.py`）：
  - `finger_opposition` 3 → 1：它只看水平力、不要求抬起，权重 3 的中间试训停在桌上夹物体，成功率 0.07%。
  - 适配 HANDAL 的低物体、长工具：`object_motion` −1 → −0.7，`hand_table_proximity` −0.2 → −0.1，`finger_press_penalty` −2 → −1。
- `lifting_object`：部分分由只看最低点改为中心、最低点各占一半；满分要求中心升高 ≥ 10 cm 且最低点离桌 ≥ 3 cm（`mdp/rewards.py` 的 `object_lift`）。
- 推翻、斜立或一头着地刷分：`lifted_arm_posture` 的 `min_lift` 2 cm → 10 cm（与成功标准相同）；`object_goal_tracking`、`object_goal_tracking_fine_grained`、`lifted_arm_posture` 与 `lifting_object` 满分条件共用 `object_is_lifted`（最低点离桌 ≥ 3 cm）。长工具一头着地翘起约 46° 时，12 种中有 7 种中心超过 10 cm，原来照样给分。
- 高度基准从物体落稳后的高度算起：每回合第 10 步记录（`mdp/observations.py` 的 `object_rest_heights`）。原来从下沉前算起，重置后中心会下降 0.2~2.2 cm（ladle 最多）；物体第 8 步前停稳，手最早第 21 步碰到物体。
- 动作噪声过早降到下限：`entropy_coef` 0 → 0.002（`rsl_rl_ppo_cfg.py`）；`MinStdActorCritic` 改为限制标准差参数本身，到下限后梯度不断（`min_std_actor_critic.py`）。
- 训练轮数 20001（命令行设置）。
- 验证：第 10 步起升高量为 0；整体抬 2 / 5 / 11 cm 得 0.08 / 0.2 / 1；一头着地翘 0.8 rad 时抬起分最多 0.2（满分 1），跟踪、姿态分为 0；试训 30 轮正常。

## logs/rsl_rl/franka_inspire/2026-12-11_17-18-52
### 问题
2026-12-10_23-28-51（model_20000；视频 `videos/play/model_20000.mp4`）：HANDAL 成功率 67.4%（Play，240 个环境 × 3 回合，seed 1、2 共 1440 次）；2026-12-09_14-54-30 不训练直接测 HANDAL 为 4.6%（480 次）。再要求回合末最低点离桌 > 3 cm 为 66.2%。
- 后 8000 轮没有明显提升：model_12000 为 69.6%（480 次）。
- 抓起后掉落，占 16.2%：233 次中 100 次已握住 75 步以上。第 229 步仍握住时，除拇指外只有 0~1 根手指接触（> 1 N）的后来丢失 21%，2 根以上 4.7%（未排除物体不同的影响）。
- 始终没抬起，占 16.4%，其中 85% 是 spoon_2（成功率 1.7%）和 spoon（20.8%）。
- 动作噪声过大：标准差从第 3000 轮起手部到上限 1.0，末期机械臂 0.73~1.0；策略均值也大多超出 ±1（手指 79~96% 的步数），手指接近“全速开 / 全速合”。是否影响成功率未验证。
- `object_dropping` 提前终止 3.1%。

### 修改内容（相对 2026-12-10_23-28-51）
- 数据集由 HANDAL 换成 VOMP（13 个物体）：`config/franka_inspire/joint_pos_env_cfg.py` 的 `OBJECT_DATASET` 由 `"handal"` 改为 `"vomp"`。
  - 验证：13 种物体均正常加载，质量 33~250 g；预抓取 IK 全部收敛；零动作 100 步物体稳定（水平位移 ≤ 2 mm）；2048 个环境试训 8 轮正常。
  - 2026-12-10_23-28-51 的模型不训练直接测 VOMP 约 29%（260 次）；gardenplanter_large（45×45×48 cm）、seahorn_vase（34×34×37 cm）、utilitybucket_a01（34×33×26 cm）、spatula_18、spatula_05 均为 0%。
- PhysX 报错 `totalAggregatePairsCapacity` 不足（VOMP 大物体多，上限 16384，第 24 轮起每轮超出，会漏算部分碰撞）：`lift_env_cfg.py` 删除 `gpu_total_aggregate_pairs_capacity = 16 * 1024`，用 Isaac Lab 默认值 2097152。
  - 验证：2048 个环境试训 190 轮没有报错，显存约 3.3 GB。
- 训练轮数 12001（配置默认值，不再用命令行设置）。

## （下一次训练，run 名称待填）
### 问题
2026-12-11_17-18-52（model_12000；视频 `videos/play/model_12000.mp4`，特写 `model_12000_pumpkinsmall`、`_spatula_03`、`_spoon_big`、`_seahorn_vase`、`_blackandbrassbowl_large`）：VOMP 成功率 19.0%（Play，260 个环境 × 3 回合，seed 1 共 780 次），再要求最低点离桌 > 3 cm 也是 19.0%；比 2026-12-10_23-28-51 的模型不训练直接测 VOMP 还低。
- 逐物体：blackandbrassbowl_large 76.7%、serving_bowl 70.0%、bin_a01 58.3%、utilitybucket_a01 40.0%、gardenplanter_large 1.7%，其余 8 种 0%。pumpkinsmall、pumpkinlarge 在 2026-12-10_23-28-51 的模型上为 100%、90%，这次为 0%。
- 训练中一直没学会小物体、扁物体：model_2000 13.1%、model_6000 20.4%（各 260 次），南瓜、勺、叉、锅铲在三个 checkpoint 中都接近 0%。
- 只学会钩住边缘翻起：碗、桶靠手指钩住边缘竖着拎起。小物体、扁物体上第 129 步手掌到物体中心 13~15 cm（2026-12-10_23-28-51 在 HANDAL 上成功时约 11 cm），手指接触率 0~10%；视频中手压在南瓜顶上，锅铲柄从手指间穿过，手指没有合拢。
- 动作噪声：第 4000 轮起 13 维标准差全部到上限 1.0，包括机械臂。
- gardenplanter_large、seahorn_vase 手只能按在口沿上，把物体推倒。
