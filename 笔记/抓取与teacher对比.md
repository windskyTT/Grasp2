# 抓取任务与 RobustDexGrasp teacher 对比

- 本项目：`Isaac-Grasp2-Cube-Franka-Inspire-v0`，代码在 `source/Grasp2/Grasp2/tasks/manager_based/grasp2`（下称 `$T`）。
- 对应代码版本：2026-12-07_19-39-12 训练时的代码，加上 `笔记/logs日志.md` 待填条目中的修改（预抓取目标中心改为正上方 20 cm 的可见点中心、只从正上方接近、`hand_surface_reaching` / `good_finger_contact` / `finger_horizontal_force` 改为与 teacher 相同的线性形式并删除接触门控和距离门控；抬起相关 4 项奖励与抓取奖励从第 1 轮同时开始；水平力奖励换成逐指对向夹持 `finger_opposition`（权重 1），`good_finger_contact` 权重保持 1.5、拇指远节权重 12 降到 3；`lifted_arm_posture` 门槛 2 cm 改为 10 cm；部分抬起分改为中心、最低点各占一半，满分、目标跟踪、抬起后姿态都要求最低点离桌 3 cm，升高量从落稳后算起；`object_motion`、`hand_table_proximity`、`finger_press_penalty` 权重下调；数据集换成 HANDAL；熵系数 0 改为 0.002）。
- teacher：`RobustDexGrasp/raisimGymTorch/raisimGymTorch/env/envs/allegro_teacher`（`Environment.hpp`、`train.py`、`cfgs/cfg_reg.yaml`，以及 `env/RaisimGymVecEnvOther.py`、`helper/initial_pose_final.py`、`env/hardware/`）。
- 结论列：**相同** = 做法一致；**近似** = 思路相同、细节不同；**不同** = 做法不同；**仅本项目** / **仅 teacher** = 对方没有。

## 1. 机器人、仿真与物体

| 项目 | 本项目（函数 / 配置） | teacher | 结论 |
|---|---|---|---|
| 机械臂 | Franka Panda 7 关节（`FRANKA_INSPIRE_HIGH_PD_CFG`，`joint_pos_env_cfg.py`） | UR5 6 关节（`hardware.sim_model: ur5_allegro`） | 不同 |
| 灵巧手 | Inspire RH56DFX：6 个主动关节 + 6 个 mimic 关节（PhysX Mimic，USD 中 naturalFrequency 25、dampingRatio 0.005，属软约束） | Allegro：16 个关节全部有驱动，没有 mimic | 不同 |
| 手部安装 | DemoGrasp 式 L 形转接件（`franka_inspire_dg.usd`） | UR5 法兰直接装 Allegro | 不同 |
| 机械臂 PD | 400 / 80（`ARM_STIFFNESS, ARM_DAMPING`，覆盖了 `frank_inspire.py` 的 16000 / 600） | Kp ≈ 15800~16200，Kd ≈ 280~580（`UR5Identification_id5hz.txt`） | 不同（`frank_inspire.py` 原值与 teacher 相近） |
| 手部 PD | 20 / 1（`HAND_STIFFNESS, HAND_DAMPING`，覆盖了原值 600 / 20） | 600 / 20（`Allegrotemp.txt`） | 不同（`frank_inspire.py` 原值与 teacher 相同） |
| 手部力矩上限 | 10 N·m（`HAND_EFFORT_LIMIT`） | 未单独设置（用 URDF） | 不同 |
| PD 增益随机化 | 无 | 代码支持 `randomize_gains_*`，cfg 未开启（为 0） | 相同（都不随机） |
| 重力 | 机械臂关闭重力（`HIGH_PD_CFG.disable_gravity=True`） | 有重力，PD + 前馈 | 不同 |
| 物理步长 / 控制频率 | sim dt 0.01 s，decimation 2，控制 50 Hz（`LiftEnvCfg.__post_init__`） | simulation_dt 0.01 s，control_dt 0.2 s，控制 5 Hz | 不同 |
| 控制延迟 | 无 | 每步 50% 概率第一个子步仍用上一步目标（`step()` 中 `delay_flag`） | 仅 teacher |
| 回合长度 | 5 s = 250 控制步（含抬起阶段） | `grasp_steps` 70 控制步（只抓不抬；cfg 中 `max_time` 写的是 4.0 s，但训练循环按 70 步走）；评估再加 100 步抬起 | 不同 |
| 物体集 | HANDAL 12 个工具，环境 i 用第 i % 12 个（`object_datasets.py`、`MultiUsdFileCfg`） | `new_training_set`，每个物体 2 个环境（`repeat_per_obj=2`） | 近似 |
| 物体质量 | USD 自带，> 0.25 kg 的降到 0.25（`cap_object_mass`，startup） | URDF 质量，多数 0.25 kg | 近似 |
| 物体碰撞 | 按物体设凸包 / 凸分解块数（`set_object_collision_approximation`，prestartup） | RaiSim 网格碰撞 | 不同 |
| 物体放到桌面 | 最低点贴桌面（`set_object_rest_height`，startup） | `0.773 - lowest_point`（`get_lowest_point.py`） | 相同 |
| 摩擦 | USD 自带材质 | 物体-手指 0.8，物体-物体 0.8，桌面-物体 0.2（`setMaterialPairProp`） | 不同 |
| 物体 affordance 区 | 无，整个物体都算 | 物体分 `top`（可抓）和 `bottom`（不可抓）两部分，接触奖励只算 `top` | 仅 teacher |

## 2. 重置与预抓取（events）

| 项目 | 本项目 | teacher | 结论 |
|---|---|---|---|
| 场景重置 | `reset_scene_to_default`（Isaac Lab） | `reset()` / `reset_state()` | 相同 |
| 物体位置 | `reset_root_state_uniform`：默认点 (0.5, 0) 附近 x ±0.1、y ±0.25 均匀 | `train.py`：极坐标采样，角度 [-0.7π, -0.3π]、距离 0.45~0.75 m、\|x\| < 0.25；训练时一半用 Beta(0.5) 偏向边缘（`non_uniform_sampling`） | 近似（teacher 范围更大、偏向边缘） |
| 物体朝向 | 绕竖直轴 yaw 在 [-π, π] 均匀 | 绕竖直轴 yaw 在 [-π, π] 均匀 | 相同 |
| 预抓取函数 | `reset_robot_to_pregrasp`（`mdp/events.py`） | `train.py` 中的初始位姿计算 + `sample_rot_mats` | 近似 |
| 接近方向 | 只从正上方 0°（`approach_tilts_deg=(0,)`） | 从相机位置指向物体可见点中心（`top=False`，侧斜方向） | 不同 |
| 预抓取距离 | 抓握中心离物体中心 0.25 m（`PREGRASP_DISTANCE`） | 手心中心离可见点中心 0.25 m | 相同 |
| 目标中心 | 可见点均值：从包围盒中心正上方 0.20 m 向 200 个表面点打射线取第一个交点（`object_visible_center`） | 相机可见点的均值（从相机向 200 个点打射线） | 近似（方法相同，视点不同） |
| 绕接近轴的候选数 | 8（`num_rotations`） | 10（`sample_num`） | 近似 |
| 候选打分 | 5 × 沿对夹方向宽度 + 10 ×（宽度 > 0.08 m）+ 0.5 ×（1 − 手指方向与世界 +x 的余弦） | 宽度 < 0.18 m 时：5 × 宽度 + \|j5 − 1.57\| + 0.5(\|j5\| − 3.2)；都超过 0.18 m 时取宽度最小的 | 近似（宽度项相同，阈值和姿态项不同） |
| 宽度点云 | 物体表面 256 点 | 相机可见点 200 个 | 近似 |
| IK | URDF 关节链张量 DLS IK（`mdp/kinematics.SerialChain`），不收敛保持初始角 | UR5 解析 IK（`InverseKinematicsUR5.findClosestIK`） | 不同 |
| 碰撞检查 | 无 | 走一步后检查机械臂连杆接触，有接触则复制同物体另一环境的位姿 | 仅 teacher |
| 手指初始角 | 拇指侧摆 0.596，其余 0（全张开）（`HAND_INIT_JOINT_POS`） | 半弯曲手型 `init_finger_pose` | 不同 |
| play 时插值靠近 | `start_from_nominal` + `approach_steps=80` | 无（直接放到预抓取位姿） | 仅本项目 |

## 3. 动作（actions）

| 项目 | 本项目 | teacher | 结论 |
|---|---|---|---|
| 控制方式 | 关节位置 PD（`AccumulatedJointPositionAction`） | 关节位置 PD（`PD_PLUS_FEEDFORWARD_TORQUE`，前馈为 0） | 相同 |
| 目标角基准 | 上一步目标角：target = clamp(target + clip(scale·a), 软限位) | 当前实际关节角：target = q_current + std·a（`actionMean_r_ = gc_r_`） | 不同（本项目目标会累加，teacher 不累加） |
| 每步幅度 | 机械臂 scale 0.02、手 0.05，并截断到 ±scale | 机械臂 0.005、手指 0.015（`rot_action_std`、`finger_action_std`），不截断 | 不同 |
| 限位 | 关节软限位 | 关节限位（`cwiseMax/Min`） | 相同 |
| 手部动作维数 | 6（主动关节） | 16 | 不同 |
| 评估抬起 | 无，策略自己抬（训练中有抬起奖励） | `switch_root_guidance`：机械臂 80 步插值到固定抬起位姿，手由策略控制 | 不同 |

## 4. 观测（observations，actor 与 critic 相同）

| 本项目观测项（函数） | 维数 | teacher 对应项 | 维数 | 结论 |
|---|---|---|---|---|
| `joint_pos`（`joint_pos_rel_nominal`）：关节角 − 固定初始角，裁剪 ±5 | 19（7 臂 + 12 手，含 mimic） | `gc_r_`：关节绝对角 | 22 | 近似（本项目减了初始角） |
| `joint_target_error`（`joint_target_error`）：目标角 − 当前角，裁剪 ±2 | 13（受控关节） | `right_hand_torque` = pTarget − gc | 22 | 相同 |
| `finger_contact`（`finger_contact_state`）：> 1 N 为 1 | 5（每根手指） | `contacts_r_af`：冲量 > 0.01 为 1 | 13（每个接触连杆） | 近似（本项目按手指汇总、阈值不同） |
| `finger_contact_force`（`finger_contact_force_norm`）：法向 + 摩擦，截断 30 N × 0.1 | 5 | `impulses_r_af`：每个连杆冲量的模 | 13 | 近似 |
| `hand_link_height`（`link_height_above_table`）× 5 | 18 | `joint_height_w` | 17 | 相同（本项目多了缩放） |
| `arm_link_height`（`link_height_above_table`）× 2 | 6 | `arm_height_w` | 6 | 相同 |
| `grasp_center_position`（`grasp_center_position`）：相对环境原点 | 3 | `hand_center_w`：世界坐标 | 3 | 相同 |
| `hand_orientation`（`hand_orientation_6d`）：旋转矩阵前两列 | 6 | `euler_diff`（相对回合初始朝向）+ `wrist_euler_current`（世界欧拉角，去跳变） | 6 | 不同（表示方法不同） |
| `link_surface_vector`（`link_object_surface_vector`）：连杆 → 物体表面最近点，手掌坐标系 × 5 | 54（18 连杆） | `af_vec`：连杆 → affordance 点云最近点，按物体朝向旋转（`observe_vision_new`） | 51（17 连杆） | 近似（坐标系不同；teacher 只用可抓部分点云） |
| `target_object_relative`（`object_goal_relative_position`）× 5 | 3 | 无（teacher 训练不抬起，没有目标） | – | 仅本项目 |
| 合计 | 132 | 合计 | 153 | |
| 观测归一化 | 关闭 | 无 | 相同 |
| critic 额外特权信息 | 无（`obs_groups` 两者都是 policy） | 无（`ppo_r.update(actor_obs=obs_r, value_obs=obs_r)`） | 相同 |

## 5. 奖励（rewards）

### 5.1 两边都有的奖励

| 本项目奖励项（函数，权重） | teacher 奖励项（系数） | 主要差别 | 结论 |
|---|---|---|---|
| `hand_surface_reaching`（`hand_object_surface_distance`，−0.5）：Σ 手部 18 个连杆（手掌 + 拇指 5 + 四指各 3）到物体表面最近点距离 × 权重（手掌 0；指尖 ×4、拇指指尖再 ×2，按含手掌的总和归一化后 ×17）；线性、无门控 | `affordance_reward`（0.5）：−Σ 16 个连杆到 affordance 点云最近距离 × finger_weights（指尖 ×4、拇指 ×2，再归一化 ×16）；线性、无门控 | 连杆数 18 / 17；本项目用整个物体表面 256 点，教师只用 affordance 部分 | 相同 |
| `good_finger_contact`（`finger_link_contact_reward`，1.5）：Σ 每个指节（刚体 + 固定的橡胶垫、指腹、指尖，接触力矢量和 > 1 N）是否接触 × 权重 / Σ 权重；拇指 2、2、3，四指近节 1、远节 3，手掌与 rh_thumb_1 不计 | `affordance_contact_reward`（1.5）：Σ 每个连杆是否接触（冲量 > 0.01 N·s，即 1 N）× 权重 / 13（手掌权重 0，远节 ×3，拇指 ×2，拇指远节再 ×2） | Inspire 四指只有 2 节，少了中节；拇指远节本项目 3、teacher 12（防止只用拇指尖戳物体） | 近似 |
| `finger_opposition`（`finger_pair_opposition`，1.0）：Σ w_i × max(0, −cos(拇指水平力, 手指 i 水平力)) × min(G_拇指, G_i)，G = clip((\|F_xy\| − 0.3 N) / 0.7 N, 0, 1)；i = 食指、中指、无名指、小指，权重 0.4、0.3、0.2、0.1 | `affordance_impulse_reward`（1.0）：Σ 每个连杆水平冲量截断到 0.1（拇指末 3 段 0.2）× 权重 | teacher 只奖励各连杆水平力大小，不看方向；本项目要求四指分别与拇指对向，并按手指设优先级 | 不同 |
| `hand_table_proximity`（`hand_table_proximity`，−0.1）：5 个指尖离桌面 < 1 cm 时 −log(h / 1 cm)，h ≥ 2 mm，取平均 | `table_reward`（−0.03）：17 个连杆离桌面 < 2 cm 时 −log(50·h)，h ≥ 2 mm，× finger_weights 求和 | 连杆数、阈值不同 | 近似 |
| `object_motion`（`object_motion_before_lift`，−0.7）：物体升高 < 2 cm 时，水平线速度 / 0.5 + 角速度 / 5，各截断到 1 | `obj_vel_reward_`（−15）：\|v\|²；`obj_qvel_reward_`（−0.2）：\|ω\|²；无门控 | teacher 用平方、不截断、权重大得多 | 近似 |
| `finger_press_penalty`（`finger_press_object_on_table`，−1.0）：物体升高 < 2 cm 时手指向下合力超过 1 N 的部分 / 10 N | `push_reward`（系数 0，已关闭）：每个连杆竖直冲量超过阈值的部分 | teacher 实际未使用 | 本项目有，teacher 关闭 |
| `arm_contact_penalty`（`undesired_contacts`，−2.0）：panda_link1~7 中接触 > 1 N 的个数（含与任何物体的接触） | `arm_contact_reward`（−0.1）：6 个连杆与桌面 / 物体接触的 0/1 向量取模；`arm_impulse_reward`（−0.1）：冲量取模；`arm_collision_reward`（−1.0）：upper_arm、forearm、wrist_1、wrist_2 的任何接触个数 | teacher 分 3 项 | 近似 |
| `joint_vel`（`joint_vel_l2_clamped`，−1e-4 → −1e-2 课程）：机械臂速度截断 ±3 后平方和 | `arm_joint_vel_reward_`（−1.0）：机械臂速度平方和，\|v\| > 0.5 的乘 4 | 权重差两个数量级；teacher 超速加重 | 近似 |

### 5.2 只有本项目有的奖励

| 本项目奖励项（函数，权重） | 说明 |
|---|---|
| `reaching_object`（`object_ee_distance`，1.0） | 抓握中心到物体中心距离，1 − tanh(d / 0.1) |
| `lifting_object`（`object_lift`，15） | 中心、最低点各升高 0~10 cm 给 0~0.2，中心升高 ≥ 10 cm 且最低点离桌 ≥ 3 cm 给 1；升高量从物体落稳后的高度算起；teacher 训练不抬起 |
| `object_goal_tracking`（`object_goal_distance`，16） | 抬起（中心升高 ≥ 10 cm 且最低点离桌 ≥ 3 cm）时 1 − tanh(d / 0.3) |
| `object_goal_tracking_fine_grained`（`object_goal_distance`，5） | 同上，std 0.05 |
| `lifted_arm_posture`（`lifted_arm_posture`，3） | 抬起（同上）时机械臂关节靠近预抓取角 |
| `action_rate`（`action_rate_l2_clamped`，−1e-4 → −1e-2 课程） | 动作变化率平方和，截断 1000 |
| `arm_posture`（`joint_deviation_l1`，−0.1） | 机械臂关节偏离预抓取角的 L1 |
| `hand_joint_vel`（`joint_vel_l2_clamped`，−1e-4） | 手部主动关节速度截断 ±10 后平方和 |

### 5.3 只有 teacher 有的奖励

| teacher 奖励项（系数） | 说明 |
|---|---|
| `table_contact_reward`（−1.0） | 手部连杆与桌面接触（按权重求和 / 13） |
| `table_impulse_reward`（−0.5） | 手部连杆与桌面接触冲量（截断） |
| `arm_height_reward`（−0.05） | 4 个机械臂连杆离桌面 < 2 cm 的对数惩罚 |
| `wrist_vel_reward_`（−1.0） | 手腕线速度平方（手腕坐标系），> 0.25 m/s 时 ×10 |
| `wrist_qvel_reward_`（−0.1） | 手腕角速度平方 |
| `obj_displacement_reward`（−5.0） | 物体离初始位置的距离 |
| 奖励下限 −2.0（`reward_clip`） | `train.py` 写了 `reward_r.clip(min=-2.0)`，但返回值没有赋回，实际不生效 |

### 5.4 门控对比

| 门控 | 本项目 | teacher |
|---|---|---|
| 接触门控 | 无（已删除） | 无 |
| 距离门控 | 无（已删除） | 无 |
| 抬起阶段门控 | `finger_press_penalty`、`object_motion`：升高 < 2 cm；`object_goal_tracking*`、`lifted_arm_posture`：中心升高 ≥ 10 cm 且最低点离桌 ≥ 3 cm | 无（训练中没有抬起阶段） |

## 6. 终止条件（terminations）

| 本项目（函数） | teacher | 结论 |
|---|---|---|
| `time_out`（5 s） | 固定 `grasp_steps` 70 步 | 近似 |
| `object_dropping`（`root_height_below_minimum`，物体低于 −0.05 m） | 无 | 仅本项目 |
| `object_out_of_bounds`（`object_out_of_bounds`，物体离环境原点 > 2 m） | 无 | 仅本项目 |
| 无 | 任一手部连杆低于桌面（`joint_height_w < 0`）：终止并给 −10 | 仅 teacher |
| 无 | 观测出现 NaN 时终止 | 仅 teacher |

## 7. 课程（curriculum）

| 本项目（`linear_reward_weight`） | teacher | 结论 |
|---|---|---|
| `action_rate`、`joint_vel`：第 2000~4000 轮由 −1e-4 线性变到 −1e-2 | 无课程，权重固定 | 仅本项目 |
| 无：`lifting_object` 15、`object_goal_tracking` 16、`object_goal_tracking_fine_grained` 5、`lifted_arm_posture` 3 与抓取奖励从第 1 轮同时开始（不再分两阶段） | 训练全程只抓不抬 | 不同（teacher 没有抬起奖励） |

## 8. 成功判定与评估

| 项目 | 本项目 | teacher | 结论 |
|---|---|---|---|
| 成功标准 | 回合末物体中心升高 > 10 cm（从落稳后的高度算起） | 回合末物体升高 > 0.1 m（`global_state[:, 107] - obj_pose_reset[:, 2] > 0.1`） | 相同 |
| 抬起方式 | 策略自己抬（训练中有抬起奖励） | 脚本控制机械臂抬起 100 步，手由策略控制 | 不同 |

## 9. PPO 与网络（`agents/rsl_rl_ppo_cfg.py`、`min_std_actor_critic.py` 对 `train.py`、`algo/ppo/ppo.py`）

| 参数 | 本项目 | teacher | 结论 |
|---|---|---|---|
| actor / critic 网络 | [512, 256, 128]，ELU | [128, 128]，LeakyReLU | 不同 |
| 初始动作标准差 | 0.5 | 1.0 | 不同 |
| 标准差下限 | 0.2（`MinStdActorCritic`） | 0.2（`enforce_minimum_std`） | 相同 |
| 标准差上限 | 1.0 | 无 | 仅本项目 |
| 熵系数 | 0.002（为 0 时噪声过早降到下限） | 0 | 不同 |
| 学习率 | 1e-4，adaptive，desired_kl 0.01 | 5e-4，adaptive，desired_kl 0.01 | 学习率不同 |
| clip_param | 0.2 | 0.2 | 相同 |
| value_loss_coef | 1.0 | 0.5 | 不同 |
| max_grad_norm | 1.0 | 0.5 | 不同 |
| learning epochs / mini batches | 5 / 4 | 4 / 4 | 近似 |
| gamma / lam | 0.98 / 0.95 | 0.996 / 0.95 | gamma 不同 |
| 每次迭代采样步数 | 24 步 / 环境 | 70 步 / 环境（一整个回合） | 不同 |
| 梯度爆炸处理 | 无 | 每次 optimizer.step() 后检查 actor 各层 weight 是否有 NaN，有则停止本轮更新；`train.py` 重新加载最近一次保存的检查点（actor、标准差、critic、优化器，每 500 轮保存一次） | 仅 teacher |
