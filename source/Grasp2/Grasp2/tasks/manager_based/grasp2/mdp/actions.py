# 累加式关节位置动作（仿照 RobustDexGrasp 教师策略）：每步把小增量加到上一步的关节目标角上。
# 与 Isaac Lab 的 RelativeJointPositionAction（目标角 = 当前角 + 增量）不同：手指接触物体后当前角停住，
# 目标角仍能继续往里收，PD 控制器的握力可以随时间增大，不受“刚度 × 单步增量”的限制。

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.utils import configclass


class AccumulatedJointPositionAction(JointAction):
    """关节位置控制：目标角 = clamp(上一步目标角 + scale * action, 下限, 上限)，每回合重置为 default_joint_pos。

    上下限 = 关节软限位。

    process_actions 每个控制步调用一次（累加在这里做）；apply_actions 每个物理子步调用（只下发目标角，不再累加）。
    """

    cfg: AccumulatedJointPositionActionCfg

    def __init__(self, cfg: AccumulatedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._offset = 0.0  # 增量不加偏移
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids]
        self._lower, self._upper = limits[..., 0].clone(), limits[..., 1].clone()
        self._target = self._asset.data.default_joint_pos[:, self._joint_ids].clone()
        # play 插值靠近：本回合已走的步数、起点关节角
        self._step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._start = self._target.clone()

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)  # processed = clip(raw * scale)
        self._target = torch.clamp(self._target + self._processed_actions, self._lower, self._upper)
        n = self.cfg.approach_steps
        if n > 0:
            # 插值靠近阶段：忽略策略动作，目标角由重置时的关节角线性插值到 default_joint_pos
            self._step += 1
            approach = self._step <= n
            if approach.any():
                # 前 3/4 步线性插值，后 1/4 步保持在 default_joint_pos，等实际关节角跟上后再交给策略
                w = (self._step[approach].float() / (0.75 * n)).clamp(max=1.0)[:, None]
                goal = self._asset.data.default_joint_pos[approach][:, self._joint_ids]
                self._target[approach] = self._start[approach] + w * (goal - self._start[approach])

    def apply_actions(self):
        self._asset.set_joint_position_target(self._target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        if self.cfg.approach_steps > 0:
            # 从仿真中当前（重置后）的关节角出发插值
            self._start[env_ids] = self._asset.data.joint_pos[env_ids][:, self._joint_ids]
            self._target[env_ids] = self._start[env_ids]
            self._step[env_ids] = 0
        else:
            self._target[env_ids] = self._asset.data.default_joint_pos[env_ids][:, self._joint_ids]


@configclass
class AccumulatedJointPositionActionCfg(JointActionCfg):
    """累加式关节位置动作配置：增量 = clip(scale * action)。

    Isaac Lab 的 clip 作用在乘以 scale 之后（单位 rad），设为 (-scale, scale) 即每个控制步最多改变 scale rad。
    """

    class_type: type = AccumulatedJointPositionAction

    approach_steps: int = 0
    """插值靠近步数（只用于 play）：回合前 approach_steps 步忽略策略动作，目标角在前 3/4 步由重置时仿真中的关节角
    线性插值到 default_joint_pos，后 1/4 步保持不动。配合预抓取重置事件的 start_from_nominal=True：机械臂从初始位姿走到预抓取位姿后再交给策略。0 为不插值。"""
