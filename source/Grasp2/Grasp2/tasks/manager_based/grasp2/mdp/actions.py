# 累加式关节位置动作（仿照 RobustDexGrasp 教师策略）：每步把小增量加到上一步的关节目标角上。
# 与 Isaac Lab 的 RelativeJointPositionAction（目标角 = 当前角 + 增量）不同：手指接触物体后当前角停住，
# 目标角仍能继续往里收，PD 控制器的握力可以随时间增大，不受“刚度 × 单步增量”的限制。

from __future__ import annotations

from collections.abc import Sequence

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.utils import configclass
from isaaclab.utils import string as string_utils


class AccumulatedJointPositionAction(JointAction):
    """关节位置控制：目标角 = clamp(上一步目标角 + scale * action, 下限, 上限)，每回合重置为初始关节角。

    上下限 = 关节软限位；若设置了 cfg.max_deviation，再与 初始角 ± max_deviation 取交集。

    process_actions 每个控制步调用一次（累加在这里做）；apply_actions 每个物理子步调用（只下发目标角，不再累加）。
    """

    cfg: AccumulatedJointPositionActionCfg

    def __init__(self, cfg: AccumulatedJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._offset = 0.0  # 增量不加偏移
        limits = self._asset.data.soft_joint_pos_limits[:, self._joint_ids]
        self._lower, self._upper = limits[..., 0].clone(), limits[..., 1].clone()
        default = self._asset.data.default_joint_pos[:, self._joint_ids]
        if cfg.max_deviation is not None:
            # 目标角限制在 初始角 ± max_deviation 内（与软限位取交集），未列出的关节不限制
            ids, _, values = string_utils.resolve_matching_names_values(cfg.max_deviation, self._joint_names)
            delta = torch.full((self.action_dim,), float("inf"), device=self.device)
            delta[ids] = torch.tensor(values, device=self.device)
            self._lower = torch.maximum(self._lower, default - delta)
            self._upper = torch.minimum(self._upper, default + delta)
        self._target = default.clone()

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)  # processed = clip(raw * scale)
        self._target = torch.clamp(self._target + self._processed_actions, self._lower, self._upper)

    def apply_actions(self):
        self._asset.set_joint_position_target(self._target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            env_ids = slice(None)
        self._target[env_ids] = self._asset.data.default_joint_pos[env_ids][:, self._joint_ids]


@configclass
class AccumulatedJointPositionActionCfg(JointActionCfg):
    """累加式关节位置动作配置：增量 = clip(scale * action)。

    Isaac Lab 的 clip 作用在乘以 scale 之后（单位 rad），设为 (-scale, scale) 即每个控制步最多改变 scale rad。
    """

    class_type: type = AccumulatedJointPositionAction

    max_deviation: dict[str, float] | None = None
    """目标角相对初始关节角的最大偏离 (rad)，{关节名正则: 值}；None 表示只受关节软限位约束。

    仿照 RobustDexGrasp 教师：其机械臂目标为 重置关节角 + 小幅动作，机械臂只在初始位姿附近修正。
    """
