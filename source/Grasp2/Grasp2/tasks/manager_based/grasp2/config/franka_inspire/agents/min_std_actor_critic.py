# 带标准差上下限的 Actor-Critic（仿照 RobustDexGrasp 教师策略：熵系数为 0，并强制最小标准差）。
# RSL-RL 3.1.2 的 ActorCritic 没有最小标准差；熵系数 > 0 时噪声标准差会被一直推高（2026-11-29_18-13-05 中灵巧手 std 到 3.5~4.5）。
# 这里在构造动作分布时把标准差截断到 [min_std, max_std]：熵系数设为 0 后不再有推高 std 的项，
# 下限保证始终有探索，上限防止发散。网络参数与 ActorCritic 完全相同，checkpoint 可互相加载。

from __future__ import annotations

import rsl_rl.runners.on_policy_runner as _on_policy_runner
from rsl_rl.modules import ActorCritic
from torch.distributions import Normal

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg


class MinStdActorCritic(ActorCritic):
    """ActorCritic，动作分布的标准差截断到 [min_std, max_std]。"""

    def __init__(self, *args, min_std: float = 0.2, max_std: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.min_std = min_std
        self.max_std = max_std

    def _update_distribution(self, obs) -> None:
        super()._update_distribution(obs)
        std = self.distribution.stddev.clamp(self.min_std, self.max_std)
        self.distribution = Normal(self.distribution.mean, std)


# RSL-RL 的 OnPolicyRunner 用 eval(class_name) 在其模块命名空间中查找策略类，这里把新类注册进去
_on_policy_runner.MinStdActorCritic = MinStdActorCritic


@configclass
class MinStdActorCriticCfg(RslRlPpoActorCriticCfg):
    """MinStdActorCritic 的配置：在 RslRlPpoActorCriticCfg 基础上增加标准差上下限。"""

    class_name: str = "MinStdActorCritic"
    min_std: float = 0.2
    """动作分布标准差下限（动作单位：1 对应一个控制步的最大增量 scale）。"""
    max_std: float = 1.0
    """动作分布标准差上限。"""
