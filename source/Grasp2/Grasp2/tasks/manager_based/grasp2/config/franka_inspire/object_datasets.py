# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""抓取物体数据集：assets/objects/<数据集> 下的物体及其碰撞凸块数。

每个数据集为 {物体名: 凸块数}，顺序按 docs/数据集.png 中该数据集一栏从左到右、从上到下；
MultiUsdFileCfg(random_choice=False) 中环境 i 的物体为第 i % n 个。
凸块数按形状定（mdp.set_object_collision_approximation 在启动前设置，不改 USD 文件）：
1 = 单个凸包（convexHull）；> 1 = 凸分解（convexDecomposition）最多这么多块，每块 <= 32 个顶点。
注释括号内为 尺寸、网格体积 / 凸包体积（越小越凹或越空心；网格不封闭时只作参考）。
USD 中物体质量均为 0，由 PhysX 按碰撞体积算出。
"""

from pathlib import Path

from Grasp2.robots.frank_inspire import FRANKA_INSPIRE_USD_PATH

# assets/objects 目录（assets 目录位于机器人 USD 路径的上三级）
OBJECTS_DIR = Path(FRANKA_INSPIRE_USD_PATH).parents[2] / "objects"

# HOPE：12 个食品包装（瓶、罐、盒），<物体>.usd；全部用单个凸包
HOPE = {
    "bbq_sauce_bottle": 1,
    "ketchup_bottle": 1,
    "macaroni_and_cheese": 1,
    "canned_peaches": 1,
    "canned_mushrooms": 1,
    "mustard_bottle": 1,
    "cream_cheese": 1,
    "mayonnaise_bottle": 1,
    "butter": 1,
    "ranch_dressing": 1,
    "raisin_box": 1,
    "canned_tuna": 1,
}

# YCB + UniDex：12 个物体，<物体>/<物体>.usd；凸块数 1~8
YCB_UNIDEX = {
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

# HOT3D：12 个物体，<物体>.usd；凸块数 1~16
HOT3D = {
    "glasses": 16,                 # 眼镜 15×16×4.6 cm（0.04）：细镜框、两条镜腿
    "computer_mouse": 1,           # 鼠标 7×11×4.2 cm（0.93）
    "dumbbell": 3,                 # 哑铃 8×18×7 cm（0.52）：两个哑铃头、握把
    "frozen_vegetable_block": 1,   # 扁盒 6.7×9.7×2 cm（0.99）
    "ceramic_mug": 12,             # 马克杯 10×13×8 cm（0.21）：空心杯壁、把手
    "birdhouse": 6,                # 鸟屋 18×18×23 cm（0.52）：屋顶、屋身、底座、栖杆
    "wooden_spoons": 4,            # 木勺 7×31×1.8 cm（0.50）：长柄、勺头
    "megaphone": 4,                # 扩音器 12×16×30 cm（0.78）：喇叭筒、握把
    "foam_roller": 1,              # 扁块 6.8×15×3.7 cm（0.94）
    "frozen_waffles": 1,           # 扁盒 7×13×2.1 cm（0.99）
    "wooden_bowl": 16,             # 木碗 28×28×13 cm（0.20）：空心碗壁
    "lizard_figurine": 10,         # 蜥蜴摆件 24×14×14 cm（0.29）：身体、头、尾巴、四肢
}

# HANDAL：12 个工具，<物体>.usd；凸块数 2~16
HANDAL = {
    "hammer": 4,                   # 锤子（米色柄）41×15×3.8 cm（0.31）：柄、锤头、羊角
    "measuring_spoon": 8,          # 量勺（黄）16×6×2.9 cm（0.14）：柄、空心勺
    "hammer_6": 4,                 # 锤子（蓝柄）41×14×3.5 cm（0.18）：柄、锤头、羊角
    "measuring_cups": 10,          # 量杯（浅绿）17×8×3.8 cm（0.15）：柄、空心杯
    "hammer_5": 4,                 # 锤子（橙柄）34×13×3.4 cm（0.24）：柄、锤头、羊角
    "ladle": 10,                   # 汤勺（绿）32×8×6 cm（0.16）：长柄、空心勺
    "hammer_8": 4,                 # 锤子（黑）34×15×3.5 cm（0.21）：柄、锤头、羊角
    "pink_spaghetti_spoon": 8,     # 意面勺（粉）32×6×4 cm（0.26）：长柄、带齿勺头
    "red_serving_spoon": 6,        # 分菜勺（红）32×7×3.1 cm（0.28）：长柄、浅勺
    "spoon_2": 2,                  # 小勺（橙）12×2.1×1.1 cm（0.37）：柄、勺头
    "spoon": 3,                    # 小勺（灰）12×3.4×1.8 cm（0.26）：柄、勺头
    "measuring_cups_1": 12,        # 量杯（橙）17×10×5 cm（0.15）：柄、较深的空心杯
}

# VOMP：13 个物体，<物体>/<物体>.usd；凸块数 1~16
# 图片中只有 12 个；spatula_03 与 spatula_05 贴图相同，图中只出现一个，spatula_05 放在最后
VOMP = {
    "bin_a01": 12,                 # 收纳筐 9×11×8 cm（0.03）：开口薄壁
    "spatula_18": 3,               # 锅铲（粉头）27×6×0.7 cm（0.60）：柄、铲面
    "serving_bowl": 12,            # 白碗 16×16×5 cm（0.15）：空心碗壁
    "spoon_big": 3,                # 大勺 17×4×1.7 cm（0.14）：柄、勺头
    "gardenplanter_large": 6,      # 花盆 45×45×48 cm（0.71）：盆身、盆沿、底座
    "pumpkinlarge": 2,             # 南瓜 9 cm（0.85）：瓜身、瓜蒂
    "utilitybucket_a01": 16,       # 水桶 34×33×26 cm（0.01）：空心桶壁、提手
    "spatula_03": 3,               # 锅铲 27×6×1.3 cm（0.57）：柄、铲面
    "blackandbrassbowl_large": 16,  # 黑铜碗 30×30×15 cm（0.04）：空心碗壁
    "fork_big": 4,                 # 大叉 18×2.5×1.3 cm（0.14）：柄、叉齿
    "seahorn_vase": 12,            # 花瓶 34×34×37 cm（0.19）：空心瓶身、瓶口
    "pumpkinsmall": 2,             # 小南瓜 7.6 cm（0.87）：瓜身、瓜蒂
    "spatula_05": 3,               # 锅铲 28×7.5×0.7 cm（0.59）：柄、铲面
}

# 数据集名 -> {物体名: 凸块数}
OBJECT_DATASETS = {
    "hope": HOPE,
    "ycb_unidex": YCB_UNIDEX,
    "hot3d": HOT3D,
    "handal": HANDAL,
    "vomp": VOMP,
}


def object_usd_paths(dataset: str) -> list[str]:
    """数据集中各物体的 USD 路径：<物体>/<物体>.usd 或 <物体>.usd。"""
    root = OBJECTS_DIR / dataset
    paths = []
    for name in OBJECT_DATASETS[dataset]:
        usd = root / name / f"{name}.usd"
        paths.append(str(usd if usd.exists() else root / f"{name}.usd"))
    return paths


def object_max_convex_hulls(dataset: str) -> list[int]:
    """数据集中各物体的碰撞凸块数，与 object_usd_paths 顺序一致。"""
    return list(OBJECT_DATASETS[dataset].values())
