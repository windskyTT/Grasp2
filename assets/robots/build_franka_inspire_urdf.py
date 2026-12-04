"""生成 Franka Panda 机械臂 + Inspire RH56DFX 右手 的合成 URDF。

用法（在 conda grasp 环境中，需要 pip install xacro）:
    python assets/robots/build_franka_inspire_urdf.py

输出: assets/robots/franka_inspire/franka_inspire.urdf

处理内容:
1. 用 xacro 展开 rh56dfx_macro.xacro（side=right, prefix=rh_）。
2. 读取 Isaac Sim 自带的 panda_arm.urdf（不带二指夹爪）。
3. 用固定关节 panda_hand_mount 把 rh_hand_root 接到 panda_link8 上，两种安装方式（--mount）:
   - wrist（默认）: 手直接安装在机械臂法兰上，没有任何转接件（见下方说明）。
   - back: 手背贴法兰安装（类似 LEAP/Allegro 装在 Franka 上），中间假设有 1 cm 转接板。
     手掌法向沿法兰轴向外，在 Franka 标准姿态（法兰朝下）时手掌朝下、手指水平，
     可以直接沿用 Lift 的初始关节角做自上而下的抓取。真机需要做对应的转接件。
   - wrist 说明: 手的腕部安装面 rh_hand_root 直接与 panda_link8 重合，绕法兰轴 Z 转 -45°
     （与原 Panda 夹爪 panda_hand_joint 相同）。
   - demograsp: 复现 DemoGrasp (BeingBeyond/DemoGrasp) 中 FR3 + Inspire 的手-法兰相对位姿
     （fr3_link8 -> L_flange -> wrist -> base_link），见 compute_demograsp_mount。
     生成到单独目录，不覆盖默认的 wrist 版本:
       python assets/robots/build_franka_inspire_urdf.py --mount demograsp \
           --out assets/robots/franka_inspire_dg/franka_inspire_dg.urdf
4. 把灵巧手的两个腕部关节 rh_wrist_yaw_joint / rh_hand_base_joint 改为 fixed
   （RH56DFX 真机只有 6 个手指自由度，腕部关节由 Franka 提供）。
5. 把 package:// 网格路径改写为相对于输出 URDF 的相对路径。
"""

import argparse
import math
import os
import xml.etree.ElementTree as ET

import xacro

HERE = os.path.dirname(os.path.abspath(__file__))
HAND_PKG = os.path.join(HERE, "rh56dfx_description")
ARM_PKG = os.path.join(HERE, "franka_description")

HAND_PREFIX = "rh_"
HAND_SIDE = "right"
FIXED_HAND_JOINTS = [f"{HAND_PREFIX}wrist_yaw_joint", f"{HAND_PREFIX}hand_base_joint"]
# wrist 安装: 和 panda_hand_joint 一致
WRIST_MOUNT_RPY = (0.0, 0.0, -math.pi / 4)
WRIST_MOUNT_XYZ = (0.0, 0.0, 0.0)

# back 安装参数（rh_hand_base 坐标系: 手指沿 +Y，手掌朝 -X，手背在 +X 一侧）
BACK_PLANE_X = 0.0274  # rh_hand_base 碰撞网格在 +X 方向的最大值（手背平面）
PALM_CENTER_YZ = (0.048, 0.014)  # 手掌中心（rh_hand_base 碰撞网格包围盒中心）的 y, z
ADAPTER_THICKNESS = 0.01  # 转接板厚度 (m)
FINGER_DIR_IN_LINK8 = (math.sqrt(0.5), -math.sqrt(0.5), 0.0)  # 手指方向 = panda_hand 的 x 轴（link8 绕 Z 转 -45°）


# ---------- 简单的刚体变换工具（不依赖 numpy） ----------
def _rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _mat_to_rpy(m):
    if abs(m[2][0]) < 1.0 - 1e-9:
        p = -math.asin(m[2][0])
        r = math.atan2(m[2][1], m[2][2])
        y = math.atan2(m[1][0], m[0][0])
    else:  # 万向锁
        p = math.copysign(math.pi / 2, -m[2][0])
        r = 0.0
        y = math.atan2(-m[0][1], m[1][1])
    return r, p, y


def _matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _matvec(a, v):
    return [sum(a[i][k] * v[k] for k in range(3)) for i in range(3)]


def _transpose(a):
    return [[a[j][i] for j in range(3)] for i in range(3)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _compose(t1, t2):
    (r1, p1), (r2, p2) = t1, t2
    return _matmul(r1, r2), [a + b for a, b in zip(_matvec(r1, p2), p1)]


def _inverse(t):
    r, p = t
    rt = _transpose(r)
    return rt, [-x for x in _matvec(rt, p)]


def _joint_tf(robot: ET.Element, name: str):
    joint = next(j for j in robot.findall("joint") if j.get("name") == name)
    origin = joint.find("origin")
    xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0] * 3
    rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0] * 3
    return _rpy_to_mat(*rpy), xyz


def compute_back_mount(robot: ET.Element):
    """计算 panda_link8 -> rh_hand_root 的固定变换，使手背贴在法兰上。"""
    # 1) 期望的 rh_hand_base 在 link8 坐标系下的姿态
    x_hb = [0.0, 0.0, -1.0]  # 手背法向(+X_hb) 指向法兰 (-Z_8)，即手掌朝 +Z_8（法兰外侧）
    y_hb = list(FINGER_DIR_IN_LINK8)
    z_hb = _cross(x_hb, y_hb)
    r_8_hb = [[x_hb[i], y_hb[i], z_hb[i]] for i in range(3)]  # 列向量为 hb 的轴
    # 手背中心点（hb 坐标系）放在法兰中心外 ADAPTER_THICKNESS 处
    q_hb = [BACK_PLANE_X, PALM_CENTER_YZ[0], PALM_CENTER_YZ[1]]
    p_8_hb = [a - b for a, b in zip([0.0, 0.0, ADAPTER_THICKNESS], _matvec(r_8_hb, q_hb))]
    t_8_hb = (r_8_hb, p_8_hb)
    # 2) rh_hand_root -> rh_hand_base 的固定链
    t_root_hb = _compose(
        _compose(_joint_tf(robot, f"{HAND_PREFIX}hand_root_joint"), _joint_tf(robot, f"{HAND_PREFIX}wrist_yaw_joint")),
        _joint_tf(robot, f"{HAND_PREFIX}hand_base_joint"),
    )
    # 3) link8 -> hand_root = (link8 -> hb) * (hb -> root)
    r, p = _compose(t_8_hb, _inverse(t_root_hb))
    return tuple(p), _mat_to_rpy(r)


# ---------- demograsp 安装：复现 DemoGrasp (BeingBeyond/DemoGrasp) 中 FR3 + Inspire 的手-法兰安装方式 ----------
# 来自其 assets/inspire_tac/fr3_inspire_tac_L_right_safety.urdf：fr3_link8 -> L_flange -> wrist -> base_link
DG_LINK8_TO_BASE = [
    ((0.0, 0.0, 0.0), (3.14159, -0.0, 1.5708)),  # franka2flange
    ((0.0, 0.0415, -0.068767), (1.5708, -0.0, 3.14159)),  # flange2wrist
    ((0.0, 0.0, 0.0), (3.14, 0.0, 0.0)),  # R_hand_base_joint
]
# 其 base_link 下的手指/拇指根部关节位置（index, middle, ring, little, thumb）
DG_ROOTS = [
    (0.038679, 0.00056467, -0.1564),
    (0.0171, 0.00056467, -0.157),
    (-0.0045302, 0.00056467, -0.15683),
    (-0.025916, 0.00056467, -0.15365),
    (0.0269, 0.02101, -0.069),
]
# 两个手模型的坐标轴按含义对应（DemoGrasp base_link -> 本项目 rh_hand_base）：
#   手指方向 -z -> +y；手掌侧（拇指所在侧）+y -> -x；食指侧 +x -> +z
DG_AXES_IN_HB = [[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]]  # 行 = hb 的 x,y,z 用 dg 坐标表示；即 R_hb<-dg


# L 形转接件（L_flange）：外观用 DemoGrasp 的网格 L_flange_stable.stl（已拷到 franka_inspire_dg/meshes/），
# 碰撞用两个长方体近似（避免网格被近似成凸包后把手掌包进去）。坐标均在 L_flange 系下（单位 m）。
DG_FLANGE_LINK = "dg_L_flange"
DG_FLANGE_MESH = os.path.join(HERE, "franka_inspire_dg", "meshes", "L_flange_stable.stl")
DG_FLANGE_MESH_ORIGIN = ((0.0, 0.0, -0.009), (3.14159, 0.0, 0.0))  # 与 DemoGrasp URDF 中 visual origin 相同
DG_FLANGE_BOXES = [
    ((0.0, 0.0, -0.0086), (0.065, 0.065, 0.0172)),  # 法兰圆盘（6.5 cm 直径，厚 1.7 cm）
    ((0.0, 0.0395, -0.04725), (0.051, 0.019, 0.0945)),  # 竖直立板（手装在这块板上）
]
DG_FLANGE_COLOR = "0.616 0.812 0.929 1.0"


def add_demograsp_flange(robot: ET.Element, out_dir: str) -> str:
    """在 panda_link8 下加 L 形转接件 link（franka2flange 关节），返回其 link 名。"""
    link = ET.SubElement(robot, "link", {"name": DG_FLANGE_LINK})
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0 0 -0.04", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": "0.1"})
    ET.SubElement(inertial, "inertia", {"ixx": "1e-4", "ixy": "0", "ixz": "0", "iyy": "1e-4", "iyz": "0", "izz": "1e-4"})
    visual = ET.SubElement(link, "visual")
    (xyz, rpy) = DG_FLANGE_MESH_ORIGIN
    ET.SubElement(visual, "origin", {"xyz": " ".join(map(str, xyz)), "rpy": " ".join(map(str, rpy))})
    geom = ET.SubElement(visual, "geometry")
    ET.SubElement(geom, "mesh", {"filename": os.path.relpath(DG_FLANGE_MESH, out_dir)})
    mat = ET.SubElement(visual, "material", {"name": "dg_flange_material"})
    ET.SubElement(mat, "color", {"rgba": DG_FLANGE_COLOR})
    for center, size in DG_FLANGE_BOXES:
        col = ET.SubElement(link, "collision")
        ET.SubElement(col, "origin", {"xyz": " ".join(map(str, center)), "rpy": "0 0 0"})
        ET.SubElement(ET.SubElement(col, "geometry"), "box", {"size": " ".join(map(str, size))})
    joint = ET.SubElement(robot, "joint", {"name": "dg_franka2flange", "type": "fixed"})
    ET.SubElement(joint, "parent", {"link": "panda_link8"})
    ET.SubElement(joint, "child", {"link": DG_FLANGE_LINK})
    xyz, rpy = DG_LINK8_TO_BASE[0]
    ET.SubElement(joint, "origin", {"xyz": " ".join(map(str, xyz)), "rpy": " ".join(map(str, rpy))})
    return DG_FLANGE_LINK


def compute_demograsp_mount(robot: ET.Element):
    """计算 panda_link8 -> rh_hand_root，使手相对法兰的位姿与 DemoGrasp 相同。

    两个手模型尺寸略有差异（指间距 2.16 cm vs 1.93 cm），坐标轴按含义对应，
    平移用 4 个手指根部 + 拇指根部的质心对齐（最小二乘）。
    """
    # 1) link8 -> DemoGrasp base_link
    t_8_dg = ([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]], [0.0, 0.0, 0.0])
    for xyz, rpy in DG_LINK8_TO_BASE:
        t_8_dg = _compose(t_8_dg, (_rpy_to_mat(*rpy), list(xyz)))
    # 2) 本项目 rh_hand_base 下的对应根部位置
    names = ["index_1", "middle_1", "ring_1", "little_1", "thumb_1"]
    hb_pts = [_joint_tf(robot, f"{HAND_PREFIX}{n}_joint")[1] for n in names]
    r_hb_dg = DG_AXES_IN_HB
    mapped = [_matvec(r_hb_dg, p) for p in DG_ROOTS]
    c_hb = [sum(p[i] for p in hb_pts) / len(hb_pts) for i in range(3)]
    c_map = [sum(p[i] for p in mapped) / len(mapped) for i in range(3)]
    t = [a - b for a, b in zip(c_hb, c_map)]  # p_hb = R_hb<-dg * p_dg + t
    res = [math.dist([a + b for a, b in zip(m, t)], h) for m, h in zip(mapped, hb_pts)]
    print("demograsp 安装: 根部对齐残差 (cm):", [round(x * 100, 2) for x in res])
    t_hb_dg = (r_hb_dg, t)
    # 3) link8 -> hb = (link8 -> dg) * (dg -> hb)，再乘 (hb -> hand_root)
    t_8_hb = _compose(t_8_dg, _inverse(t_hb_dg))
    t_root_hb = _compose(
        _compose(_joint_tf(robot, f"{HAND_PREFIX}hand_root_joint"), _joint_tf(robot, f"{HAND_PREFIX}wrist_yaw_joint")),
        _joint_tf(robot, f"{HAND_PREFIX}hand_base_joint"),
    )
    r, p = _compose(t_8_hb, _inverse(t_root_hb))
    return tuple(p), _mat_to_rpy(r)



def expand_hand_xacro() -> ET.Element:
    """展开灵巧手 xacro，返回 <robot> 根节点。"""
    wrapper = f"""<?xml version="1.0"?>
<robot name="rh56dfx" xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:include filename="{os.path.join(HAND_PKG, 'urdf', 'rh56dfx_macro.xacro')}"/>
  <xacro:rh56dfx_hand side="{HAND_SIDE}" prefix="{HAND_PREFIX}"/>
</robot>
"""
    doc = xacro.parse(wrapper)
    xacro.process_doc(doc)
    return ET.fromstring(doc.toxml())


def rewrite_mesh_paths(root: ET.Element, out_dir: str):
    packages = {"rh56dfx_description": HAND_PKG, "franka_description": ARM_PKG}
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename", "")
        if not fn.startswith("package://"):
            continue
        pkg, rel = fn[len("package://"):].split("/", 1)
        abs_path = os.path.join(packages[pkg], rel)
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"网格文件不存在: {abs_path}")
        mesh.set("filename", os.path.relpath(abs_path, out_dir))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(HERE, "franka_inspire", "franka_inspire.urdf"))
    parser.add_argument("--mount", choices=["wrist", "back", "demograsp"], default="wrist", help="灵巧手安装方式，见文件头说明")
    args = parser.parse_args()
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    arm = ET.parse(os.path.join(ARM_PKG, "panda_arm.urdf")).getroot()
    hand = expand_hand_xacro()

    robot = ET.Element("robot", {"name": "franka_inspire"})
    for child in list(arm):
        robot.append(child)
    for child in list(hand):
        robot.append(child)

    # 安装关节
    mount_parent = "panda_link8"
    if args.mount == "back":
        mount_xyz, mount_rpy = compute_back_mount(robot)
    elif args.mount == "demograsp":
        # 手相对 panda_link8 的位姿不变，只是中间多了 L 形转接件：hand_mount 的父 link 改为转接件
        mount_xyz, mount_rpy = compute_demograsp_mount(robot)
        mount_parent = add_demograsp_flange(robot, out_dir)
        t_8_fl = (_rpy_to_mat(*DG_LINK8_TO_BASE[0][1]), list(DG_LINK8_TO_BASE[0][0]))
        r, p = _compose(_inverse(t_8_fl), (_rpy_to_mat(*mount_rpy), list(mount_xyz)))
        mount_xyz, mount_rpy = tuple(p), _mat_to_rpy(r)
    else:
        mount_xyz, mount_rpy = WRIST_MOUNT_XYZ, WRIST_MOUNT_RPY
    print(f"安装方式: {args.mount}  {mount_parent} -> {HAND_PREFIX}hand_root: xyz={mount_xyz} rpy={mount_rpy}")
    mount = ET.SubElement(robot, "joint", {"name": "panda_hand_mount", "type": "fixed"})
    ET.SubElement(mount, "parent", {"link": mount_parent})
    ET.SubElement(mount, "child", {"link": f"{HAND_PREFIX}hand_root"})
    ET.SubElement(
        mount,
        "origin",
        {"xyz": " ".join(f"{v:.9g}" for v in mount_xyz), "rpy": " ".join(f"{v:.12g}" for v in mount_rpy)},
    )

    # 腕部关节固定
    for joint in robot.iter("joint"):
        if joint.get("name") in FIXED_HAND_JOINTS:
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics", "mimic"):
                for el in joint.findall(tag):
                    joint.remove(el)

    rewrite_mesh_paths(robot, out_dir)

    # 简单检查: 名称不重复，每个 link 只有一个父关节
    links = [l.get("name") for l in robot.findall("link")]
    joints = [j.get("name") for j in robot.findall("joint")]
    assert len(links) == len(set(links)), "link 名称重复"
    assert len(joints) == len(set(joints)), "joint 名称重复"
    children = [j.find("child").get("link") for j in robot.findall("joint")]
    assert len(children) == len(set(children)), "某个 link 有多个父关节"
    roots = set(links) - set(children)
    assert roots == {"panda_link0"}, f"根 link 不唯一: {roots}"

    ET.indent(robot, space="  ")
    ET.ElementTree(robot).write(args.out, encoding="utf-8", xml_declaration=True)

    movable = [(j.get("name"), j.get("type"), j.find("mimic") is not None) for j in robot.findall("joint") if j.get("type") != "fixed"]
    print(f"已写出: {args.out}")
    print(f"links: {len(links)}, joints: {len(joints)}, 可动关节: {len(movable)}")
    for name, jtype, is_mimic in movable:
        print(f"  {name:28s} {jtype:10s} {'(mimic)' if is_mimic else ''}")


if __name__ == "__main__":
    main()
