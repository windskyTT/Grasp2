"""把 assets/objects/ycb_unidex 下的 YCB、UniDex 网格转换成 Isaac Lab 可直接使用的刚体 USD。

运行（conda 环境 grasp）：python assets/objects/convert_to_usd.py
输出：ycb_unidex/<物体>/<物体>.usd，单位 m、Z 轴向上、原点在包围盒中心，根 prim 带刚体 / 质量，碰撞为凸分解。
质量多数为估计值（见 MASS / DENSITY），使用时可在 UsdFileCfg 的 mass_props 中覆盖。
"""
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import glob
import os

import numpy as np
import trimesh
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ROOT = os.path.dirname(os.path.abspath(__file__))

# 质量 (kg)：YCB 为官方公布值，其余为估计值
MASS = {"030_fork": 0.034, "015_peach": 0.033, "065-a_cups": 0.013, "014_lemon": 0.029}
# 静摩擦、动摩擦、恢复系数：与 RoboLab 的 hope / handal / hot3d / ycb 物体相同
STATIC_FRICTION, DYNAMIC_FRICTION, RESTITUTION = 2.0, 2.0, 0.1
DENSITY = 200.0  # 未列出的物体：凸包体积 × 该密度 (kg/m^3)


def add_mesh(stage, path, v, f, uv=None, interp=UsdGeom.Tokens.vertex):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.astype(np.int32).ravel()))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([v.min(0), v.max(0)]).astype(np.float32)))
    if uv is not None:
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interp)
        pv.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))
    return m


def add_material(stage, path, texture=None, color=(0.37, 0.39, 0.75)):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    diff = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if texture is None:
        diff.Set(Gf.Vec3f(*color))
    else:
        st = UsdShade.Shader.Define(stage, path + "/ST")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./" + texture)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        )
        diff.ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def build(out, cv, cf, v=None, f=None, uv=None, texture=None):
    """cv/cf 为碰撞网格；外观用 v/f/uv。坐标单位米、Z 向上。"""
    name = os.path.basename(out)[:-4]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    av = cv if v is None else v
    center = (av.min(0) + av.max(0)) / 2
    if os.path.exists(out):
        os.remove(out)
    stage = Usd.Stage.CreateNew(out)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Object")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim())
    mass = MASS.get(name) or float(np.clip(trimesh.Trimesh(cv, cf).convex_hull.volume * DENSITY, 0.01, 2.0))
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)

    mesh = add_mesh(stage, "/Object/visual", v - center, f, uv)
    mat = add_material(stage, "/Object/Looks/Material", texture)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    col = add_mesh(stage, "/Object/collision", cv - center, cf)
    col.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(col.GetPrim()).CreateApproximationAttr("convexDecomposition")
    cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(col.GetPrim())
    cd.CreateMaxConvexHullsAttr(32)
    cd.CreateHullVertexLimitAttr(32)  # <= 32 个顶点保证面数 <= 64，满足 GPU 碰撞的限制
    cd.CreateVoxelResolutionAttr(500000)
    cd.CreateErrorPercentageAttr(2.0)
    cd.CreateShrinkWrapAttr(False)  # 开启时部分薄壁物体无法生成 GPU 兼容的凸包
    pm = UsdShade.Material.Define(stage, "/Object/physics_material")
    api = UsdPhysics.MaterialAPI.Apply(pm.GetPrim())
    api.CreateStaticFrictionAttr(STATIC_FRICTION)
    api.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    api.CreateRestitutionAttr(RESTITUTION)
    UsdShade.MaterialBindingAPI.Apply(col.GetPrim()).Bind(pm, UsdShade.Tokens.weakerThanDescendants, "physics")
    stage.GetRootLayer().Save()
    print("CONVERTED", os.path.relpath(out, ROOT), "size_cm", (np.ptp(av, axis=0) * 100).round(1), "mass", round(mass, 3), "col_faces", len(cf), flush=True)


def main():
    for d in sorted(glob.glob(f"{ROOT}/ycb_unidex/*")):
        out = f"{d}/{os.path.basename(d)}.usd"
        if os.path.exists(d + "/google_16k"):
            m = trimesh.load(d + "/google_16k/textured.obj", force="mesh", process=False)
            build(out, np.array(m.vertices), np.array(m.faces), np.array(m.vertices), np.array(m.faces),
                  np.array(m.visual.uv), "google_16k/texture_map.png")
        elif glob.glob(d + "/unidex_*.obj"):  # coffee_can、soft_scrub 直接来自 RoboLab，没有原始网格，跳过
            m = trimesh.load(glob.glob(d + "/unidex_*.obj")[0], force="mesh", process=False)
            build(out, np.array(m.vertices), np.array(m.faces), np.array(m.vertices), np.array(m.faces))


main()
app.close()
