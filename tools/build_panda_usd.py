#!/usr/bin/env python3
"""Build the Franka Panda robot USDs of this plugin (run with Isaac Sim's python; the URDF importer needs Kit):

  <out>/panda.usda          Panda + Franka Hand, fixed base (robot presets panda_table / panda_floor)
  <out>/panda_omron.usda    PandaOmron: virtual base x / y / yaw + torso lift + Panda + Franka Hand (panda_omron)
  <out>/raw/<name>/...      URDF importer output (Isaac Sim 6.2 isaacsim.asset.importer.urdf, urdf-usd-converter)

Input: <out>/urdf/panda.urdf, <out>/urdf/panda_omron.urdf (tools/build_panda_urdf.py --out <out>).

The wrapper layers reference the importer output with its Physics variant "physx" and bake in (as the Galaxea R1 Pro
plugin's tools/build_r1pro_wuji.py does for the R1 Pro):
- articulation root moved from the root link onto the root fixed joint (body0 = the robot root Xform, so the anchor
  follows the /World/Robot placement of a task USD; on the link PhysX makes a floating base)
- joint drives: arm / torso / base kp 1e7, kd 1e5 SI (USD angular values per degree: x pi/180), max force = URDF
  effort x BODY_EFFORT_SCALE; fingers kp FINGER_KP, kd FINGER_KD, max force FINGER_FORCE (Franka Hand 70 N)
- no gravity on the robot links (no gravity compensation in the position drives; OmniGibson does the same), self
  collisions off, finger friction FINGER_MU (physics material bound on the finger links)

  <isaac python> tools/build_panda_usd.py --out <assets>/robot/franka_panda [--skip-import] [--gpu 0]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util as _ilu  # noqa: E402  panda.py alone (no package import: no create_bmk needed here)
_spec = _ilu.spec_from_file_location("panda_facts", os.path.join(HERE, "..", "bmk_robot_franka_panda", "panda.py"))
P = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(P)

KP, KD = 1.0e7, 1.0e5
BODY_EFFORT_SCALE = 3.0
D2R = math.pi / 180.0
FINGER_MU = 1.0
BASE_FORCE = 2000.0
NAMES = ("panda", "panda_omron")


def run_import(out: str, names):
    import omni.kit.app
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    res = {}
    import shutil
    for n in names:
        for d in [os.path.join(out, "raw", n)] + [os.path.join(out, "raw", f"{n}_{k}") for k in range(1, 10)]:
            shutil.rmtree(d, ignore_errors=True)     # the importer writes <name>_1 next to an existing output
        cfg = URDFImporterConfig(urdf_path=os.path.join(out, "urdf", f"{n}.urdf"), usd_path=os.path.join(out, "raw"))
        cfg.allow_self_collision = False
        res[n] = URDFImporter(cfg).import_urdf()
        print(f"[build] imported {n}: {res[n]}", flush=True)
    return res


def _attr(prim, name, typ, value):
    a = prim.GetAttribute(name)
    if not a:
        a = prim.CreateAttribute(name, typ, custom=False)
    a.Set(value)


def wrap(out: str, name: str) -> str:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    raw = os.path.join(out, "raw", name, f"{name}.usda")
    if not os.path.exists(raw):
        raise SystemExit(f"missing {raw} (run without --skip-import)")
    path = os.path.join(out, f"{name}.usda")
    layer = Sdf.Layer.CreateNew(path) if not os.path.exists(path) else Sdf.Layer.FindOrOpen(path)
    layer.Clear()
    st = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    root = f"/{name}"
    rob = st.DefinePrim(root, "Xform")
    rob.GetReferences().AddReference(f"./raw/{name}/{name}.usda")
    rob.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("physx")
    st.SetDefaultPrim(rob)
    layer.customLayerData = {"generated_by": "bmk-robot-franka-panda tools/build_panda_usd.py",
                             "sources": "franka_description panda_arm_hand.urdf (Apache-2.0, Isaac Sim URDF importer data); "
                                        "omron mobile base meshes + frames: robosuite (MIT)"}
    # 0. no instancing: the importer makes every mesh an instanceable reference. Colliders under instance prims are
    # instance proxies: editing anything there (friction binding, the s1b gripper rig) recomposes the prototype and
    # PhysX drops its tensor views ("prim ... finger_1/finger_1 was deleted while being used by a shape", s1b 12-10)
    n_inst = 0
    while True:
        inst = [q for q in st.Traverse() if q.IsInstance()]
        if not inst:
            break
        for q in inst:
            q.SetInstanceable(False)
        n_inst += len(inst)
    print(f"[build] {name}: {n_inst} instanceable prims made plain", flush=True)
    joints = {p.GetName(): p for p in st.Traverse() if p.IsA(UsdPhysics.Joint)}
    links = {p.GetName(): p for p in st.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    # 1. articulation root: root link -> the root fixed joint (body0 = robot root Xform already)
    rj = joints.get("root_joint")
    if rj is None:       # PandaOmron: the importer leaves base_footprint floating (no fixed root joint): add one
        rlink = next((p for p in links.values() if p.GetName() in ("base_footprint", P.ARM_BASE_LINK)), None)
        if rlink is None or rlink.GetName() not in ("base_footprint", P.ARM_BASE_LINK):
            raise SystemExit(f"no root_joint; articulation root {rlink.GetPath() if rlink else None} is not the URDF root "
                             "link (a root link without an inertial is no rigid body: give it one)")
        fj = UsdPhysics.FixedJoint.Define(st, f"{root}/Physics/root_joint")
        fj.CreateBody0Rel().SetTargets([Sdf.Path(root)])
        fj.CreateBody1Rel().SetTargets([rlink.GetPath()])
        fj.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
        fj.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        fj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        fj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        rj = fj.GetPrim()
        print(f"[build] {name}: added root_joint -> {rlink.GetPath()}", flush=True)
    for p in links.values():       # also NewtonArticulationRootAPI (Isaac 6.2 importer): Isaac counts it as a root too;
        toks = set()                # a pxr without the Newton schemas hides it from GetAppliedSchemas: read the specs
        for spec in p.GetPrimStack():
            if spec.HasInfo("apiSchemas"):
                toks |= {str(t) for t in spec.GetInfo("apiSchemas").GetAddedOrExplicitItems()}
        for s in sorted(toks):
            if "ArticulationRoot" in s or s == "PhysxArticulationAPI":
                p.RemoveAppliedSchema(s)
    UsdPhysics.ArticulationRootAPI.Apply(rj)
    rj.AddAppliedSchema("PhysxArticulationAPI")
    _attr(rj, "physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool, False)
    _attr(rj, "physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int, 32)
    _attr(rj, "physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int, 4)
    _attr(rj, "physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float, 0.0)
    _attr(rj, "physxArticulation:stabilizationThreshold", Sdf.ValueTypeNames.Float, 0.0)
    # 2. drives
    report = {}
    for jn, p in joints.items():
        if p.IsA(UsdPhysics.FixedJoint):
            continue
        lin = p.IsA(UsdPhysics.PrismaticJoint)
        kind = "linear" if lin else "angular"
        d = UsdPhysics.DriveAPI.Apply(p, kind)
        old_f = d.GetMaxForceAttr().Get() or 100.0
        if jn in P.FINGERS:
            kp, kd, f = P.FINGER_KP, P.FINGER_KD, P.FINGER_FORCE
        elif jn in P.BASE_JOINTS.values():
            kp, kd, f = KP * (1 if lin else D2R), KD * (1 if lin else D2R), BASE_FORCE
        elif jn in P.TORSO:
            kp, kd, f = KP, KD, BASE_FORCE
        else:
            kp, kd, f = KP * D2R, KD * D2R, float(old_f) * BODY_EFFORT_SCALE
        d.CreateTypeAttr("force")
        d.CreateStiffnessAttr().Set(float(kp))
        d.CreateDampingAttr().Set(float(kd))
        d.CreateMaxForceAttr().Set(float(f))
        report[jn] = (kind, round(kp, 2), round(kd, 2), round(f, 1))
        if jn in P.BASE_JOINTS.values():            # unlimited virtual joints: velocity caps (OmniGibson 1.5 m/s, pi rad/s)
            p.AddAppliedSchema("PhysxJointAPI")
            _attr(p, "physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float, 1.5 if lin else 180.0)
    # 3. no gravity on the robot links, friction on the fingers
    mat = UsdShade.Material.Define(st, f"{root}/PhysicsMaterials/finger")
    mapi = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mapi.CreateStaticFrictionAttr().Set(FINGER_MU)
    mapi.CreateDynamicFrictionAttr().Set(FINGER_MU)
    mapi.CreateRestitutionAttr().Set(0.0)
    for ln, p in links.items():
        p.AddAppliedSchema("PhysxRigidBodyAPI")
        _attr(p, "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, True)
        # sleep off up front: Isaac's RigidPrim (contact reporting: judge hook, s1b rig) otherwise CREATES this attribute
        # after play -> USD resync -> PhysX drops its tensor views (s1b 12-10: "finger_1 ... was deleted while being used")
        _attr(p, "physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float, 0.0)
        if ln in ("panda_leftfinger", "panda_rightfinger"):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    layer.Save()
    print(f"[build] {path}: {len(links)} rigid links, drives {report}", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="<assets root>/robot/franka_panda")
    ap.add_argument("--names", default=",".join(NAMES))
    ap.add_argument("--skip-import", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    names = [n for n in a.names.split(",") if n]
    app = None
    if not a.skip_import:                     # Kit app for the importer; the wrappers are plain pxr (Isaac's python
        from isaacsim import SimulationApp    # closes the process on app.close(): wrap first)
        app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False})
        run_import(a.out, names)
    for n in names:
        wrap(a.out, n)
    if app is not None:
        app.close()


if __name__ == "__main__":
    main()
