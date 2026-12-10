#!/usr/bin/env python3
"""Load test of the Panda robot USDs in Isaac Sim (sub-tests with pass criteria; run with Isaac's python):

  T1 articulation  one articulation under /World/Robot, root on the root fixed joint, dof names = URDF joints
  T2 placement     /World/Robot placed at (x, y, z, yaw): after 2 s of physics panda_link0 stays at the placement
                   (fixed mounts) / the base joints at 0 (PandaOmron); drift < 5 mm
  T3 posture       init joints (LIBERO / robosuite) reached within 0.01 rad; panda_hand world pose printed for the FK
                   comparison with bmkgen.kin (tools/panda_fk_compare.py on the create_bmk host)
  T4 fingers       0.04 = open: finger gap at the pads ~ 0.08 m; 0.0 = closed: gap ~ 0
  T5 base          PandaOmron only: base x target 0.3 m / yaw 30 deg / torso 0.3 m tracked within 1 cm / 1 deg

  <isaac python> tools/panda_load_test.py --usd <assets>/robot/franka_panda/panda.usda --mount table --out res.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("panda_facts", os.path.join(HERE, "..", "bmk_robot_franka_panda", "panda.py"))
P = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(P)

ap = argparse.ArgumentParser()
ap.add_argument("--usd", required=True)
ap.add_argument("--mount", default="table")
ap.add_argument("--pose", default="1.0,-2.0,0.75,90", help="x,y,z,yaw_deg of /World/Robot")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--out", default="")
a = ap.parse_args()
P.set_mount(a.mount)

from isaacsim import SimulationApp  # noqa: E402
app = SimulationApp({"headless": True, "active_gpu": a.gpu, "physics_gpu": a.gpu, "multi_gpu": False})
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402
from isaacsim.core.api import SimulationContext  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from isaacsim.core.utils.xforms import get_world_pose  # noqa: E402

ctx = omni.usd.get_context()
ctx.new_stage()
st = ctx.get_stage()
UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(st, 1.0)
UsdPhysics.Scene.Define(st, "/physicsScene")
x, y, z, yaw = (float(v) for v in a.pose.split(","))
r = UsdGeom.Xform.Define(st, "/World/Robot")
r.GetPrim().GetReferences().AddReference(a.usd)
r.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
r.AddRotateZOp().Set(yaw)
for _ in range(5):
    app.update()

res = {"usd": a.usd, "mount": a.mount, "pose": [x, y, z, yaw]}
roots = [str(p.GetPath()) for p in Usd.PrimRange(st.GetPrimAtPath("/World/Robot")) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
res["articulation_roots"] = roots
sim = SimulationContext(physics_dt=1 / 120.0, rendering_dt=1 / 30.0, stage_units_in_meters=1.0)
sim.initialize_physics()
sim.play()
rob = SingleArticulation(roots[0])
rob.initialize()
names = list(rob.dof_names)
idx = {n: i for i, n in enumerate(names)}
want = list(P.ARM) + list(P.FINGERS) + (list(P.TORSO) + list(P.BASE_JOINTS.values()) if P.mobile() else [])
res["dofs"] = names
res["T1"] = {"ok": len(roots) == 1 and roots[0].endswith("root_joint") and sorted(names) == sorted(want),
             "missing": [j for j in want if j not in idx], "extra": [j for j in names if j not in want]}


def link(n):
    for p in Usd.PrimRange(st.GetPrimAtPath("/World/Robot")):
        if p.GetName() == n:
            return str(p.GetPath())
    return None


def steps(n):
    for _ in range(n):
        sim.step(render=False)


q0 = np.zeros(len(names))
init = P.init_joints()
for j, v in init.items():
    if j in idx:
        q0[idx[j]] = v
rob.set_joint_positions(q0)
tgt = q0.copy()
rob.apply_action(ArticulationAction(joint_positions=tgt))
L0 = link(P.ARM_BASE_LINK)
p0 = np.array(get_world_pose(L0)[0])
steps(240)
p1 = np.array(get_world_pose(L0)[0])
q = rob.get_joint_positions()
exp0 = np.array([x, y, z + (P.OMRON_SUPPORT_Z + P.TORSO_INIT if P.mobile() else 0.0)])
res["T2"] = {"ok": float(np.linalg.norm(p1 - exp0)) < 0.005,       # (PandaOmron: the torso settles from 0 to its init)
             "link0_t0": p0.round(4).tolist(), "link0_t2s": p1.round(4).tolist(), "expected": exp0.round(4).tolist(),
             "drift_m": round(float(np.linalg.norm(p1 - p0)), 5)}
err = {j: round(float(q[idx[j]] - v), 4) for j, v in init.items() if j in idx}
hp, hq = get_world_pose(link(P.EE_LINK))
res["T3"] = {"ok": max(abs(v) for v in err.values()) < 0.01, "err": err,
             "hand_world": [*np.round(hp, 5).tolist(), *np.round(hq, 6).tolist()],
             "link0_world": [*np.round(p1, 5).tolist(), *np.round(get_world_pose(L0)[1], 6).tolist()]}


def gap():
    a_ = np.array(get_world_pose(link("panda_leftfinger"))[0])
    b_ = np.array(get_world_pose(link("panda_rightfinger"))[0])
    return float(np.linalg.norm(a_ - b_))


g_open = gap()
fq_open = [float(rob.get_joint_positions()[idx[j]]) for j in P.FINGERS]
for j in P.FINGERS:
    tgt[idx[j]] = 0.0
rob.apply_action(ArticulationAction(joint_positions=tgt))
steps(120)
g_closed = gap()
fq_closed = [float(rob.get_joint_positions()[idx[j]]) for j in P.FINGERS]
res["T4"] = {"ok": g_open - g_closed > 0.07 and max(abs(v) for v in fq_closed) < 0.003,
             "finger_origin_gap_open": round(g_open, 4), "finger_origin_gap_closed": round(g_closed, 4),
             "q_open": fq_open, "q_closed": fq_closed}
if P.mobile():
    for j, v in ((P.BASE_JOINTS["x"], 0.3), (P.BASE_JOINTS["yaw"], math.radians(30)), (P.TORSO[0], 0.3)):
        tgt[idx[j]] = v
    rob.apply_action(ArticulationAction(joint_positions=tgt))
    steps(360)
    q = rob.get_joint_positions()
    bl = np.array(get_world_pose(link(P.OMRON_BASE_LINK))[0])
    e = {"x": float(q[idx[P.BASE_JOINTS["x"]]] - 0.3), "yaw_deg": math.degrees(float(q[idx[P.BASE_JOINTS["yaw"]]])) - 30,
         "torso": float(q[idx[P.TORSO[0]]] - 0.3)}
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    res["T5"] = {"ok": abs(e["x"]) < 0.01 and abs(e["yaw_deg"]) < 1.0 and abs(e["torso"]) < 0.01,
                 "err": {k: round(v, 4) for k, v in e.items()}, "base_link_xy": bl[:2].round(4).tolist(),
                 "expected_xy": [round(x + 0.3 * c, 4), round(y + 0.3 * s, 4)]}
res["ok"] = all(v.get("ok") for k, v in res.items() if k.startswith("T"))
print("PANDA_LOAD_TEST " + json.dumps(res), flush=True)
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
sim.stop()
app.close()
