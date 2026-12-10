"""write the s1b gripper-rig physics layers (bmk_robot_franka_panda/data/<name>_s1b_rig.usda) from the built robot USDs

create_bmk's s1b rig (physics_tests._robot / _Gripper) pins the robot at panda_link0, holds every joint at 0 and places
the robot so the gripper centre sits on the test object. Two things of the Panda break that, fixed in a session layer
used by the rig only (not by the task USDs / episodes):
  - joint4 range [-176, -4] deg: 0 is outside, the limit pushes the arm and the hand moves ~10 mm -> upper limit +1 deg
  - at q = 0 the arm stands straight up above the hand: a top grasp puts link0 0.8 m below the object, inside the table
    -> collisions off on every link but panda_hand and the fingers (arm, Omron base, torso)

    <pxr python> tools/build_panda_rig_layer.py --usd-dir <assets>/robot/franka_panda
"""
from __future__ import annotations

import argparse
import os

KEEP = ("panda_hand", "panda_leftfinger", "panda_rightfinger")
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bmk_robot_franka_panda", "data")


def build(usd: str, name: str) -> str:
    from pxr import Sdf, Usd, UsdPhysics
    st = Usd.Stage.Open(usd)
    root = st.GetDefaultPrim().GetPath()
    off = []
    for p in Usd.PrimRange(st.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        q = p                                   # owning rigid link
        while q and not q.HasAPI(UsdPhysics.RigidBodyAPI):
            q = q.GetParent()
        if q and q.GetName() not in KEEP:
            off.append(str(p.GetPath())[len(str(root)):])
    lay = Sdf.Layer.CreateAnonymous(".usda")
    lay.comment = __doc__.split("\n\n")[1].replace("\n", " ")
    def over(path):
        spec = Sdf.CreatePrimInLayer(lay, path)
        spec.specifier = Sdf.SpecifierOver
        return spec
    j4 = over("/World/Robot/Physics/panda_joint4")
    Sdf.AttributeSpec(j4, "physics:upperLimit", Sdf.ValueTypeNames.Float).default = 1.0
    for rel in off:
        s = over("/World/Robot" + rel)
        Sdf.AttributeSpec(s, "physics:collisionEnabled", Sdf.ValueTypeNames.Bool).default = False
    out = os.path.join(DATA, f"{name}_s1b_rig.usda")
    os.makedirs(DATA, exist_ok=True)
    lay.Export(out)
    print(f"[rig] {out}: joint4 upper +1 deg, {len(off)} colliders off", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd-dir", required=True)
    a = ap.parse_args()
    for n in ("panda", "panda_omron"):
        build(os.path.join(a.usd_dir, f"{n}.usda"), n)


if __name__ == "__main__":
    main()
