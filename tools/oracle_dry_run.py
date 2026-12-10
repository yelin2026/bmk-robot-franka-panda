#!/usr/bin/env python3
"""Kinematic dry run of the Panda reference solution (no simulator): feeds bmk_robot_franka_panda/oracle_server.py
observations from a perfect kinematic robot (joints = the last commanded row, base = the last base row, the object
rigidly attached to the TCP between the close and the release) and reports whether it reaches the end of its plan and
where the object ends up. Sub-test of the oracle before any Isaac episode.

  python3 tools/oracle_dry_run.py <manifest_panda.json> [--layouts L0,L1] [--max-steps 4000]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))]
from bmk_robot_franka_panda import oracle_server as O  # noqa: E402
from bmk_robot_franka_panda import panda as P  # noqa: E402


def quat_of(R):
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [float(w), float(x), float(y), float(z)]


def p7(T):
    return [*map(float, T[:3, 3]), *quat_of(T[:3, :3])]


def run(e, max_steps):
    plan = json.load(open(e["plan"]))
    P.set_mount(plan["mount"])
    o = O.Oracle(plan, None)
    q = dict(P.init_joints())
    base = list(e["robot"])
    zb = float(plan.get("base_z") or 0.0)
    obj = next(x for x in e["objects"] if x["name"] == plan["obj"])
    To = O.pose_T([*obj["xyz"], math.cos(math.radians(obj["yaw"]) / 2), 0, 0, math.sin(math.radians(obj["yaw"]) / 2)])
    held = None
    from bmk_robot_franka_panda import panda_reach as R
    sv = None
    t, nrows, phases = 0.0, 0, []
    for k in range(max_steps):
        Tb = R.planar_T(base[0], base[1], math.radians(base[2]), 0.0 if P.mobile() else zb)
        if sv is None:
            sv = R.Solver(P.urdf_local())
        Ttcp = Tb @ sv.ch.fk(sv.ch.vec(dict(sv.ch.dict(sv.q_rest), **{j: q[j] for j in P.chain_joints()})))
        if held is not None:
            To = Ttcp @ held
        obs = {"t": t, "joint_names": list(q), "q": list(q.values()), "base_pose": list(base),
               "base_link_pose": p7(Tb), "ee_pose": {"right": p7(Ttcp @ np.linalg.inv(P.tool_offset()))},
               "truth": {"objects": {plan["obj"]: p7(To)}}}
        a = o.act(obs)
        if o.phase not in phases:
            phases.append(o.phase)
        if not a:
            if o.k >= len(o.steps) - 1 and o.steps and o.steps[-1][0] == "hold" and not o.queue:
                break
            if o.policy != "oracle":
                return {"ok": False, "why": "oracle error", "phases": phases}
            continue
        rows = a.get("q") or []
        brows = a.get("base") or []
        n = max(len(rows), len(brows), 1)
        for i in range(n):
            if rows:
                for j, v in zip(a["joint_names"], rows[min(i, len(rows) - 1)]):
                    q[j] = float(v)
            if brows:
                base = list(brows[min(i, len(brows) - 1)])
        nrows += n
        t += n / O.CTRL_HZ
        f = q[P.GRIP_JOINT]
        Tb = R.planar_T(base[0], base[1], math.radians(base[2]), 0.0 if P.mobile() else zb)
        Ttcp = Tb @ sv.ch.fk(sv.ch.vec(dict(sv.ch.dict(sv.q_rest), **{j: q[j] for j in P.chain_joints()})))
        if held is None and f < 0.02 and np.linalg.norm(Ttcp[:3, 3] - To[:3, 3]) < 0.05:
            held = np.linalg.inv(Ttcp) @ To
            q[P.GRIP_JOINT] = q[P.FINGERS[1]] = 0.0285          # the 5.7 cm cube stops the fingers
        elif held is not None and f > 0.03:
            To = Ttcp @ held
            held = None
    res = {"ok": True, "phases": phases, "sim_s": round(t, 1), "obj_end": np.round(To[:3, 3], 3).tolist(),
           "held_at_end": held is not None, "base_end": np.round(base, 3).tolist()}
    site = next((s for s in plan["sites"] if s["key"] == "place"), None)
    if site:
        res["place_err_xy"] = round(float(np.linalg.norm(To[:2, 3] - np.asarray(site["xyz"][:2]))), 4)
    else:
        res["lift_m"] = round(float(To[2, 3] - obj["xyz"][2]), 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--layouts", default="")
    ap.add_argument("--max-steps", type=int, default=400)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    want = set(a.layouts.split(",")) if a.layouts else None
    for e in man:
        if want and e["layout"] not in want:
            continue
        r = run(e, a.max_steps)
        print(e["layout"], json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
