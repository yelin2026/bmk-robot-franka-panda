"""Franka Panda reach model of the reference solution: s5's plan check (robot.kind panda) and s6's torso hint.
Every grasp option of the plan (pre-grasp, grasp, lift TCP poses) and the place (pre-place, place) must be reachable
with the arm IK (bmkgen.kin on the plugin's kinematic URDF, chain <base> -> panda_hand + the TCP) at the layout's
stance(s); PandaOmron also searches the torso lift (0..0.34 m).

Body clearance: the elbow (panda_link4 origin) and the wrist (panda_link6 origin) stay ELBOW_ABOVE_M above the support
the hand works on (an IK constraint: the free IK may fold the elbow into a table top for a low reach). The hand body
(two spheres along the hand z) must stay below a shelf board above (ceiling) and above the support.

Fixed mounts (table / floor): no base jitter (the base cannot move); PandaOmron: JITTER_M on four sides like the R1 Pro
(virtual base joints track to ~3 mm; one bad side tolerated).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from . import panda as P

TIP_CLEAR = 0.006          # top grasp: fingertips above the support
PRE_BACK, PRE_UP, LIFT = 0.10, 0.03, 0.12
PLACE_ABOVE, PRE_PLACE_UP = 0.012, 0.08
MAX_COST = 0.015           # pe + re_deg / 300 (same scale as the R1 Pro / G1 plugins)
SIDE_YAWS = range(-60, 61, 15)
PLACE_YAWS = (0, -30, 30, -60, 60, 90, -90)
JITTER_M = 0.03
N_SEEDS = 10
ELBOW_ABOVE_M = 0.06
HAND_SPHERES = [[P.EE_LINK, [0.0, 0.0, 0.03], 0.06], [P.EE_LINK, [0.0, 0.0, 0.065], 0.045]]   # hand body (hand.stl)
CEIL_CLEAR_M = 0.03

_CH: Dict[str, object] = {}


def chain(urdf_path: str):
    key = f"{P.MOUNT}:{urdf_path}"
    if key not in _CH:
        _CH[key] = P.chain(urdf_path)
    return _CH[key]


def planar_T(x, y, yaw_rad, z=0.0):
    T = np.eye(4)
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1.0]]
    T[:3, 3] = [x, y, z]
    return T


def _frame(ap, cl):
    z = np.asarray(ap, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(cl, float)
    y = y - z * (y @ z)
    n = np.linalg.norm(y)
    if n < 1e-6:
        y = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.9 else np.array([0, 1.0, 0])
        n = np.linalg.norm(y)
    y = y / n
    return np.column_stack([np.cross(y, z), y, z])


def base_T(stance, z: float = 0.0) -> np.ndarray:
    """world pose of the chain base at a stance [x, y, yaw_deg]: fixed mounts = panda_link0 at height z; omron =
    base_link on the floor"""
    return planar_T(stance[0], stance[1], math.radians(stance[2]), 0.0 if P.mobile() else z)


class Solver:
    """batched arm (+ torso lift) IK on the Panda chain"""

    def __init__(self, urdf_path: str):
        from bmkgen import kin
        self.ch = chain(urdf_path)
        self.P = kin.IKParams(iters=150)
        search = {P.TORSO[0]: P.TORSO_RANGE} if P.mobile() else {}
        self.active, self.lo, self.hi = self.ch._active(P.ARM, search, 0.02)
        q0 = P.q_init_arm()
        if P.mobile():
            q0[P.TORSO[0]] = P.TORSO_INIT
        self.q_rest = self.ch.vec(q0)
        known = [self.ch.vec(dict(q0, **P.Q_READY)), self.q_rest,
                 self.ch.vec(dict(q0, **{"panda_joint2": 0.3, "panda_joint4": -1.9, "panda_joint6": 2.2})),
                 self.ch.vec(dict(q0, **{"panda_joint2": 0.6, "panda_joint4": -1.4, "panda_joint6": 2.0}))]
        if P.mobile():
            known += [self.ch.vec(dict(q0, **P.Q_READY, **{P.TORSO[0]: h})) for h in (0.0, 0.17, 0.34)]
        rnd = self.ch._seeds(self.q_rest, self.active, self.lo, self.hi, search, N_SEEDS, 0)
        self.seeds = np.clip(np.vstack([known, rnd]), self.lo, self.hi)
        self.hand_sph = [(l, np.array([*o, 1.0]), r) for l, o, r in HAND_SPHERES]

    def solve(self, Ts: List[np.ndarray], support_z: Optional[float] = None, seeds: Optional[np.ndarray] = None,
              ceiling_z: Optional[float] = None):
        """best IK per chain-base-frame TCP pose: (Q (k, n), cost (k,), pe (k,), re_deg (k,)); support_z / ceiling_z
        in the chain base frame"""
        from bmkgen import kin
        S = self.seeds if seeds is None else seeds
        cons = []
        if support_z is not None:
            for link in ("panda_link4", "panda_link6"):
                cons.append(kin.Constraint("point", lo=float(support_z) + ELBOW_ABOVE_M, link=link, frame="", axis=2,
                                           name=f"{link}_above"))
        k, m = len(Ts), len(S)
        if k == 0:
            return np.zeros((0, self.ch.n)), np.zeros(0), np.zeros(0), np.zeros(0)
        Ta = np.asarray(Ts, float)
        p = np.repeat(Ta[:, :3, 3], m, 0)
        R = np.repeat(Ta[:, :3, :3], m, 0)
        Q0 = np.tile(S, (k, 1))
        Q, pe, re, viol = self.ch.solve_batch(p, R, Q0, self.active, self.lo, self.hi, "pose", cons, self.q_rest, self.P)
        cost = pe + np.degrees(re) / 300.0 + viol + self.hand_batch(Q, support_z, ceiling_z)
        cost = cost.reshape(k, m)
        j = cost.argmin(axis=1)
        idx = np.arange(k) * m + j
        return Q[idx], cost[np.arange(k), j], pe[idx], np.degrees(re[idx])

    def hand_batch(self, Q: np.ndarray, support_z, ceiling_z) -> np.ndarray:
        N = Q.shape[0]
        out = np.zeros(N)
        if support_z is None and ceiling_z is None:
            return out
        frames, _ = self.ch.fk_frames(Q)
        for (link, o, r) in self.hand_sph:
            i, Tf = self.ch.link_frame_index(link)
            po = Tf @ o
            c = (frames[:, i] @ po)[:, :3] if i >= 0 else np.broadcast_to(po[:3], (N, 3))
            if support_z is not None:
                out = np.maximum(out, (support_z + 0.005) - (c[:, 2] - r))
            if ceiling_z is not None:
                out = np.maximum(out, (c[:, 2] + r) - (ceiling_z - CEIL_CLEAR_M))
        return np.maximum(out, 0.0)


def grasp_options(plan: dict, To: np.ndarray, Tb: np.ndarray) -> List[dict]:
    """TCP poses (world and chain-base frame) of every grasp of the plan on the object at To: pre-grasp (PRE_BACK back
    along the approach + PRE_UP), grasp, lift. Side grasps of round objects: approach yaw searched (SIDE_YAWS about
    the direction base -> object); top grasps: both closing directions and the hand turned 90 deg. Top grasps are
    raised until the fingertips clear the support by TIP_CLEAR."""
    support_z = float(To[2, 3]) - float(plan.get("bottom_offset_m") or 0.0)
    ceiling = next((s.get("ceiling_z") for s in plan.get("sites") or [] if s.get("key") == "grasp"), None)
    Tb_inv = np.linalg.inv(Tb)
    to_obj = math.atan2(To[1, 3] - Tb[1, 3], To[0, 3] - Tb[0, 3])
    size = plan.get("size_m") or [0, 0, 0]
    round_ = bool(size[0]) and abs(size[0] - size[1]) < 0.2 * max(size[0], size[1])
    opts, seen = [], set()
    for gi, g in enumerate(plan.get("grasps") or []):
        pw = To[:3, :3] @ np.asarray(g["pos"], float) + To[:3, 3]
        ap = To[:3, :3] @ np.asarray(g["approach"], float)
        ap /= np.linalg.norm(ap)
        cl = To[:3, :3] @ np.asarray(g["closing"], float)
        if ap[2] < -0.3:
            tip = pw + ap * P.FINGER_TIP_BELOW_TCP
            if tip[2] < support_z + TIP_CLEAR:
                pw = pw - ap * (support_z + TIP_CLEAR - tip[2]) / (-ap[2])
        frames = []
        if abs(ap[2]) < 0.5 and round_:
            key = ("round", round(float(pw[2]), 3))
            if key in seen:
                continue
            seen.add(key)
            for d in SIDE_YAWS:
                a = to_obj + math.radians(d)
                apw = np.array([math.cos(a), math.sin(a), 0.0])
                for clw in (np.array([-math.sin(a), math.cos(a), 0.0]), np.array([0, 0, 1.0])):
                    frames.append((d, _frame(apw, clw)))
        else:
            for f in (1.0, -1.0):
                frames.append((0, _frame(ap, cl * f)))
        for d, Rw in frames:
            Tg = np.eye(4)
            Tg[:3, :3], Tg[:3, 3] = Rw, pw
            Tp = Tg.copy()
            Tp[:3, 3] += -Rw[:, 2] * PRE_BACK + np.array([0, 0, PRE_UP])
            Tl = Tg.copy()
            Tl[2, 3] += LIFT
            opts.append({"g": gi, "kind": g.get("kind"), "yaw": d, "Tw": [Tg, Tp, Tl], "Tb": [Tb_inv @ T for T in (Tg, Tp, Tl)],
                         "support_z": support_z, "ceiling_z": ceiling})
    return opts


def _in_base_z(Tb, z):
    return None if z is None else float(z) - float(Tb[2, 3])


def plan_grasp(sv: Solver, plan, To, Tb, prefer=None):
    """lowest-cost grasp option at the chain base pose Tb: (cost, option, q) or None"""
    opts = grasp_options(plan, To, Tb)
    if prefer is not None:
        o = [x for x in opts if (x["g"], x["yaw"]) == prefer[:2]]
        o = [x for x in o if np.allclose(x["Tw"][0][:3, :3], prefer[2], atol=1e-6)] or o
        opts = o or opts
    if not opts:
        return None
    ranked = rank_grasps(sv, opts, Tb)
    return ranked[0] if ranked else None


def rank_grasps(sv: Solver, opts, Tb):
    """grasp options by cost (grasp / pre-grasp / lift poses, worst of the three): [(cost, option, q)]"""
    if not opts:
        return []
    Ts = [T for o in opts for T in o["Tb"]]
    Q, cost, _, _ = sv.solve(Ts, _in_base_z(Tb, opts[0]["support_z"]), ceiling_z=_in_base_z(Tb, opts[0]["ceiling_z"]))
    out = [(float(cost[3 * i: 3 * i + 3].max()), o, Q[3 * i]) for i, o in enumerate(opts)]
    return sorted(out, key=lambda r: r[0])


def place_poses(plan, To_grasp, Tg_world, Tb_grasp, Tb_place, yaw_deg=0.0):
    """TCP poses (world) at the place: the hand keeps its grasp orientation in the base frame, turned by yaw_deg about
    the vertical; the object keeps its offset in the hand; its origin lands PLACE_ABOVE over the target"""
    R_base = Tb_grasp[:3, :3].T @ Tg_world[:3, :3]
    obj_in_tcp = np.linalg.inv(Tg_world) @ To_grasp
    Rz = planar_T(0, 0, math.radians(yaw_deg))[:3, :3]
    Tpl = np.eye(4)
    Tpl[:3, :3] = Rz @ Tb_place[:3, :3] @ R_base
    site = next(s for s in plan["sites"] if s["key"] == "place")
    tgt = np.asarray(site["xyz"], float) + [0, 0, PLACE_ABOVE]
    Tpl[:3, 3] = tgt - Tpl[:3, :3] @ obj_in_tcp[:3, 3]
    Tpp = Tpl.copy()
    Tpp[2, 3] += PRE_PLACE_UP
    return [Tpl, Tpp]


def torso_of(sv: Solver, q) -> List[float]:
    if not P.mobile():
        return []
    d = sv.ch.dict(q)
    return [round(float(d[j]), 4) for j in P.TORSO]


def check(urdf_path: str, plan: dict, To: np.ndarray, jitter_m: float = JITTER_M, max_cost: float = MAX_COST) -> dict:
    """s5 plan check of one pick / place layout: grasp cost at the grasp stance (+ jitter for PandaOmron), then the
    place (yaw options) with the chosen grasp. detail.kind: no_grasp, grasp_reach, grasp_margin, place_reach"""
    sv = Solver(urdf_path)
    site_g = next(s for s in plan["sites"] if s["key"] == "grasp")
    st_g = site_g["stance"]
    zb = float(plan.get("base_z") or 0.0)
    Tb = base_T(st_g, zb)
    out = {"model": "panda_arm_ik", "max_cost": max_cost, "mount": P.MOUNT}
    best = plan_grasp(sv, plan, To, Tb)
    if best is None:
        return {**out, "ok": False, "kind": "no_grasp"}
    c, o, q = best
    out.update(grasp_cost=round(c, 4), grasp=o["g"], grasp_kind=o["kind"], grasp_yaw_deg=o["yaw"],
               torso_grasp=torso_of(sv, q), q_grasp=[round(float(v), 4) for v in q],
               grasp_tcp=[round(float(v), 4) for v in (np.linalg.inv(Tb) @ o["Tw"][0])[:3, 3]])
    if c > max_cost:
        return {**out, "ok": False, "kind": "grasp_reach"}
    jit = []
    if jitter_m and P.mobile():
        yaw = math.radians(st_g[2])
        c_, s_ = math.cos(yaw), math.sin(yaw)
        for dx, dy in ((jitter_m, 0), (-jitter_m, 0), (0, jitter_m), (0, -jitter_m)):
            Tj = base_T([st_g[0] + c_ * dx - s_ * dy, st_g[1] + s_ * dx + c_ * dy, st_g[2]], zb)
            bj = plan_grasp(sv, plan, To, Tj, prefer=(o["g"], o["yaw"], o["Tw"][0][:3, :3]))
            jit.append(round(bj[0], 4) if bj else None)
            if sum(1 for v in jit if v is None or v > max_cost) > 1:
                break
    out["jitter_costs"] = jit
    if sum(1 for v in jit if v is None or v > max_cost) > 1:
        return {**out, "ok": False, "kind": "grasp_margin"}
    site_p = next((s for s in plan["sites"] if s["key"] == "place"), None)
    if site_p is None:                                 # pick_lift: grasp + lift only
        return {**out, "ok": True, "kind": ""}
    Tbp = base_T(site_p["stance"], zb)
    sup_p = None
    if site_p.get("mode", "place") == "place":
        sup_p = float(site_p["xyz"][2]) - float(plan.get("bottom_offset_m") or 0.0) - 0.01
    bestp = None
    Tbp_inv = np.linalg.inv(Tbp)
    for yd in PLACE_YAWS:
        Tw = place_poses(plan, To, o["Tw"][0], Tb, Tbp, yd)
        Q, cost, _, _ = sv.solve([Tbp_inv @ T for T in Tw], _in_base_z(Tbp, sup_p),
                                 ceiling_z=_in_base_z(Tbp, site_p.get("ceiling_z")))
        cp = float(cost.max())
        if bestp is None or cp < bestp[0]:
            bestp = (cp, yd, Q[0])
        if bestp[0] <= max_cost:
            break
    out.update(place_cost=round(bestp[0], 4), place_yaw_deg=bestp[1], torso_place=torso_of(sv, bestp[2]),
               q_place=[round(float(v), 4) for v in bestp[2]])
    if bestp[0] > max_cost:
        return {**out, "ok": False, "kind": "place_reach"}
    return {**out, "ok": True, "kind": ""}
