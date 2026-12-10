"""Reference-solution policy server for the Franka Panda + Franka Hand (evaluate_sim_bmk tools/panda/run_episode.py
--truth): executes the plan of one layout (panda_task.py, <layout>_plan_panda.json) from ground truth. Not a policy: it
only proves that a layout + assets + judge chain is solvable by the Panda.

  python3 bmk_robot_franka_panda/oracle_server.py --plan <plan_panda.json> --port 24610 [--policy oracle] [--log f.jsonl]

Policies: oracle | stand_still (hold the start posture) | declare_done (claims done at once) | flail (arm sweeps).
Sequence (the scripted pick / place of robosuite / LIBERO demos: pre-grasp back along the approach, straight in, close,
lift, over the target, down, release, up; the hand-object transform measured after the lift):
  nav       PandaOmron only: base rows along the plan route (or straight) to the stance
  grasp     grasp options of the plan x the object pose now (panda_reach.grasp_options) -> lowest-cost arm (+ torso)
            IK (panda_reach.Solver, the s5 plan check model); transit to the pre-grasp (up, across, down: IK per 1 cm), straight in,
            close, straight up LIFT
  pick      pick_lift: hold the lifted object (the judge ends the episode)
  carry     PandaOmron before every drive: arm tucked over the chassis (TUCK_TCP), empty or holding
  place     object over the target + PRE_PLACE_UP (yaw options), straight down to PLACE_ABOVE, open, straight up, home
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

PLUGIN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # this plugin repo
# create_bmk checkout (bmkgen.kin): BMKGEN_CODE, else the repo this plugin is a submodule of (<create_bmk>/robots/<repo>)
ROOT = os.environ.get("BMKGEN_CODE") or os.path.dirname(os.path.dirname(PLUGIN_ROOT))
sys.path[:0] = [PLUGIN_ROOT, ROOT]

from bmk_robot_franka_panda import panda as P  # noqa: E402

CTRL_HZ = 30.0
STEP_M = 0.01                     # straight segments: IK every STEP_M
SPEED = {"arm": 0.8, "straight": 0.10, "transit": 0.25}   # rad/s of the largest joint move, m/s of tool moves
GRASP_TRIES = 8                    # grasp options (by pose cost) whose straight approach / lift paths are checked
PATH_TOL = 0.01                    # straight-path IK error budget (m + deg/300)
TRANSIT_UP = 0.05                  # transit: hand this much above the higher end point
TRANSIT_TOL = 0.01                 # transit IK error budget (m + deg/300) before falling back to a joint move
CLOSE_S, RELEASE_S = 1.0, 0.7
UP = 0.10                         # m up after the release
NAV_TOL = (0.03, 3.0)             # m, deg
NAV_V, NAV_W = 0.4, 45.0          # m/s, deg/s (empty hand)
NAV_V_CARRY, NAV_W_CARRY = 0.2, 25.0
TUCK_TCP = [0.10, 0.0, 1.15]      # PandaOmron: TCP while driving, base_link frame: every arm joint stays inside the
                                  # chassis front (0.15 m). The init posture (TCP 0.46 m ahead at 1.06 m) hit the
                                  # store shelves on 9 of 20 routes (12-10: s5 routes the chassis, not the arm)
CLOSED_MIN_Q = 0.004              # finger 1 below this after the close: nothing in the hand
MAX_GRASP_TRIES = 2


def qmat(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_T(p7):
    T = np.eye(4)
    T[:3, :3] = qmat(*p7[3:7])
    T[:3, 3] = p7[:3]
    return T


def _rotvec(Rm):
    c = max(-1.0, min(1.0, (np.trace(Rm) - 1) / 2))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if math.pi - th < 1e-6:                 # 180 deg: axis from the symmetric part
        ax = np.sqrt(np.maximum((np.diag(Rm) + 1) / 2, 0))
        i = int(np.argmax(ax))
        ax[(i + 1) % 3] *= math.copysign(1, Rm[i, (i + 1) % 3] + Rm[(i + 1) % 3, i])
        ax[(i + 2) % 3] *= math.copysign(1, Rm[i, (i + 2) % 3] + Rm[(i + 2) % 3, i])
        return ax / np.linalg.norm(ax) * th
    return np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) * th / (2 * math.sin(th))


def _rotmat(rv):
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


class Oracle:
    def __init__(self, plan, log, policy="oracle"):
        self.p, self.logf, self.policy = plan, log, policy
        self.queue, self.steps, self.k = [], [], 0
        self.phase = "start"
        self.sv = None
        self.qcmd = None
        self.grasp = None            # chosen grasp option
        self.tries = 0

    def log(self, msg, **kv):
        print(f"[ORACLE] {msg}", flush=True)
        if self.logf:
            self.logf.write(json.dumps({"t": time.time(), "phase": self.phase, "msg": msg, **kv}, default=str) + "\n")
            self.logf.flush()

    # ------------------------------------------------------------------ obs helpers
    def qnow(self, obs):
        return {n: float(v) for n, v in zip(obs["joint_names"], obs["q"])}

    def Tbase(self, obs):
        return pose_T(obs["base_link_pose"])

    def obj_T(self, obs):
        return pose_T(obs["truth"]["objects"][self.p["obj"]])

    def chain_q(self, q):
        return {k: q[k] for k in P.chain_joints()}

    def tcp_base(self, q):
        return self.sv.ch.fk(self.sv.ch.vec(dict(self.sv.ch.dict(self.sv.q_rest), **q)))

    # ------------------------------------------------------------------ rows
    def emit_joints(self, q_to, speed=None, min_s=0.4):
        keys = sorted(q_to)
        a = np.array([self.qcmd.get(k, q_to[k]) for k in keys])
        b = np.array([q_to[k] for k in keys])
        dur = max(min_s, float(np.abs(b - a).max()) / (speed or SPEED["arm"]))
        n = max(1, int(round(dur * CTRL_HZ)))
        rows = []
        for i in range(1, n + 1):
            s = i / n
            s = 3 * s * s - 2 * s ** 3
            rows.append((a + (b - a) * s).tolist())
        self.qcmd.update(q_to)
        return {"joint_names": keys, "q": rows}

    def hand(self, closure, dur):
        q = {j: P.FINGER_OPEN + (P.FINGER_CLOSED - P.FINGER_OPEN) * closure for j in P.FINGERS}
        return self.emit_joints(q, speed=10.0, min_s=dur)

    def ik_local(self, Tb, q_prev):
        q, pe, re = self.sv.ch.ik(Tb, q0=dict(self.sv.ch.dict(self.sv.q_rest), **q_prev), joints=P.ARM, mode="pose",
                                  w_rot=0.3, n_seeds=1)
        return {k: q[k] for k in P.chain_joints()}, pe, math.degrees(re)

    def straight(self, Tb_from, Tb_to, q0):
        d = float(np.linalg.norm(Tb_to[:3, 3] - Tb_from[:3, 3]))
        n = max(1, int(math.ceil(d / STEP_M)))
        qs, q, worst = [], dict(q0), 0.0
        for i in range(1, n + 1):
            T = Tb_to.copy()
            T[:3, 3] = Tb_from[:3, 3] + (Tb_to[:3, 3] - Tb_from[:3, 3]) * (i / n)
            q, pe, re = self.ik_local(T, q)
            worst = max(worst, pe + re / 300.0)
            qs.append(q)
        return qs, worst, d

    def transit(self, q_from, T_to, ceiling_b=None):
        """tool path to T_to (chain base frame) that keeps the hand high: up to a safe height, across (orientation
        slerped), down. A joint-space move from the init posture to a far pre-grasp sweeps the forearm / hand low over
        the table (12-10 accept: L5 cube knocked off the table on the way). None when the IK path is not clean."""
        T0 = self.tcp_base(q_from)
        z = max(T0[2, 3], T_to[2, 3]) + TRANSIT_UP
        if ceiling_b is not None:
            z = min(z, ceiling_b - 0.06)
        z = max(z, T0[2, 3], T_to[2, 3])
        A, B = T0.copy(), T_to.copy()
        A[2, 3], B[2, 3] = z, z
        R0, R1 = T0[:3, :3], T_to[:3, :3]
        rv = _rotvec(R0.T @ R1)
        segs = [(T0, A, False), (A, B, True), (B, T_to, False)]
        qs, q, worst, dist = [], dict(q_from), 0.0, 0.0
        for Ta, Tb_, rot in segs:
            d = float(np.linalg.norm(Tb_[:3, 3] - Ta[:3, 3]))
            n = max(1, int(math.ceil(max(d / STEP_M, (np.linalg.norm(rv) / math.radians(3)) if rot else 0))))
            for i in range(1, n + 1):
                u = i / n
                T = np.eye(4)
                T[:3, :3] = (R0 @ _rotmat(rv * u)) if rot else Tb_[:3, :3]
                T[:3, 3] = Ta[:3, 3] + (Tb_[:3, 3] - Ta[:3, 3]) * u
                q, pe, re = self.ik_local(T, q)
                worst = max(worst, pe + re / 300.0)
                qs.append(q)
            dist += d
        if worst > TRANSIT_TOL:
            return None
        return qs, worst, dist

    def emit_path(self, qs, dist_m, speed=None):
        keys = sorted(qs[0])
        dur = max(0.5, dist_m / (speed or SPEED["straight"]))
        n = max(len(qs), int(round(dur * CTRL_HZ)))
        rows = []
        for i in range(1, n + 1):
            f = i / n * (len(qs) - 1)
            j = min(int(f), len(qs) - 2) if len(qs) > 1 else 0
            u = f - j if len(qs) > 1 else 1.0
            a, b = qs[j], qs[min(j + 1, len(qs) - 1)]
            rows.append([a[k] + (b[k] - a[k]) * u for k in keys])
        self.qcmd.update(qs[-1])
        return {"joint_names": keys, "q": rows}

    def base_rows(self, obs, stance, route=None, v=NAV_V, w_deg=NAV_W):
        # route waypoints: position only, heading = direction of travel (nose first: the Omron tail, 0.55 m behind
        # the base origin, trails on the cleared path; the s5 blended yaws swung it into the shelves, 12-10)
        pts = [[float(w[0]), float(w[1])] for w in (route or [])] + [list(map(float, stance))]
        cur0 = obs["base_pose"]
        pts = [w for i, w in enumerate(pts) if len(w) == 3 or math.hypot(w[0] - (pts[i - 1][0] if i else cur0[0]),
                                                                         w[1] - (pts[i - 1][1] if i else cur0[1])) > 0.02]
        cur = list(obs["base_pose"])
        rows = []
        for w in pts:
            if len(w) == 2:
                w = [w[0], w[1], math.degrees(math.atan2(w[1] - cur[1], w[0] - cur[0]))]
            d = math.hypot(w[0] - cur[0], w[1] - cur[1])
            dyaw = wrap_deg(w[2] - cur[2])
            n = max(1, int(math.ceil(max(d / v, abs(dyaw) / w_deg) * CTRL_HZ)))
            for i in range(1, n + 1):
                s = i / n
                rows.append([cur[0] + (w[0] - cur[0]) * s, cur[1] + (w[1] - cur[1]) * s, cur[2] + dyaw * s])
            cur = [w[0], w[1], cur[2] + dyaw]
        return rows

    # ------------------------------------------------------------------ phases
    def build(self):
        steps = []
        sites = {s["key"]: s for s in self.p.get("sites") or []}
        if self.policy == "nav_only":      # debug sub-test: the base legs alone (arm tucked)
            return [("carry", None)] + [("nav", sites[k]) for k in ("grasp", "place") if k in sites] + [("hold", None)]
        if P.mobile():
            steps += [("carry", None), ("nav", sites["grasp"])]
        steps.append(("grasp", sites["grasp"]))
        if self.p.get("kind") == "pick_place":
            pl = sites["place"]
            if P.mobile() and (math.hypot(pl["stance"][0] - sites["grasp"]["stance"][0],
                                          pl["stance"][1] - sites["grasp"]["stance"][1]) > NAV_TOL[0]
                               or abs(wrap_deg(pl["stance"][2] - sites["grasp"]["stance"][2])) > NAV_TOL[1]):
                steps += [("carry", None), ("nav", pl)]
            steps.append(("place", pl))
        steps.append(("hold", None))
        return steps

    def do_grasp(self, obs):
        from bmk_robot_franka_panda import panda_reach as R
        To, Tb = self.obj_T(obs), self.Tbase(obs)
        ranked = R.rank_grasps(self.sv, R.grasp_options(self.p, To, Tb), Tb)
        if not ranked:
            raise RuntimeError("no grasp option")
        # the pose costs alone miss a straight approach / lift the 7-dof IK cannot follow (12-10 accept: table_plc L15,
        # approach error 4 cm, fingers closed on nothing, the retry grasped the cube tilted): check the paths, take the
        # first option whose straight segments track within PATH_TOL, else the cheapest
        pick = None
        for c, o, q in ranked[:GRASP_TRIES]:
            Tg_b, Tp_b, Tl_b = o["Tb"]
            Qp, cp, _, _ = self.sv.solve([Tp_b], R._in_base_z(Tb, o["support_z"]), seeds=np.vstack([q, self.sv.seeds]),
                                         ceiling_z=R._in_base_z(Tb, o["ceiling_z"]))
            q_pre = {k: float(v) for k, v in self.sv.ch.dict(Qp[0]).items() if k in P.chain_joints()}
            _, wa, _ = self.straight(Tp_b, Tg_b, q_pre)
            _, wl, _ = self.straight(Tg_b, Tl_b, self.straight(Tp_b, Tg_b, q_pre)[0][-1])
            cand = (c, o, q, q_pre, float(cp[0]), max(wa, wl))
            if pick is None or cand[5] < pick[5] - 1e-9 and pick[5] > PATH_TOL:
                pick = cand
            if max(wa, wl) <= PATH_TOL:
                pick = cand
                break
        c, o, q, q_pre, cpre, wpath = pick
        self.grasp = o
        qd = self.sv.ch.dict(q)
        Tg_b, Tp_b, Tl_b = o["Tb"]
        self.log(f"grasp g{o['g']} {o['kind']} yaw {o['yaw']}: cost {c:.4f}, pre {cpre:.4f}, path {wpath:.4f} "
                 f"(of {len(ranked)} options); obj {np.round(To[:3, 3], 3).tolist()}")
        out = [self.hand(0.0, 0.3)]
        tr = self.transit(self.chain_q(self.qnow(obs)), Tp_b, R._in_base_z(Tb, o.get("ceiling_z")))
        if tr is not None:
            out.append(self.emit_path(tr[0], tr[2], speed=SPEED["transit"]))
            q_pre = tr[0][-1]
            self.log(f"transit to pre-grasp: {tr[2]:.2f} m, worst {tr[1]:.4f}")
        else:
            out.append(self.emit_joints(q_pre))
            self.log("transit to pre-grasp: IK path not clean, joint move")
        qs, w1, d1 = self.straight(Tp_b, Tg_b, q_pre)
        out.append(self.emit_path(qs, d1))
        out.append(self.hand(1.0, CLOSE_S))
        qs2, w2, d2 = self.straight(Tg_b, Tl_b, qs[-1])
        out.append({"check_grip": True})
        out.append(self.emit_path(qs2, d2))
        self.log(f"approach worst {w1:.4f}, lift worst {w2:.4f}; grasp q {[round(v, 3) for v in qd.values()]}")
        return out

    def do_carry(self, obs):
        """PandaOmron: arm tucked over the chassis before driving, empty or holding (same hand orientation, torso
        searched)"""
        q = self.qnow(obs)
        Tt = self.tcp_base(self.chain_q(q))
        if np.linalg.norm(Tt[:3, 3] - TUCK_TCP) < 0.02:
            return []
        best = None
        for yd in (0, 30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180):    # hand turned about the vertical: the
            T = Tt.copy()                                                       # held object only spins in place
            c, s_ = math.cos(math.radians(yd)), math.sin(math.radians(yd))
            T[:3, :3] = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]) @ Tt[:3, :3]
            T[:3, 3] = TUCK_TCP
            qc, pe, re = self.sv.ch.ik(T, q0=dict(self.sv.ch.dict(self.sv.q_rest), **self.chain_q(q)), joints=P.ARM,
                                       extra_search={P.TORSO[0]: P.TORSO_RANGE}, mode="pose", n_seeds=12)
            if best is None or pe + re / 3 < best[1] + best[2] / 3:
                best = (qc, pe, re, yd)
            if pe < 0.005 and re < math.radians(2):
                break
        qc, pe, re, yd = best
        self.log(f"carry: tuck, hand yaw {yd:+d}: ik pe {pe:.3f} re {math.degrees(re):.1f}")
        return [self.emit_joints({k: qc[k] for k in P.chain_joints()}, speed=0.5)]

    def do_place(self, obs, site):
        from bmk_robot_franka_panda import panda_reach as R
        q = self.chain_q(self.qnow(obs))
        Tb = self.Tbase(obs)
        Tt_w = Tb @ self.tcp_base(q)
        To = self.obj_T(obs)
        sup = float(site["xyz"][2]) - float(self.p.get("bottom_offset_m") or 0.0) - 0.01
        best = None
        Tbi = np.linalg.inv(Tb)
        for yd in R.PLACE_YAWS:
            Tpl, Tpp = R.place_poses(self.p, To, Tt_w, Tb, Tb, yd)
            Q, cost, _, _ = self.sv.solve([Tbi @ Tpl, Tbi @ Tpp], R._in_base_z(Tb, sup),
                                          seeds=np.vstack([self.sv.ch.vec(dict(self.sv.ch.dict(self.sv.q_rest), **q)),
                                                           self.sv.seeds]),
                                          ceiling_z=R._in_base_z(Tb, site.get("ceiling_z")))
            cmax = float(cost.max())
            if best is None or cmax < best[0]:
                best = (cmax, yd, Tbi @ Tpl, Tbi @ Tpp, Q[1])
            if cmax <= R.MAX_COST:
                break
        c, yd, Tpl_b, Tpp_b, qpp = best
        self.log(f"place yaw {yd}: cost {c:.4f}; target {np.round(site['xyz'], 3).tolist()}")
        q_pp = {k: float(v) for k, v in self.sv.ch.dict(qpp).items() if k in P.chain_joints()}
        tr = self.transit(q, Tpp_b, R._in_base_z(Tb, site.get("ceiling_z")))
        if tr is not None:
            out = [self.emit_path(tr[0], tr[2], speed=SPEED["transit"] * 0.6)]
            q_pp = tr[0][-1]
            self.log(f"transit to pre-place: {tr[2]:.2f} m, worst {tr[1]:.4f}")
        else:
            out = [self.emit_joints(q_pp, speed=0.6)]
            self.log("transit to pre-place: IK path not clean, joint move")
        qs, w1, d1 = self.straight(Tpp_b, Tpl_b, q_pp)
        out.append(self.emit_path(qs, d1))
        out.append(self.hand(0.0, RELEASE_S))
        Tup = Tpl_b.copy()
        Tup[2, 3] += UP
        qs2, w2, d2 = self.straight(Tpl_b, Tup, qs[-1])
        out.append(self.emit_path(qs2, d2))
        out.append(self.emit_joints(dict(self.home), speed=0.6))
        self.log(f"place down worst {w1:.4f}, up worst {w2:.4f}")
        return out

    def step(self, obs):
        if self.sv is None:
            from bmk_robot_franka_panda import panda_reach as R
            P.set_mount(self.p.get("mount") or "table")
            self.sv = R.Solver(P.urdf_local())
            q = self.qnow(obs)
            self.qcmd = {k: q[k] for k in P.chain_joints() + list(P.FINGERS) if k in q}
            self.home = self.chain_q(q)
            self.steps = self.build()
            fk = obs["base_link_pose"]
            Tt = pose_T(fk) @ self.tcp_base(self.home)
            hand = pose_T(obs["ee_pose"]["right"]) @ P.tool_offset()
            self.log(f"plan {self.p.get('task_id')} {self.p.get('layout')} ({P.MOUNT}): {[s[0] for s in self.steps]}; "
                     f"fk vs sim TCP {np.linalg.norm(Tt[:3, 3] - hand[:3, 3]) * 1000:.1f} mm")
        while True:
            if self.queue:
                a = self.queue.pop(0)
                if a.get("check_grip"):
                    fq = self.qnow(obs).get(P.GRIP_JOINT, 0.0)
                    if fq < CLOSED_MIN_Q:
                        self.tries += 1
                        self.log(f"grip check: finger {fq:.4f} m, nothing in the hand (try {self.tries})")
                        self.queue = []
                        if self.tries < MAX_GRASP_TRIES:
                            self.queue = [self.hand(0.0, 0.4), self.emit_joints(dict(self.home))]
                            self.k = next(i for i, s in enumerate(self.steps) if s[0] == "grasp")
                        else:
                            self.steps, self.k = [("hold", None)], 0
                    else:
                        self.log(f"grip check: finger {fq:.4f} m, holding")
                    continue
                return a
            if self.k >= len(self.steps):
                return {}
            kind, arg = self.steps[self.k]
            self.phase = kind
            if kind == "nav":
                b = obs["base_pose"]
                st = arg["stance"]
                if math.hypot(st[0] - b[0], st[1] - b[1]) < NAV_TOL[0] and abs(wrap_deg(st[2] - b[2])) < NAV_TOL[1]:
                    self.log(f"at {arg['key']} stance: {np.round(b, 3).tolist()}")
                    self.k += 1
                    continue
                tries = getattr(self, "_nav_tries", {})
                if tries.get(arg["key"]):
                    self.log(f"nav to {arg['key']} try {tries[arg['key']]}: reached {np.round(b, 3).tolist()} "
                             f"(goal {np.round(st, 3).tolist()})")
                tries[arg["key"]] = tries.get(arg["key"], 0) + 1
                self._nav_tries = tries
                if tries[arg["key"]] > 4:
                    self.log(f"nav to {arg['key']}: still {np.round(b, 3).tolist()} vs {st} after 4 tries, going on")
                    self.k += 1
                    continue
                carrying = self.grasp is not None
                rows = self.base_rows(obs, st, arg.get("route") if tries[arg["key"]] == 1 else None,
                                      NAV_V_CARRY if carrying else NAV_V, NAV_W_CARRY if carrying else NAV_W)
                rows += [rows[-1]] * int(0.5 * CTRL_HZ)
                self.queue.append({"base": rows})
                continue
            self.k += 1
            if kind == "grasp":
                self.queue += self.do_grasp(obs)
            elif kind == "carry":
                nxt = self.steps[self.k][1] if self.k < len(self.steps) and self.steps[self.k][0] == "nav" else None
                b = obs["base_pose"]
                if nxt is None or (math.hypot(nxt["stance"][0] - b[0], nxt["stance"][1] - b[1]) >= NAV_TOL[0]
                                   or abs(wrap_deg(nxt["stance"][2] - b[2])) >= NAV_TOL[1]):
                    self.queue += self.do_carry(obs)      # only before a drive (at the stance already: no tuck)
            elif kind == "place":
                self.queue += self.do_place(obs, arg)
            elif kind == "hold":
                self.k -= 1
                return {}

    def act(self, obs):
        if self.policy == "stand_still":
            return {}
        if self.policy == "declare_done":
            return {"done": True}
        if self.policy == "flail":
            t = float(obs["t"])
            names = ["panda_joint1", "panda_joint2", "panda_joint4"]
            row = [0.8 * math.sin(0.9 * t), -0.4 + 0.3 * math.sin(1.1 * t), -2.2 + 0.4 * math.sin(1.3 * t)]
            return {"joint_names": names, "q": [row]}
        try:
            return self.step(obs)
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log(f"oracle error: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            self.policy = "stand_still"
            return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--port", type=int, default=24610)
    ap.add_argument("--policy", default="oracle", choices=["oracle", "stand_still", "declare_done", "flail", "nav_only"])
    ap.add_argument("--log", default="")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    plan["_path"] = os.path.abspath(a.plan)
    if plan.get("error") and a.policy == "oracle":
        print(f"[ORACLE] plan error: {plan['error']}", flush=True)
        sys.exit(2)
    import msgpack
    from websockets.sync.server import serve
    logf = open(a.log, "a") if a.log else None

    def handler(ws):
        o = Oracle(plan, logf, a.policy)
        for msg in ws:
            ws.send(msgpack.packb(o.act(msgpack.unpackb(msg, raw=False)), use_bin_type=True))

    with serve(handler, "0.0.0.0", a.port, max_size=None) as server:
        print(f"[ORACLE] listening on :{a.port} ({a.policy}, {plan.get('task_id')} {plan.get('layout')})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
