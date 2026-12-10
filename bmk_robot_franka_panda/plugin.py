"""create_bmk robot plugin `franka_panda`: Franka Emika Panda + Franka Hand, three mounts (bmk_robot_franka_panda/panda.py):

    robot: {preset: panda_table}     # LIBERO-style table mount: arm base on the work surface, fixed
    robot: {preset: panda_floor}     # floor pedestal next to the work surface, fixed
    robot: {preset: panda_omron}     # robosuite / RoboCasa PandaOmron: Omron mobile base + torso lift (holonomic)
    robot: {preset: panda_table, mount: floor}     # same as panda_floor (robot.mount overrides the preset's mount)

The hooks are documented in create_bmk bmkgen/robot_api.py; the runner / manifest / plan contract is docs/PANDA.md.
Episodes run on evaluate_sim_bmk's Panda runner (tools/panda/run_episode.py); tools/panda_accept.py is the s7-s9
equivalent (as tools/r1_accept.py of the Galaxea R1 Pro plugin).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Optional

from bmkgen.robot_api import RobotPlugin

from . import panda as P
from . import panda_layouts

_BASE = {"kind": "panda", "sim": "panda_isaac", "urdf": "", "hand": "gripper"}
PRESETS = {
    "panda_table": dict(_BASE, mount="table", mobile=False),
    "panda_floor": dict(_BASE, mount="floor", mobile=False),
    "panda_omron": dict(_BASE, mount="omron", mobile=True),
}


NAV_RADIUS_OMRON = 0.45       # s5 nav legs (see s5_setup)


class FrankaPanda(RobotPlugin):
    name = "franka_panda"
    presets = PRESETS
    kinds = ("panda",)
    sim_backends = {"panda_isaac": ("s6_build",)}
    # PandaOmron place_on between two surfaces: create_bmk g1_layouts.s_place_on with the PandaOmron stance geometry
    stance_geom = {"panda": panda_layouts.GEOM_OMRON}
    # the Panda layouts (fixed mounts: stance = the mount at the surface edge) replace the core samplers of these kinds
    s5_samplers = panda_layouts.SAMPLERS
    oracle_server = "bmk_robot_franka_panda/oracle_server.py"
    episode_script = "tools/panda_episode.sh"

    # ------------------------------------------------------------------ project
    @staticmethod
    def _mount(robot) -> str:
        return P.set_mount(P.mount_of(robot))

    def expand_robot(self, robot: dict) -> dict:
        m = P.mount_of(robot)
        robot["mount"] = m
        robot["mobile"] = m == "omron"
        robot["hand"] = "gripper"
        robot["end_effector"] = "franka_hand"
        robot.setdefault("id", f"franka_panda_{m}")
        robot.setdefault("platform", f"franka_panda_{m}")
        robot.setdefault("usd", "{assets_root}/" + P.USD_REL[m])
        return robot

    def finalize_project(self, d: dict) -> dict:
        r = d.get("robot") or {}
        if r.get("kind") == "panda":
            d["robot"] = self.expand_robot(dict(r))
            self._mount(d["robot"])
        return d

    def uses_stance_samplers(self, robot) -> bool:
        return True

    # ------------------------------------------------------------------ s1b
    def s1b_rig(self, ctx, card, cfg) -> Optional[dict]:
        """Franka Hand rig of physics_tests: both prismatic fingers driven (no mimic in the USD), open at the upper limit
        0.04 m, closed at 0; robot pinned at panda_link0. Link paths below the robot root: P.link_path"""
        self._mount(ctx.p.robot)
        usd = (card.usd if card is not None and card.usd else None) or ctx.p.robot.get("usd", "")
        force = float(cfg.get("gripper_force") or P.FINGER_FORCE)
        return {"usd": ctx.ctr(usd), "arm": "right", "drive_joints": list(P.FINGERS),
                "base_link": P.link_path(P.EE_LINK), "center_offset": P.tool_offset().ravel().tolist(),
                "pad_links": [P.link_path("panda_leftfinger"), P.link_path("panda_rightfinger")],
                "robot_base_link": P.link_path(P.ARM_BASE_LINK), "max_width_m": P.MAX_WIDTH_M,
                "drive_max_force": force, "q_open": P.FINGER_OPEN, "q_closed": P.FINGER_CLOSED, "closed_tol": 0.002,
                "finger_v": 0.2,
                "keep_link_xforms": True,     # links nested below their parent link (Isaac importer): see physics_tests
                # rig-only layer (tools/build_panda_rig_layer.py): joint4 limit covers the all-zero arm, arm / base
                # colliders off (at q = 0 the arm stands above the hand: top grasps put it into the table)
                "physics_layer": f"robots:bmk_robot_franka_panda/data/{os.path.basename(P.usd_rel())[:-5]}_s1b_rig.usda"}

    # ------------------------------------------------------------------ s3
    s3_check_usd_z = False          # fixed mounts sit at the surface top / pedestal; PandaOmron base on virtual joints

    def s3_default_urdf(self, robot) -> str:
        self._mount(robot)
        return P.urdf_local()

    def s3_urdf_ref(self, robot) -> str:
        self._mount(robot)
        return P.urdf_pkg()

    def s3_profile(self, ctx, robot, urdf) -> Optional[dict]:
        self._mount(robot)
        return P.profile(urdf)

    def s3_base(self, ctx, robot, card, src) -> None:
        m = self._mount(robot)
        card.mobile = m == "omron"
        card.base = "holonomic" if m == "omron" else "fixed"
        card.base_height_m = float(robot.get("base_height_m", P.OMRON_SUPPORT_Z if m == "omron" else 0.0))
        fp = P.footprint()
        card.footprint_radius_m = float(robot.get("footprint_radius_m", round(math.hypot(max(fp[0], fp[1]), fp[2]), 3)))
        src.update(mobile="code", base="code", base_height_m="code", footprint_radius_m="code")

    def s3_gripper(self, ctx, robot, side, g):
        """Franka Hand: 2 x 0.04 m stroke; the limit is an object width, s1 subtracts GRASP_MARGIN_M: add it back"""
        from bmkgen import rules
        from bmkgen.schema import Gripper
        wmax = round(P.MAX_WIDTH_M + rules.GRASP_MARGIN_M, 4)
        gr = Gripper(kind="parallel", joints=g["joints"], max_width_m=wmax, min_width_m=0.0, max_force_n=P.FINGER_FORCE,
                     finger_length_m=0.054, source="bmk_robot_franka_panda/panda.py (franka_description, Franka Hand)")
        return gr, {"max_width_m": wmax, "pads": [], "command": g.get("command"), "measure": {}}

    def s3_control(self, ctx, robot, prof, usd_z) -> Optional[dict]:
        self._mount(robot)
        return dict(P.control(), init_state=prof.get("init", {}), platform=robot.get("platform"),
                    fingers=list(P.FINGERS), gripper_command={s: g.get("command") for s, g in prof["grippers"].items()},
                    base={"footprint_m": list(P.footprint()), "footprint_note": "front, back, half width",
                          "usd_root_z": usd_z})

    def s3_fk_note(self, robot) -> Optional[str]:
        return ("Panda kinematic URDF from franka_description panda_arm_hand.urdf (+ robosuite Omron base frames for "
                "PandaOmron) and the franka_ros TCP 0.1034 m; the robot USD is imported from the same URDF")

    def s3_spec_sheet(self, ctx, robot, card) -> None:
        self._mount(robot)
        f, b, hw = P.footprint()                                   # core nav.footprint_from_card: [front, back, WIDTH]
        card.spec_sheet["footprint_m"] = [f, b, 2 * hw]            # (12-10: the half width went in, s5 routed a 0.25 m
                                                                   # wide Omron)
        card.spec_sheet["mount"] = P.MOUNT

    # ------------------------------------------------------------------ s5
    def s5_setup(self, w) -> None:
        """the reference solution's arm (+ torso) IK on the Panda URDF (panda_reach.check); fixed mounts: the stance is
        the mount (panda_layouts), no IRM / genie expand / drive clearance"""
        from bmkgen import rules
        m = self._mount(w.ctx.p.robot)
        w.plan_model = "panda"
        w.cfg.update(verify_expand=False, irm=False, drive_clearance=False)
        if m == "omron":
            g = panda_layouts.GEOM_OMRON
            w.stance_dist = (round(max(w.fp.front + rules.ROBOT_START_CLEARANCE_M, g["EDGE_MIN_M"]), 3), g["EDGE_MAX_M"])
            w.zone_r = (w.stance_dist[0] + 0.05, max(g["ITEM_X"][1], w.stance_dist[0] + 0.10))
            # nav legs: the core A* erodes the map by a circle (G2: 0.37 m). The Omron origin sits near its front, the
            # chassis reaches 0.55 m back (far corner 0.60 m): with 0.37 m routes the tail hit the shelves on 9 of 20
            # mov layouts (12-10). 0.60 m leaves no stance next to a counter (s5 0/20): NAV_RADIUS_OMRON, and the
            # oracle drives nose first along the route (the tail trails on the cleared path)
            w.nav_radius = max(float(w.nav_radius), NAV_RADIUS_OMRON)
        w.ctx.log(f"[s5] plan check: Panda arm IK (franka_panda panda_reach.py), mount {m}, nav radius {w.nav_radius}")

    def s5_plan_check(self, w, task, L) -> Optional[dict]:
        from . import panda_reach, panda_task
        self._mount(w.ctx.p.robot)
        model = "panda_arm_ik"
        try:
            p = panda_task.plan(task, L, w.metas(), w.meta)
            if p.get("error"):
                unsupported = task.template not in panda_task.PLAN_TEMPLATES + panda_task.PICK_TEMPLATES
                ok = unsupported and not w.cfg.get("reject_unsupported")
                return {"ok": bool(ok), "detail": {"model": model, "plannable": False,
                                                   "kind": "unsupported" if unsupported else "no_grasp",
                                                   "unsupported": unsupported, "error": p["error"][:300]}}
            pl = next(x for x in L.placements if x.prim == p["obj_prim"])
            To = panda_reach.planar_T(pl.xyz[0], pl.xyz[1], math.radians(pl.yaw_deg), pl.xyz[2])
            r = panda_reach.check(w.card.urdf, p, To, jitter_m=float(w.cfg.get("panda_jitter_m", panda_reach.JITTER_M)))
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "detail": {"model": model, "plannable": False, "kind": "crash",
                                            "unsupported": False, "error": f"{type(e).__name__}: {e}"[:300]}}
        return {"ok": bool(r["ok"]), "detail": {**r, "plannable": bool(r["ok"]), "unsupported": False, "error": ""}}

    # ------------------------------------------------------------------ s6
    def s6_build(self, ctx, tasks, keep, scene, assets, card, errors) -> Optional[dict]:
        """one task USD per layout for evaluate_sim_bmk's Panda runner + manifest_panda.json + reference-solution plans
        (panda_task.py, docs/PANDA.md); episodes run through tools/panda_accept.py"""
        from . import panda_task
        self._mount(ctx.p.robot)
        man = panda_task.build_all(ctx, tasks, keep, scene, assets, card)
        subprocess.run(["chmod", "-R", "a+rwX", str(ctx.out)], check=False)
        for k, v in errors.items():
            ctx.review.add(f"s6.{k}", "s6_build", f"layout not built: {v}", source="code")
        bad = [m["task"] for m in man if json.loads(Path(m["plan"]).read_text()).get("error")]
        ctx.log(f"[s6] {len(man)} Panda ({P.MOUNT}) task USDs for {sum(1 for t in tasks if keep[t.task_id])} specs; "
                f"{len(errors)} layouts failed; {len(bad)} without a reference-solution plan")
        return {"ok": bool(man), "panda_tasks": len(man), "failed": errors, "no_plan": bad,
                "tasks": [m["task"] for m in man]}

    # ------------------------------------------------------------------ export
    def export(self, project_path: str, task_id: str, **kw) -> dict:
        from bmkgen.pipeline import Project
        from . import panda_export
        self._mount(Project.load(project_path).robot)
        return panda_export.build(project_path, task_id, **kw)


PLUGIN = FrankaPanda()
