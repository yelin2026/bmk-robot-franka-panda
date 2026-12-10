"""s6 for the Franka Panda (robot presets panda_table / panda_floor / panda_omron): one task USD per layout for
evaluate_sim_bmk's Panda runner (tools/panda/run_episode.py), the manifest and the reference-solution plans
(docs/PANDA.md). Same layout as the R1 Pro plugin's r1pro_task.py:

  <out>/panda_tasks/<name>.usda        root layer: customLayerData {init_joint_positions (rad / m), layout_json, robot, mount}
      subLayers  <out>/panda_tasks/<name>/scene.usda   foreground objects /World/Objects/<Name> (genie_task.write_scene)
                 /geniesim_assets/<background>          scene USD or the per-layout wrapper (genie_task.write_wrapper)
      /World/Task      customData task {task_id, layout, instruction_en / zh, robot_xy, robot_yaw_deg, mount, source}
      /World/Robot     reference to robot/franka_panda/panda.usda (fixed mounts: Xform at the arm base x, y, z, yaw) or
                       panda_omron.usda (Xform at the layout start on the floor; the base moves on the virtual joints)
      /World/Mount     floor pedestal column (panda_floor: static collider, robosuite RethinkMount pedestal r 0.18 m)
  <out>/contract.yaml   prims /World/Objects/<Name>, robot_radius_m, control_hz 30
  <out>/manifest_panda.json   per layout (docs/PANDA.md "Manifest")
  artifacts/s6_build/<task_id>/<layout>_plan_panda.json   reference-solution plan (docs/PANDA.md "Plan")
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional

from bmkgen import genie_task as GT
from bmkgen.schema import AssetMeta, Layout, RobotCard, SceneMeta, TaskSpec
from . import panda as P

MANIFEST = "manifest_panda.json"
TASK_DIR = "panda_tasks"
ASSETS_CTR = "/geniesim_assets"
PICK_TEMPLATES = ("pick_lift",)
PLAN_TEMPLATES = ("place_move", "place_on", "pick_place", "place_slot")
NAV_TEMPLATES = ("nav_point", "nav_goto", "nav_avoid")


def _rel_assets(ctx, host_path: str) -> str:
    root = next((h for h, c in ctx.p.path_map if c == ASSETS_CTR), None)
    hp = str(host_path)
    return hp[len(root) + 1:] if root and hp.startswith(root) else hp


def ceiling_z(scene: Optional[SceneMeta], xy, z: float) -> Optional[float]:
    """top z of the lowest scene surface above (x, y, z) (the shelf board over a layer), None if open above"""
    if scene is None:
        return None
    from shapely.geometry import Point, Polygon
    pt = Point(float(xy[0]), float(xy[1]))
    tops = []
    for s in scene.surfaces:
        if s.top_z > z + 0.03 and s.polygon and len(s.polygon) >= 3 and Polygon(s.polygon).buffer(0.02).contains(pt):
            tops.append(float(s.top_z))
    return round(min(tops), 4) if tops else None


def base_z(layout: Layout) -> float:
    g = layout.params.get("geo") or {}
    return float(g.get("base_z") or 0.0) if not P.mobile() else 0.0


def plan(task: TaskSpec, layout: Layout, assets: Dict[str, AssetMeta], scene: Optional[SceneMeta] = None) -> dict:
    """reference-solution plan of one layout for bmk_robot_franka_panda/oracle_server.py: start, stance(s), the
    object, its s1 grasps (object frame) that fit the Franka Hand, place target. Poses are re-read from ground truth at
    run time."""
    sites = layout.params.get("sites") or []
    out = {"task_id": task.task_id, "layout": layout.name, "template": task.template, "arm": "right",
           "mount": P.MOUNT, "base_z": round(base_z(layout), 4), "end_effector": "franka_hand",
           "start": [float(layout.robot_xy[0]), float(layout.robot_xy[1]), float(layout.robot_yaw_deg)]}
    if task.template in NAV_TEMPLATES:
        out["error"] = f"template {task.template}: navigation is not a Panda task"
        return out
    pick_only = task.template in PICK_TEMPLATES
    if task.template not in PLAN_TEMPLATES + PICK_TEMPLATES:
        out["error"] = f"template {task.template}: not supported by the Panda reference solution yet"
        return out
    g = next((t for st in sites for t in st.get("targets", []) if t.get("kind") == "grasp"), None)
    pl = next((t for st in sites for t in st.get("targets", []) if t.get("kind") in ("place", "drop")), None)
    if g is None or (not pick_only and (pl is None or len(sites) < 2)):
        out["error"] = "layout without a grasp site" + ("" if pick_only else " and a place site")
        return out
    aid = next((x.asset_id for x in layout.placements if x.prim == g["obj"]), None)
    a = assets.get(aid)
    wmax = P.MAX_WIDTH_M
    out.update(kind="pick" if pick_only else "pick_place", obj=GT.obj_name(g["obj"]), obj_prim=g["obj"], asset_id=aid,
               size_m=list(a.size_m) if a else None, bottom_offset_m=float(a.bottom_offset_m) if a else 0.0,
               com=list(a.com) if a else [0.0, 0.0, 0.0],
               grasps=[{"kind": x.kind, "pos": list(x.pos), "approach": list(x.approach), "closing": list(x.closing),
                        "width_m": float(x.width_m), "score": float(x.score), "grasp_type": "power"}
                       for x in (a.grasps if a else []) if x.width_m <= wmax and x.kind != "handle"],
               sites=[{"key": "grasp", "stance": [float(v) for v in sites[0]["stance"]]}])
    if not pick_only:
        mode = "drop" if pl.get("kind") == "drop" else "place"
        if mode == "drop":
            out["error"] = "drop targets (containers) are not supported by the Panda reference solution yet"
            return out
        out["sites"].append({"key": "place", "stance": [float(v) for v in sites[1]["stance"]],
                             "xyz": [float(v) for v in pl["xyz"]], "mode": mode})
    # Panda: grasps from above first (table-top arm; side grasps for tall items only)
    tops = [x for x in out["grasps"] if x["approach"][2] < -0.5]
    tall = bool(a) and float(a.size_m[2]) > 1.4 * max(float(a.size_m[0]), float(a.size_m[1]))
    out["grasp_mode"] = "side" if (tall and len(tops) < len(out["grasps"])) else "top"
    if out["grasp_mode"] == "top" and tops:
        out["grasps"] = tops
    gpl = next((x for x in layout.placements if x.prim == g["obj"]), None)
    if gpl is not None:
        cz = ceiling_z(scene, gpl.xyz[:2], float(gpl.xyz[2]))
        if cz is not None:
            out["sites"][0]["ceiling_z"] = cz
    if not pick_only:
        cz = ceiling_z(scene, pl["xyz"][:2], float(pl["xyz"][2]))
        if cz is not None:
            out["sites"][1]["ceiling_z"] = cz
    if not out["grasps"]:
        out["error"] = f"{aid}: no grasp fits the Franka Hand ({P.MAX_WIDTH_M} m)"
    return out


def layout_nav(task: TaskSpec, layout: Layout) -> dict:
    """stances / routes per site from s5 (params.sites + checks.nav legs), as genie_task builds them. params._nav is
    only written by the genie_task s6 path: reading it alone left PandaOmron without routes (12-10 accept: the base
    drove straight into the shelves on 9 of 20 mov layouts)"""
    if not P.mobile():
        return {}
    if layout.params.get("_nav"):
        return layout.params["_nav"]
    layout.params["_nav"] = GT.layout_nav(task, layout)
    return layout.params["_nav"]


def add_routes(out: dict, layout: Layout) -> dict:
    """s5 nav routes into the plan sites (PandaOmron place_on: src -> grasp, dst -> place)"""
    nav = layout.params.get("_nav") or {}
    paths = nav.get("paths") or {}
    keys = nav.get("site_keys") or list((nav.get("stances") or {}).keys()) or list(paths.keys())
    for site, k in zip(out.get("sites") or [], keys):
        r = paths.get(k)
        if r:
            site["route"] = [[round(float(v), 4) for v in w] for w in r]
            site["route_key"] = k
    return out


def ik_hint(layout: Layout) -> Optional[dict]:
    """arm (+ torso) joints the s5 plan check solved the grasp / place with (panda_reach.check)"""
    d = ((layout.checks or {}).get("plan") or {}).get("detail") or {}
    if not d.get("q_grasp"):
        return None
    return {"joints": P.chain_joints(), "grasp": d.get("q_grasp"), "place": d.get("q_place")}


def write_task_usd(f: Path, objects_layer: str, background_ctr: str, robot_usd_ctr: str, start, z: float,
                   task_info: dict, init: Dict[str, float], layout_json: dict) -> Path:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    f.parent.mkdir(parents=True, exist_ok=True)
    if f.exists():
        f.unlink()
    layer = Sdf.Layer.CreateNew(str(f))
    layer.subLayerPaths.append(str(objects_layer))
    layer.subLayerPaths.append(background_ctr)
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetDefaultPrim(stage.OverridePrim("/World"))
    task = stage.DefinePrim("/World/Task", "Scope")
    task.SetCustomDataByKey("task", {k: (json.dumps(v) if isinstance(v, (tuple, list, dict)) else v) for k, v in task_info.items()})
    robot = UsdGeom.Xform.Define(stage, "/World/Robot")
    robot.GetPrim().GetReferences().AddReference(robot_usd_ctr)
    x, y, yaw = float(start[0]), float(start[1]), float(start[2])
    robot.ClearXformOpOrder()
    pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw)) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, z))
    robot.AddTransformOp(opSuffix="pose").Set(pose)
    robot.GetPrim().SetCustomDataByKey("panda", {"start": [x, y, yaw], "base_z": z, "mount": P.MOUNT,
                                                 "base_joints": json.dumps(P.BASE_JOINTS if P.mobile() else {}),
                                                 "note": "fixed mounts: arm base here; omron: base on the virtual joints, relative to this Xform"})
    if P.MOUNT == "floor" and z > 0.05:                   # pedestal column under the arm base (static collider)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        px, py = x + c * P.PEDESTAL["x"], y + s * P.PEDESTAL["x"]
        h = z - 0.002
        cyl = UsdGeom.Cylinder.Define(stage, "/World/Mount")
        cyl.CreateRadiusAttr(P.PEDESTAL["radius"])
        cyl.CreateHeightAttr(h)
        cyl.CreateAxisAttr("Z")
        cyl.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.2, 0.2)])
        cyl.AddTranslateOp().Set(Gf.Vec3d(px, py, h / 2))
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    layer.customLayerData = {"init_joint_positions": init, "layout_json": json.dumps(layout_json, ensure_ascii=False),
                             "robot": "franka_panda_" + P.MOUNT, "mount": P.MOUNT, "base_z": z,
                             "source": "generative-sim-bmk bmk_robot_franka_panda/panda_task.py"}
    layer.Save()
    return f


def build_layout(ctx, task: TaskSpec, layout: Layout, scene: SceneMeta, assets: Dict[str, AssetMeta],
                 card: Optional[RobotCard]) -> dict:
    p = ctx.p
    r = p.robot
    i = GT.layout_index(layout)
    name = GT.task_name(p.name, task.task_id, i)
    if layout.parent and "_" in layout.name:
        name += "_" + GT.slug(layout.name.split("_", 1)[1]).lower()
    GT.normalize(task, layout)
    objs = []
    for pl in layout.placements:
        a = assets.get(pl.asset_id)
        usd = a.usd if a and a.usd else next((x["path"] for x in p.assets if x["id"] == pl.asset_id), "")
        objs.append({"name": GT.obj_name(pl.prim), "asset_id": pl.asset_id, "usd": ctx.ctr(usd),
                     "xyz": [float(v) for v in pl.xyz], "yaw": float(pl.yaw_deg)})
        phys = (layout.params.get("physics") or {}).get(GT.obj_name(pl.prim))
        if phys:
            objs[-1]["physics"] = dict(phys)
    scene_dir = p.scene.get("genie_scene_dir", "")
    bg = p.scene.get("genie_scene_usd") or (scene_dir.rstrip("/") + "/background.usda")
    moved = layout.params.get("moved_scene_objects") or []
    freeze = GT.scene_props(ctx, bg) if p.scene.get("freeze_props") else []
    enable = GT.disabled_colliders(ctx, bg) if p.scene.get("enable_collisions") else []
    if moved or freeze or enable:
        bg = GT.write_wrapper(ctx, name, bg, moved, freeze, enable)
    d = ctx.out / TASK_DIR / name
    ov = p.scene.get("physics_overrides")
    files = GT.write_scene(d, objs, ctx.local(ov) if ov else None, f"bmkgen {p.name} {task.task_id} {layout.name} (Panda)",
                           f"{GT.slug(p.name)}_{name}")
    instr_en = (task.instructions_en or [task.task_id])[0]
    instr_zh = (task.instructions_zh or [instr_en])[0]
    start = (layout.robot_xy[0], layout.robot_xy[1], layout.robot_yaw_deg)
    z = base_z(layout)
    info = {"task_id": task.task_id, "layout": layout.name, "instruction_en": instr_en, "instruction_zh": instr_zh,
            "robot_xy": [float(start[0]), float(start[1])], "robot_yaw_deg": float(start[2]), "mount": P.MOUNT,
            "base_z": z, "source": "generative-sim-bmk", "project": p.name}
    layout_nav(task, layout)
    f = write_task_usd(ctx.out / TASK_DIR / f"{name}.usda", ctx.ctr(str(d / "scene.usda")), f"{ASSETS_CTR}/{bg}",
                       ctx.ctr(r.get("usd", "")), start, z, info, {k: round(float(v), 5) for k, v in P.init_joints().items()},
                       {"task_id": task.task_id, "layout": layout.name, "stances": layout.params.get("_nav", {}).get("stances")})
    files.append(f)
    t_max_steps = int(round(task.t_max_s * P.CONTROL_HZ))
    pl_ = add_routes(plan(task, layout, assets, scene), layout)
    ih = ik_hint(layout)
    if ih and pl_.get("kind") in ("pick", "pick_place"):
        pl_["ik_hint"] = ih
    plan_path = ctx.path("s6_build", task.task_id, f"{layout.name}_plan_panda.json")
    plan_path.write_text(json.dumps(pl_, indent=1))
    return {"task": name, "task_id": task.task_id, "layout": layout.name, "template": task.template,
            "spec": task.card_yaml, "card_id": task.bindings.get("card_id"), "platform": r.get("platform", "franka_panda"),
            "end_effector": "franka_hand", "mount": P.MOUNT, "base_z": z, "hand_cfg": P.robot_cfg_name(),
            "base": "holonomic" if P.mobile() else "fixed",
            "bindings": GT.card_bindings(task, layout, scene, assets), "robot": [float(v) for v in start],
            "arm": "right", "route": (layout.params.get("_nav") or {}).get("paths"),
            "stances": (layout.params.get("_nav") or {}).get("stances"),
            "scene_usd": _rel_assets(ctx, str(f)), "instruction": instr_en, "instruction_zh": instr_zh,
            "t_max_steps": t_max_steps, "control_hz": P.CONTROL_HZ, "physics_hz": P.PHYSICS_HZ,
            "objects": objs, "plan": str(plan_path), "files": [str(x) for x in files]}


def write_contract(path: Path, objs: List[dict], assets: Dict[str, AssetMeta]) -> Path:
    import yaml
    GT.write_contract(path, objs, assets)
    d = yaml.safe_load(path.read_text())
    for c in d["categories"].values():
        for inst in c["instances"]:
            inst["prim"] = inst["prim"].replace("/Workspace/Objects/", "/World/Objects/")
    fr, bk, hw = P.footprint()
    d.update(source="generative-sim-bmk bmk_robot_franka_panda/panda_task.py (foreground objects, Franka Panda runner)",
             robot_radius_m=max(fr, bk, hw), control_hz=P.CONTROL_HZ, grip_nominal_n=0)
    path.write_text(yaml.safe_dump(d, allow_unicode=True, sort_keys=False))
    return path


def build_all(ctx, tasks: List[TaskSpec], layouts: Dict[str, List[Layout]], scene: SceneMeta,
              assets: Dict[str, AssetMeta], card: Optional[RobotCard]) -> List[dict]:
    man, objs_all = [], []
    for t in tasks:
        for L in layouts.get(t.task_id, []):
            e = build_layout(ctx, t, L, scene, assets, card)
            man.append(e)
            objs_all += e["objects"]
    contract = write_contract(ctx.out / "contract.yaml", objs_all, assets)
    for e in man:
        e["contract"] = str(contract)
    (ctx.out / MANIFEST).write_text(json.dumps(man, indent=1, ensure_ascii=False))
    return man
