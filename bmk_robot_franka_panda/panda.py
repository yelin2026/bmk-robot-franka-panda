"""Franka Emika Panda (+ Franka Hand) robot facts for create_bmk (robot presets panda_table, panda_floor, panda_omron):
joints, TCP, init postures, mounts, footprints, controller facts, s3 profile. Interface contract: docs/PANDA.md.

Three mounts (robot.mount, set by the preset; module-level MOUNT like the R1 Pro plugin's end effector switch):
  table   panda_table  LIBERO "MountedPanda" as a table-edge clamp: the arm base (panda_link0) sits on the work surface
                       top, TABLE_INSET_M inside its edge, facing into the surface. Fixed base.
  floor   panda_floor  floor pedestal (robosuite RethinkMount column, r 0.18 m at x -0.02 m): the arm base
                       FLOOR_ABOVE_TOP_M above the work surface top (LIBERO: base z 0.912 over a 0.90 m table),
                       FLOOR_EDGE_M outside its edge (LIBERO: 0.16 m; here the column must clear solid counters).
                       Fixed base.
  omron   panda_omron  robosuite / RoboCasa PandaOmron: the arm on the Omron LD-60 mobile base with a prismatic torso
                       lift (joint_torso_height 0..0.34 m), arm base at (0, 0, 0.70 + lift) in the base frame; the base
                       moves on virtual x / y / yaw joints (holonomic, as the R1 Pro plugin).

Sources (numbers copied, not guessed; s5 runs remote hosts with only the package shipped, so they live here):
  arm + hand   franka_description panda_arm_hand.urdf (Isaac Sim URDF importer data, Apache-2.0) = robosuite
               robots/panda/robot.xml + grippers/panda_gripper.xml (MIT): link offsets, limits, finger stroke 0..0.04 m
  TCP          franka_ros panda_hand_tcp: 0.1034 m along the hand z (robosuite grip_site 0.097 m)
  init         LIBERO MountedPanda / OnTheGroundPanda init_qpos [0, -0.161, 0, -2.4446, 0, 2.2268, pi/4];
               robosuite PandaOmron init_qpos [0, pi/16 - 0.2, 0, -5 pi/6, 0, pi - 0.4, pi/4], init_torso_qpos 0.2
  mounts       robosuite rethink_mount.xml (pedestal column), LIBERO base_xpos_offset table (-0.16 - L/2, 0, 0)
  omron        robosuite bases/omron_mobile_base.xml: support at z 0.70, torso slide 0..0.34 m, chassis collision box
               centre (-0.20, 0, 0.192) half size (0.35, 0.25, 0.19); mobile joints forward / side / yaw
  control      robosuite default_panda.json OSC_POSE (kp 150, delta input, base frame); here the episodes take
               absolute joint targets (like the other plugins) - an OSC wrapper is up to the policy
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

# --------------------------------------------------------------------------------------------------- files
USD_REL = {"table": "robot/franka_panda/panda.usda", "floor": "robot/franka_panda/panda.usda",
           "omron": "robot/franka_panda/panda_omron.usda"}          # tools/build_panda_usd.py
URDF_PKG = {"table": "robots:bmk_robot_franka_panda/data/panda.urdf", "floor": "robots:bmk_robot_franka_panda/data/panda.urdf",
            "omron": "robots:bmk_robot_franka_panda/data/panda_omron.urdf"}   # kinematic URDFs (tools/build_panda_urdf.py)
URDF_DATA = {"table": "panda.urdf", "floor": "panda.urdf", "omron": "panda_omron.urdf"}

# --------------------------------------------------------------------------------------------------- joints
ARM = [f"panda_joint{i}" for i in range(1, 8)]
FINGERS = ("panda_finger_joint1", "panda_finger_joint2")
TORSO = ["torso_lift_joint"]                             # omron only
BASE_JOINTS = {"x": "base_x_joint", "y": "base_y_joint", "yaw": "base_yaw_joint"}   # omron only (virtual)
ARM_BASE_LINK = "panda_link0"
EE_LINK = "panda_hand"
SHOULDER_LINK = "panda_link1"
OMRON_BASE_LINK = "base_link"
LIMITS = {"panda_joint1": (-2.8973, 2.8973), "panda_joint2": (-1.7628, 1.7628), "panda_joint3": (-2.8973, 2.8973),
          "panda_joint4": (-3.0718, -0.0698), "panda_joint5": (-2.8973, 2.8973), "panda_joint6": (-0.0175, 3.7525),
          "panda_joint7": (-2.8973, 2.8973)}
TORSO_RANGE = (0.0, 0.34)
OMRON_SUPPORT_Z = 0.70                                   # arm base above base_link at lift 0

# --------------------------------------------------------------------------------------------------- hand
FINGER_OPEN, FINGER_CLOSED = 0.04, 0.0                   # m per finger (URDF limits)
TCP_Z = 0.1034                                           # TCP along the hand z (franka_ros panda_hand_tcp)
FINGER_TIP_BELOW_TCP = 0.010                             # fingertips this far beyond the TCP (pads 0.0584 + 0.054)
MAX_WIDTH_M = 0.075                                      # object width: 2 x 0.04 stroke minus pad clearance
HAND_HALF_WIDTH = 0.105                                  # hand body half width across the fingers (hand.stl y +-0.1)
OPEN = {j: FINGER_OPEN for j in FINGERS}
CLOSED = {j: FINGER_CLOSED for j in FINGERS}
GRIP_JOINT = FINGERS[0]
GRIP_DELTA = 0.003            # judge hook: closed = finger 1 more than this below its open (upper) limit 0.04
GRIP_OPEN_END = "upper"
FINGER_KP, FINGER_KD, FINGER_FORCE = 2.0e3, 1.0e2, 70.0    # Franka Hand: 70 N continuous grasp force

# --------------------------------------------------------------------------------------------------- postures
Q_LIBERO = {"panda_joint1": 0.0, "panda_joint2": -0.161037389, "panda_joint3": 0.0, "panda_joint4": -2.44459747,
            "panda_joint5": 0.0, "panda_joint6": 2.2267522, "panda_joint7": math.pi / 4}
Q_OMRON = {"panda_joint1": 0.0, "panda_joint2": math.pi / 16 - 0.2, "panda_joint3": 0.0,
           "panda_joint4": -math.pi / 2 - math.pi / 3, "panda_joint5": 0.0, "panda_joint6": math.pi - 0.4,
           "panda_joint7": math.pi / 4}
TORSO_INIT = 0.2                                         # robosuite PandaOmron init_torso_qpos
# arm "ready" seeds of the IK (franka_ros ready pose; LIBERO init)
Q_READY = {"panda_joint1": 0.0, "panda_joint2": -0.785, "panda_joint3": 0.0, "panda_joint4": -2.356,
           "panda_joint5": 0.0, "panda_joint6": 1.571, "panda_joint7": 0.785}

# --------------------------------------------------------------------------------------------------- mounts
TABLE_INSET_M = 0.14          # table clamp: arm base this far inside the surface edge (link0 back to x -0.14)
FLOOR_EDGE_M = 0.20           # floor pedestal: arm base this far outside the surface edge (column r 0.18 at -0.02)
FLOOR_ABOVE_TOP_M = 0.012     # floor pedestal: arm base above the surface top (LIBERO 0.912 over 0.90)
PEDESTAL = {"radius": 0.18, "x": -0.02}                  # robosuite rethink_mount pedestal_col
CLAMP = {"size": [0.20, 0.20, 0.03], "x": -0.04}         # table clamp plate under link0 (visual + collider)
OMRON = {"box_center": [-0.20, 0.0, 0.192], "box_half": [0.35, 0.25, 0.19],     # robosuite pedestal_feet_col
         "col_center": [-0.20, 0.0, 0.21], "col_half": [0.35, 0.25, 0.17],       # here: bottom 4 cm above the floor
                                                                                # (no wheel physics, virtual base joints)
         "column_radius": 0.12, "column_x": -0.05}

FOOTPRINT = {                                            # front, back, half width around the base origin
    "table": (0.10, 0.14, 0.10),
    "floor": (0.16, 0.20, 0.18),
    "omron": (0.15, 0.55, 0.25),
}
CONTROL_HZ = 30.0
PHYSICS_HZ = 120.0

# --------------------------------------------------------------------------------------------------- active mount
MOUNT = "table"
MOUNTS = ("table", "floor", "omron")


def mount_of(robot) -> str:
    r = robot or {}
    m = str(r.get("mount") or {"panda_table": "table", "panda_floor": "floor", "panda_omron": "omron"}.get(
        str(r.get("preset") or ""), "table")).lower()
    if m not in MOUNTS:
        raise ValueError(f"robot.mount {m!r}: the Franka Panda plugin has table | floor | omron")
    h = str(r.get("hand") or "gripper").lower()
    if h not in ("gripper", "franka_hand", ""):
        raise ValueError(f"robot.hand {h!r}: the Franka Panda plugin supports the Franka Hand only (gripper)")
    return m


def set_mount(m: str) -> str:
    global MOUNT
    m = str(m or "table").lower()
    if m not in MOUNTS:
        raise ValueError(f"mount {m!r}: table | floor | omron")
    MOUNT = m
    return MOUNT


def mobile() -> bool:
    return MOUNT == "omron"


def chain_joints():
    return (TORSO + ARM) if mobile() else list(ARM)


def chain_base() -> str:
    return OMRON_BASE_LINK if mobile() else ARM_BASE_LINK


def q_init_arm() -> Dict[str, float]:
    return dict(Q_OMRON if mobile() else Q_LIBERO)


def init_joints() -> Dict[str, float]:
    """start posture (rad / m): arm init, torso init (omron), hand open"""
    q = {**q_init_arm(), **OPEN}
    if mobile():
        q[TORSO[0]] = TORSO_INIT
    return q


def footprint():
    return FOOTPRINT[MOUNT]


def tool_offset() -> np.ndarray:
    """4x4 TCP in panda_hand: z = approach (hand z), y = closing (finger axis), origin TCP_Z along z"""
    T = np.eye(4)
    T[2, 3] = TCP_Z
    return T


def usd_rel() -> str:
    return USD_REL[MOUNT]


def urdf_pkg() -> str:
    return URDF_PKG[MOUNT]


def urdf_local() -> str:
    from pathlib import Path
    return str(Path(__file__).resolve().parent / "data" / URDF_DATA[MOUNT])


def base_z(surface_top_z: float) -> float:
    """arm base / robot root height of a fixed mount at a surface (omron: 0, the base on the floor)"""
    if MOUNT == "table":
        return float(surface_top_z)
    if MOUNT == "floor":
        return float(surface_top_z) + FLOOR_ABOVE_TOP_M
    return 0.0


def robot_cfg_name() -> str:
    """the runner's robot config in evaluate_sim_bmk (tools/panda/run_episode.py --robot-cfg)"""
    return "configs/panda_omron.json" if mobile() else "configs/panda.json"


def runner_cfg() -> dict:
    """the evaluate_sim_bmk runner config (configs/panda.json, configs/panda_omron.json): joints, links, hand presets"""
    cfg = {"robot": "franka_panda_" + MOUNT, "ee_link": EE_LINK, "base_link": chain_base(), "arm": ARM,
           "torso": TORSO if mobile() else [], "base_joints": BASE_JOINTS if mobile() else None,
           "grip_joint": GRIP_JOINT, "grip_delta": GRIP_DELTA, "grip_open": GRIP_OPEN_END, "default_type": "power",
           "end_effector": "franka_hand",
           "types": {"power": {"open": dict(OPEN), "closed": dict(CLOSED)}}}
    return cfg


def control() -> dict:
    acts = [{"name": "q", "joints": chain_joints() + list(FINGERS),
             "note": "absolute joint targets (arm / torso lift / fingers), rows per control step"},
            {"name": "hand", "range": [0.0, 1.0], "note": "closure 0 open .. 1 closed (fingers 0.04 .. 0 m)"},
            {"name": "done"}]
    if mobile():
        acts.insert(1, {"name": "base", "dims": ["x", "y", "yaw_deg"], "frame": "world",
                        "note": "runner rate-limits to 0.5 m/s, 60 deg/s (virtual joints)"})
    return {"physics_hz": PHYSICS_HZ, "control_hz": CONTROL_HZ, "physics_step": PHYSICS_HZ,
            "runner": "evaluate_sim_bmk tools/panda/run_episode.py", "interface": "panda-bmk/0.1",
            "actions": acts, "mount": MOUNT, "stance_tolerance": [0.01, 2.0] if mobile() else [0.0, 0.0],
            "body_joints": TORSO if mobile() else [], "base_joints": BASE_JOINTS if mobile() else None,
            "osc_reference": "robosuite default_panda.json OSC_POSE kp 150 (delta, base frame); not used by the runner",
            "hand": {"end_effector": "franka_hand", "grip_joint": GRIP_JOINT, "open": dict(OPEN), "closed": dict(CLOSED),
                     "max_width_m": {"power": MAX_WIDTH_M}, "runner_cfg": robot_cfg_name()}}


def profile(urdf) -> dict:
    """s3 profile (same keys as s3_robot._g2_profile): one arm chain <base> -> panda_hand + TCP"""
    tuck = q_init_arm()
    if mobile():
        tuck[TORSO[0]] = TORSO_INIT
    search = {TORSO[0]: list(TORSO_RANGE)} if mobile() else {}
    seeds = [dict(tuck), dict(tuck, **Q_READY)]
    arm = {"name": "right", "base_link": chain_base(), "joints": chain_joints(), "ee_link": EE_LINK,
           "ee_offset": tool_offset().ravel().tolist(), "tuck": tuck,
           "ik": {"search": search, "arm_joints": ARM, "constraints": [], "seeds": seeds, "rest": tuck,
                  "shoulder_link": SHOULDER_LINK, "params": {"joint_margin": 0.03}}}
    grippers = {"right": {"kind": "parallel", "base_link": EE_LINK, "joints": list(FINGERS), "pads": [],
                          "open_q": FINGER_OPEN, "closed_q": FINGER_CLOSED,
                          "command": {"field": "hand", "open": 0.0, "closed": 1.0}}}
    init = {"arms": {"right": q_init_arm()}, "waist": ({TORSO[0]: TORSO_INIT} if mobile() else {}), "hand": dict(OPEN),
            "source": "LIBERO MountedPanda init_qpos" if not mobile() else "robosuite PandaOmron init_qpos / init_torso_qpos"}
    return {"kind": "panda", "arms": [arm], "grippers": grippers, "init": init,
            "base_links": [chain_base()], "wheel_links": [], "head_links": [], "source": "code"}


def chain(urdf_path: str):
    """bmkgen.kin chain <base> -> TCP"""
    from bmkgen import kin
    U = kin.URDF(kin.resolve(urdf_path))
    qd = q_init_arm()
    if mobile():
        qd[TORSO[0]] = TORSO_INIT
    return U.chain(chain_base(), EE_LINK, ee_offset=tool_offset(), q_default=qd)


USD_LINK_ROOT = "Geometry"      # Isaac 6.2 URDF importer: links nested parent -> child under <root>/Geometry


def link_path(link: str) -> str:
    """path of a link below the robot root prim of the robot USD (the importer nests each link under its parent)"""
    import xml.etree.ElementTree as ET
    root = ET.parse(urdf_local()).getroot()
    parent = {j.find("child").get("link"): j.find("parent").get("link") for j in root.findall("joint")}
    names = [link]
    while names[-1] in parent:
        names.append(parent[names[-1]])
    return "/".join([USD_LINK_ROOT] + names[::-1])


def deg(q: Dict[str, float]) -> Dict[str, float]:
    """runner init: revolute joints in degrees, prismatic (fingers, torso lift) in metres (keys *_m)"""
    out = {}
    for k, v in q.items():
        if k in FINGERS or k in TORSO:
            out[k] = round(float(v), 5)
        else:
            out[k] = round(math.degrees(v), 3)
    return out
