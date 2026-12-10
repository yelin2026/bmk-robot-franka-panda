#!/usr/bin/env python3
"""Write the Franka Panda URDFs of this plugin from the original models (no meshes / numbers invented here):

  kinematic (committed, no meshes; s3 / s5 / oracle IK):
    bmk_robot_franka_panda/data/panda.urdf          panda_link0 -> panda_hand (+ fingers): panda_table / panda_floor
    bmk_robot_franka_panda/data/panda_omron.urdf    base_link -> torso_lift_joint -> panda_link0 ...: panda_omron
  simulation (with meshes, under the assets root; input of tools/build_panda_usd.py, not committed):
    <out>/urdf/panda.urdf, <out>/urdf/panda_omron.urdf, <out>/meshes/{franka,omron}/...

Inputs:
  --franka  franka_description/robots/panda_arm_hand.urdf (Isaac Sim URDF importer data
            exts/isaacsim.asset.importer.urdf/data/urdf/robots/franka_description, Apache-2.0; same model as
            franka_ros / robosuite robots/panda) + its meshes/{visual,collision}
  --omron   robosuite models/assets/bases/meshes/omron_mobile_base (omron_0..7.obj, MIT; robosuite
            bases/omron_mobile_base.xml gives the frames: wheeled_base at (-0.20, 0, 0.192), support at z 0.70,
            joint_torso_height slide 0..0.34 m, collision box half size (0.35, 0.25, 0.19), support columns)

  python3 tools/build_panda_urdf.py --franka <.../panda_arm_hand.urdf> [--omron <robosuite omron mesh dir>] [--out <assets>/robot/franka_panda]
"""
from __future__ import annotations

import argparse
import copy
import os
import shutil
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "bmk_robot_franka_panda", "data")
import importlib.util as _ilu  # noqa: E402  panda.py alone (no package import: no create_bmk needed here)
_spec = _ilu.spec_from_file_location("panda_facts", os.path.join(HERE, "..", "bmk_robot_franka_panda", "panda.py"))
P = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(P)

OMRON_MATS = ["Steel_-_Satin", "Opaque(25,23,27)", "Opaque(185,185,185)", "Opaque(128,128,128)", "Opaque(190,190,190)",
              "Opaque(255,255,255)", "Opaque(202,209,236)", "Opaque(63,63,63)"]
OMRON_RGBA = {"Steel_-_Satin": "0.627 0.627 0.627 1", "Opaque(25,23,27)": "0.098 0.090 0.106 1",
              "Opaque(185,185,185)": "0.725 0.725 0.725 1", "Opaque(128,128,128)": "0.502 0.502 0.502 1",
              "Opaque(190,190,190)": "0.745 0.745 0.745 1", "Opaque(255,255,255)": "1 1 1 1",
              "Opaque(202,209,236)": "0.792 0.820 0.925 1", "Opaque(63,63,63)": "0.251 0.251 0.251 1"}


def _strip_geometry(robot: ET.Element) -> ET.Element:
    """kinematic copy: links keep inertials only; visual / collision / gazebo / transmission dropped"""
    r = copy.deepcopy(robot)
    for link in r.findall("link"):
        for tag in ("visual", "collision"):
            for e in link.findall(tag):
                link.remove(e)
    for e in list(r):
        if e.tag not in ("link", "joint"):
            r.remove(e)
    for j in r.findall("joint"):
        for e in j.findall("safety_controller"):
            j.remove(e)
        for e in j.findall("dynamics"):
            j.remove(e)
    return r


def _link(name, mass=None, inertia=1e-3):
    link = ET.Element("link", name=name)
    if mass:
        ine = ET.SubElement(link, "inertial")
        ET.SubElement(ine, "origin", xyz="0 0 0", rpy="0 0 0")
        ET.SubElement(ine, "mass", value=str(mass))
        ET.SubElement(ine, "inertia", ixx=str(inertia), ixy="0", ixz="0", iyy=str(inertia), iyz="0", izz=str(inertia))
    return link


def _joint(name, typ, parent, child, xyz="0 0 0", rpy="0 0 0", axis=None, lower=None, upper=None, effort=1000.0, vel=1.0):
    j = ET.Element("joint", name=name, type=typ)
    ET.SubElement(j, "parent", link=parent)
    ET.SubElement(j, "child", link=child)
    ET.SubElement(j, "origin", xyz=xyz, rpy=rpy)
    if axis:
        ET.SubElement(j, "axis", xyz=axis)
    if typ in ("prismatic", "revolute"):
        ET.SubElement(j, "limit", lower=str(lower), upper=str(upper), effort=str(effort), velocity=str(vel))
    elif typ == "continuous":
        ET.SubElement(j, "limit", effort=str(effort), velocity=str(vel))
    return j


def _geom(parent: ET.Element, tag: str, xyz="0 0 0", rpy="0 0 0", mesh=None, box=None, cyl=None, rgba=None, mat=None):
    g = ET.SubElement(parent, tag)
    ET.SubElement(g, "origin", xyz=xyz, rpy=rpy)
    geo = ET.SubElement(g, "geometry")
    if mesh:
        ET.SubElement(geo, "mesh", filename=mesh)
    elif box:
        ET.SubElement(geo, "box", size=" ".join(f"{2 * v:.4f}" for v in box))
    elif cyl:
        ET.SubElement(geo, "cylinder", radius=str(cyl[0]), length=str(cyl[1]))
    if tag == "visual" and (rgba or mat):
        m = ET.SubElement(g, "material", name=mat or "mat")
        ET.SubElement(m, "color", rgba=rgba or "0.7 0.7 0.7 1")
    return g


def omron_part(with_meshes: bool, mesh_prefix: str = "") -> list:
    """base_footprint -> base_x / base_y / base_yaw (virtual) -> base_link (Omron LD-60) -> torso_lift_joint ->
    torso_link -> (fixed) panda_link0. Frames of robosuite omron_mobile_base.xml; the virtual base joints rotate about
    base_link (robosuite: the mobile joints at x -0.21; the base origin here is robosuite's base body)"""
    els = [_link("base_footprint", 1.0), _link("base_x_link", 1.0), _link("base_y_link", 1.0)]
    base = _link("base_link", 40.0, 2.0)
    O = P.OMRON
    if with_meshes:
        for k, mat in enumerate(OMRON_MATS):
            _geom(base, "visual", xyz=" ".join(str(v) for v in O["box_center"]),
                  mesh=f"{mesh_prefix}omron/omron_{k}.obj", rgba=OMRON_RGBA[mat], mat=f"omron_{k}")
        _geom(base, "visual", xyz=f"{O['column_x']} 0 0.5", cyl=(O["column_radius"], 0.4), rgba="1 1 1 1", mat="omron_col")
    _geom(base, "collision", xyz=" ".join(str(v) for v in O["col_center"]), box=O["col_half"])   # 4 cm above the floor
    _geom(base, "collision", xyz=f"{O['column_x']} 0 0.5", cyl=(O["column_radius"], 0.4))
    torso = _link("torso_link", 5.0, 0.05)
    if with_meshes:
        _geom(torso, "visual", xyz="-0.05 0 -0.20", cyl=(0.1125, 0.4), rgba="1 1 1 1", mat="omron_lift")
    _geom(torso, "collision", xyz="-0.05 0 -0.20", cyl=(0.1125, 0.4))
    els += [base, torso,
            _joint("base_x_joint", "prismatic", "base_footprint", "base_x_link", axis="1 0 0", lower=-50, upper=50),
            _joint("base_y_joint", "prismatic", "base_x_link", "base_y_link", axis="0 1 0", lower=-50, upper=50),
            _joint("base_yaw_joint", "continuous", "base_y_link", "base_link", axis="0 0 1"),
            _joint("torso_lift_joint", "prismatic", "base_link", "torso_link", xyz=f"0 0 {P.OMRON_SUPPORT_Z}", axis="0 0 1",
                   lower=P.TORSO_RANGE[0], upper=P.TORSO_RANGE[1], effort=2000.0, vel=0.2),
            _joint("torso_to_panda", "fixed", "torso_link", "panda_link0")]
    return els


def _write(robot: ET.Element, path: str):
    ET.indent(robot, "  ")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b'<?xml version="1.0"?>\n<!-- generated by bmk-robot-franka-panda tools/build_panda_urdf.py from '
                b'franka_description panda_arm_hand.urdf (Apache-2.0) and robosuite omron_mobile_base.xml (MIT) -->\n')
        f.write(ET.tostring(robot))
    print("wrote", path)


def tcp_link(robot: ET.Element):
    """panda_hand_tcp (franka_ros): TCP_Z along the hand z, fixed"""
    robot.append(_link("panda_hand_tcp"))
    robot.append(_joint("panda_hand_tcp_joint", "fixed", "panda_hand", "panda_hand_tcp", xyz=f"0 0 {P.TCP_Z}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--franka", required=True)
    ap.add_argument("--omron", default="", help="robosuite models/assets/bases/meshes/omron_mobile_base")
    ap.add_argument("--out", default="", help="<assets root>/robot/franka_panda: simulation URDFs + meshes")
    a = ap.parse_args()
    src = ET.parse(a.franka).getroot()
    fr_dir = os.path.dirname(os.path.dirname(os.path.abspath(a.franka)))       # franka_description/
    # ---- kinematic URDFs (plugin data)
    kin = _strip_geometry(src)
    kin.set("name", "panda")
    tcp_link(kin)
    _write(kin, os.path.join(DATA, "panda.urdf"))
    ko = _strip_geometry(src)
    ko.set("name", "panda_omron")
    for e in omron_part(False):
        ko.append(e)
    tcp_link(ko)
    _write(ko, os.path.join(DATA, "panda_omron.urdf"))
    if not a.out:
        return
    # ---- simulation URDFs (meshes copied next to them)
    mdir = os.path.join(a.out, "meshes")
    if os.path.isdir(os.path.join(mdir, "franka")):
        shutil.rmtree(os.path.join(mdir, "franka"))
    shutil.copytree(os.path.join(fr_dir, "meshes"), os.path.join(mdir, "franka"))
    sim = copy.deepcopy(src)
    for e in list(sim):
        if e.tag not in ("link", "joint"):
            sim.remove(e)
    for m in sim.iter("mesh"):
        fn = m.get("filename")
        rel = fn.split("meshes/", 1)[1] if "meshes/" in fn else os.path.basename(fn)
        m.set("filename", f"../meshes/franka/{rel}")
    tcp_link(sim)
    sim.set("name", "panda")
    _write(sim, os.path.join(a.out, "urdf", "panda.urdf"))
    if a.omron:
        od = os.path.join(mdir, "omron")
        os.makedirs(od, exist_ok=True)
        for k in range(8):
            for ext in (".obj", ".mtl"):
                f = os.path.join(a.omron, f"omron_{k}{ext}")
                if os.path.exists(f):
                    shutil.copy2(f, od)
        so = copy.deepcopy(sim)
        so.set("name", "panda_omron")
        for e in omron_part(True, "../meshes/"):
            so.append(e)
        _write(so, os.path.join(a.out, "urdf", "panda_omron.urdf"))


if __name__ == "__main__":
    main()
